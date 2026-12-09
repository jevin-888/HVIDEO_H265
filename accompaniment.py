"""Local MDX instrumental inference and atomic two-track MP4 export."""
from dataclasses import dataclass
from contextlib import nullcontext
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

import numpy as np
from inference_engine import create_session
from video_restoration import ProcessGroup, RestorationCancelled

MODEL_FILE = 'models/UVR-MDX-NET-Inst_HQ_5.onnx'
MODEL_SHA256 = '811CB24095D865763752310848B7EC86AEEDE0626CB05749AB35350E46897000'
MODEL_URL = 'https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Inst_HQ_5.onnx'
BS_ROFORMER_MODEL_FILE = 'models/model_bs_roformer_ep_317_sdr_12.9755.ckpt'
BS_ROFORMER_MODEL_URL = 'https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/model_bs_roformer_ep_317_sdr_12.9755.ckpt'
BS_ROFORMER_WORKER_FILE = 'bs_roformer_worker.py'
SAMPLE_RATE = 44100
FFT_SIZE, HOP, FREQ_BINS, TIME_BINS = 5120, 1024, 2560, 256
CHUNK = HOP * (TIME_BINS - 1)
TRIM = FFT_SIZE // 2
CORE = CHUNK - 2 * TRIM


def stable_audio_filter(sample_rate, duration):
    """Resample without FFmpeg's async clock correction.

    ``async=1`` silently inserts/drops samples when input timestamps jitter,
    which moves lyric alignment and the generated instrumental track.  The
    source timeline is already validated against the video, so preserve the
    sample clock and explicitly pad/trim to the video duration instead.
    """
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('音频时长必须为正数')
    return (f'aresample={int(sample_rate)}:async=0:first_pts=0,'
            f'apad,atrim=duration={duration:.6f},asetpts=PTS-STARTPTS')


def check_cancel(event):
    if event is not None and event.is_set():
        raise RestorationCancelled('已停止伴奏生成')


@dataclass(frozen=True)
class AccompanimentOptions:
    engine: str = 'auto'
    audio_track: int = 1  # One-based audio ordinal, not an FFmpeg absolute stream index.
    denoise: bool = False
    model: str = 'mdx'

    def validate(self):
        if self.engine not in ('auto', 'cpu', 'gpu'):
            raise ValueError('无效的伴奏 AI 引擎')
        if not isinstance(self.audio_track, int) or not 1 <= self.audio_track <= 99:
            raise ValueError('原唱音轨编号必须为 1–99')
        if self.model not in ('mdx', 'bs_roformer'):
            raise ValueError('无效的伴奏分离模型')


class MDXInstrumental:
    """UVR fixed tensor contract; NumPy STFT stays on CPU, model runs on CPU/DirectML."""
    def __init__(self, path, engine='auto', denoise=False):
        path = Path(path)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest().upper() != MODEL_SHA256:
            raise ValueError('伴奏模型缺失或校验失败，请使用完整发布版')
        self.session, self.engine_label = create_session(path, engine, cpu_threads=4)
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].name != 'input'
                or outputs[0].name != 'output' or inputs[0].type != 'tensor(float)'
                or outputs[0].type != 'tensor(float)'
                or inputs[0].shape[1:] != [4, FREQ_BINS, TIME_BINS]
                or outputs[0].shape[1:] != [4, FREQ_BINS, TIME_BINS]):
            raise ValueError('伴奏模型接口不匹配')
        self.denoise = denoise
        self.window = (0.5 - 0.5 * np.cos(2*np.pi*np.arange(FFT_SIZE)/FFT_SIZE)).astype(np.float32)

    def stft(self, wave):
        padded = np.pad(wave, ((0, 0), (TRIM, TRIM)), mode='reflect')
        frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE, axis=1)[:, ::HOP]
        spectrum = np.fft.rfft(frames * self.window, axis=-1).transpose(0, 2, 1)
        packed = np.stack((spectrum.real, spectrum.imag), axis=1).reshape(1, 4, FFT_SIZE//2+1, TIME_BINS)
        packed = np.ascontiguousarray(packed[:, :, :FREQ_BINS], dtype=np.float32)
        packed[:, :, :3] = 0
        return packed

    def istft(self, tensor):
        full = np.zeros((2, 2, FFT_SIZE//2+1, TIME_BINS), dtype=np.float32)
        full[:, :, :FREQ_BINS] = tensor.reshape(2, 2, FREQ_BINS, TIME_BINS)
        complex_spec = full[:, 0] + 1j * full[:, 1]
        frames = np.fft.irfft(complex_spec.transpose(0, 2, 1), n=FFT_SIZE, axis=-1) * self.window
        length = FFT_SIZE + HOP*(TIME_BINS-1)
        result = np.zeros((2, length), dtype=np.float32)
        divider = np.zeros(length, dtype=np.float32)
        for index in range(TIME_BINS):
            offset = index * HOP
            result[:, offset:offset+FFT_SIZE] += frames[:, index]
            divider[offset:offset+FFT_SIZE] += self.window**2
        result /= np.maximum(divider, 1e-8)
        return result[:, TRIM:-TRIM]

    def infer(self, wave, cancel_event=None):
        check_cancel(cancel_event)
        spectrum = self.stft(wave)
        result = self.session.run(['output'], {'input': spectrum})[0]
        if self.denoise:
            check_cancel(cancel_event)
            negative = self.session.run(['output'], {'input': -spectrum})[0]
            result = (result - negative) * 0.5
        check_cancel(cancel_event)
        if result.shape != spectrum.shape or not np.isfinite(result).all():
            raise ValueError('伴奏模型返回无效音频')
        return self.istft(result) * 1.01


    def separate(self, raw_input, raw_output, scratch, cancel_event=None, progress_callback=None):
        samples = Path(raw_input).stat().st_size // 8
        if not samples:
            raise ValueError('原唱音轨没有可处理的采样')
        mix = np.memmap(raw_input, dtype='<f4', mode='r', shape=(samples, 2))
        result = np.memmap(raw_output, dtype='<f4', mode='w+', shape=(samples, 2))
        weights = np.memmap(scratch, dtype='<f4', mode='w+', shape=(samples,))
        result[:] = 0
        weights[:] = 0
        step = CORE * 3 // 4
        starts = range(0, samples, step)
        count = len(starts)
        window = np.maximum(np.hanning(CORE), 1e-3).astype(np.float32)
        try:
            for index, start in enumerate(starts):
                check_cancel(cancel_event)
                chunk = np.zeros((2, CHUNK), dtype=np.float32)
                left, right = start - TRIM, start - TRIM + CHUNK
                lo, hi = max(0, left), min(samples, right)
                chunk[:, lo-left:hi-left] = mix[lo:hi].T
                separated = self.infer(chunk, cancel_event)[:, TRIM:TRIM+CORE].T
                length = min(CORE, samples-start)
                result[start:start+length] += separated[:length] * window[:length, None]
                weights[start:start+length] += window[:length]
                if progress_callback:
                    progress_callback((index+1)/count, f'伴奏分离 {index+1}/{count} 块')
            peak = 0.0
            for start in range(0, samples, SAMPLE_RATE*10):
                check_cancel(cancel_event)
                stop = min(samples, start + SAMPLE_RATE*10)
                result[start:stop] /= weights[start:stop, None]
                if not np.isfinite(result[start:stop]).all():
                    raise ValueError('伴奏中出现无效采样')
                peak = max(peak, float(np.abs(result[start:stop]).max()))
            if peak > 0.99:
                for start in range(0, samples, SAMPLE_RATE*10):
                    check_cancel(cancel_event)
                    result[start:start+SAMPLE_RATE*10] *= 0.99/peak
            result.flush()
        finally:
            # Release Windows file mappings before TemporaryDirectory cleanup.
            for array in (mix, result, weights):
                array._mmap.close()


def resolve_model(app, progress_callback=None, cancel_event=None):
    check_cancel(cancel_event)
    path = app.find_resource(MODEL_FILE)
    if path is None:
        raise ValueError("伴奏模型缺失，请使用完整发布版")
    return path


def resolve_bs_roformer_model(app):
    path = app.find_resource(BS_ROFORMER_MODEL_FILE)
    if path is None:
        root = (Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False)
                else Path(__file__).resolve().parent)
        raise ValueError(
            f'BS-RoFormer 权重缺失：请检查当前程序旁的文件：{root / BS_ROFORMER_MODEL_FILE}'
        )
    return path


class AccompanimentService:
    def __init__(self, app):
        self.app = app
        self.ffmpeg = app.find_binary('ffmpeg')
        self.ffprobe = app.find_binary('ffprobe')
        self.model = None
        self.model_settings = None
        self.last_log_path = None

    def probe(self, path):
        result = subprocess.run([self.ffprobe, '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)],
                                capture_output=True, text=True, encoding='utf-8', errors='replace',
                                timeout=30, **self.app._hidden_process_options())
        if result.returncode:
            raise ValueError('无法读取媒体：' + result.stderr[-1000:])
        return json.loads(result.stdout)

    def run(self, command, cancel_event, directory, *, sidecar=False):
        check_cancel(cancel_event)
        log_path = self.last_log_path or directory / 'ffmpeg.log'
        options, launch = {}, nullcontext
        if sidecar:
            from lyrics import _sidecar_environment, _sidecar_dll_search
            options = dict(env=_sidecar_environment(), cwd=str(Path(command[0]).parent))
            launch = _sidecar_dll_search
        with log_path.open('ab') as log:
            log.write(('\nCOMMAND: ' + subprocess.list2cmdline(command) + '\n').encode('utf-8'))
            log.flush()
            with ProcessGroup(cancel_event, self.app._hidden_process_options()) as group:
                with launch():
                    process = group.start(command, stdout=log, stderr=log, **options)
                code = process.wait()
            log.write(f'\nEXIT CODE: {code} (0x{code & 0xffffffff:08X})\n'.encode('utf-8'))
        check_cancel(cancel_event)
        if code:
            raise ValueError('音频处理失败：' + log_path.read_text(encoding='utf-8', errors='replace')[-1800:])

    def _bs_roformer_python(self):
        candidates = [
            Path(sys.executable).resolve().parent / 'lyrics-runtime' / 'python.exe',
            Path(sys.executable).resolve().parent / 'lyrics-runtime' / 'lyrics-runtime' / 'python.exe',
            Path(__file__).resolve().parent / 'lyrics-runtime' / 'python.exe',
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise ValueError('BS-RoFormer 运行库缺失：请保留发布目录中的 lyrics-runtime 文件夹。')

    def _bs_roformer_worker(self):
        worker = self.app.find_resource(BS_ROFORMER_WORKER_FILE)
        if worker is None:
            raise ValueError('BS-RoFormer 工作程序缺失，请更新到包含该模块的版本。')
        return worker

    def _run_bs_roformer(self, source_wav, target_wav, model_path, engine, cancel_event, directory):
        report = directory / 'bs-roformer-engine.txt'
        command = [
            str(self._bs_roformer_python()), '-B', '-u', str(self._bs_roformer_worker()),
            '--input', str(source_wav), '--output', str(target_wav),
            '--model', str(model_path), '--engine', engine, '--report', str(report),
        ]
        self.run(command, cancel_event, directory, sidecar=True)
        if not target_wav.is_file() or target_wav.stat().st_size <= 44:
            raise ValueError('BS-RoFormer 未生成有效伴奏音频。')
        return report.read_text(encoding='utf-8', errors='replace').strip() if report.is_file() else 'CPU'

    def export(self, source, target, settings=AccompanimentOptions(), *, overwrite=False,
               cancel_event=None, progress_callback=None, engine_callback=None):
        root = (Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False)
                else Path(__file__).resolve().parent)
        self.last_log_path = None
        for folder in (root / 'accompaniment-logs', Path(target).resolve().parent / 'accompaniment-logs',
                       Path(tempfile.gettempdir()) / 'hvideo-accompaniment-logs'):
            try:
                folder.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False,
                         prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), suffix='.log', dir=folder) as log:
                    self.last_log_path = Path(log.name)
                    log.write(f'Version: {getattr(self.app, "APP_VERSION", "unknown")}\n'
                              f'Source: {source}\nTarget: {target}\nSettings: {settings}\n')
                break
            except OSError:
                self.last_log_path = None
        try:
            result = self._export(source, target, settings, overwrite=overwrite,
                                  cancel_event=cancel_event, progress_callback=progress_callback,
                                  engine_callback=engine_callback)
        except BaseException:
            if self.last_log_path:
                try:
                    with self.last_log_path.open('a', encoding='utf-8') as log:
                        log.write('\n' + traceback.format_exc())
                except OSError:
                    pass  # Keep the processing error if the log disk becomes unavailable.
            raise
        if self.last_log_path:
            try:
                with self.last_log_path.open('a', encoding='utf-8') as log:
                    log.write('\nSUCCESS\n')
            except OSError:
                pass
        return result

    def _export(self, source, target, settings, *, overwrite=False,
                cancel_event=None, progress_callback=None, engine_callback=None):
        self.app.require_registration()
        settings.validate()
        source, target = Path(source).resolve(), Path(target).resolve()
        if source == target:
            raise ValueError('不能覆盖源视频，请另存为 _karaoke.mp4')
        if not source.is_file() or target.suffix.lower() != '.mp4':
            raise ValueError('请选择有效源视频及 MP4 输出路径')
        if target.exists() and not overwrite:
            raise FileExistsError(f'结果已存在：{target}')
        check_cancel(cancel_event)
        metadata = self.probe(source)
        video = next((s for s in metadata['streams'] if s['codec_type'] == 'video' and not s.get('disposition', {}).get('attached_pic')), None)
        tracks = [s for s in metadata['streams'] if s['codec_type'] == 'audio']
        if video is None or settings.audio_track > len(tracks):
            raise ValueError('没有视频或所选原唱音轨不存在')
        if video.get('codec_name') not in ('h264', 'hevc', 'mpeg4', 'av1', 'vp9', 'mpeg2video'):
            raise ValueError('该视频编码不能直接封装 MP4，请先使用格式转换')
        audio = tracks[settings.audio_track-1]
        duration = float(video.get('duration') or metadata['format'].get('duration') or 0)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('无法确定视频时长')
        if abs(float(audio.get('start_time', 0)) - float(video.get('start_time', 0))) > 0.1:
            raise ValueError('源音画起始偏移超过 0.1 秒，请先校正时间轴')
        model_settings = (settings.model, settings.engine, settings.denoise)
        if settings.model == 'mdx':
            if self.model_settings != model_settings:
                path = resolve_model(self.app, progress_callback, cancel_event)
                self.model = MDXInstrumental(path, settings.engine, settings.denoise)
                self.model_settings = model_settings
            if engine_callback:
                engine_callback(self.model.engine_label + ' · MDX Inst HQ 5')
        else:
            resolve_bs_roformer_model(self.app)
            if engine_callback:
                engine_callback('BS-RoFormer 高质量 · 独立推理进程')
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.h265-accompaniment-', dir=target.parent) as name:
            work = Path(name)
            mix, instrumental, weights, mux = (work / n for n in ('mix.f32', 'instrumental.f32', 'weights.f32', 'result.mp4'))
            source_wav = work / 'source.wav'
            bs_instrumental = work / 'bs-instrumental.wav'
            if progress_callback:
                progress_callback(0.02, '正在提取所选原唱音轨')
            extraction_target = source_wav if settings.model == 'bs_roformer' else mix
            extraction_format = ['-c:a', 'pcm_s16le'] if settings.model == 'bs_roformer' else ['-f', 'f32le']
            self.run([self.ffmpeg, '-v', 'error', '-y', '-i', str(source), '-map', f'0:{audio["index"]}',
                      '-vn', '-af', stable_audio_filter(SAMPLE_RATE, duration),
                      '-ac', '2', '-ar', str(SAMPLE_RATE), *extraction_format, str(extraction_target)], cancel_event, work)
            expected_samples = round(duration * SAMPLE_RATE)
            if settings.model == 'mdx':
                actual_samples = mix.stat().st_size // (4 * 2)
                if abs(actual_samples - expected_samples) > max(2, round(SAMPLE_RATE * .01)):
                    raise ValueError('原唱临时音频时长不稳定，已停止以避免整体时间偏移')
                self.model.separate(mix, instrumental, weights, cancel_event,
                                    (lambda f, m: progress_callback(0.05+0.85*f, m)) if progress_callback else None)
                instrumental_input = [ '-f', 'f32le', '-ar', str(SAMPLE_RATE), '-ac', '2', '-i', str(instrumental) ]
            else:
                if progress_callback:
                    progress_callback(0.05, 'BS-RoFormer 正在高质量分离伴奏')
                engine_name = self._run_bs_roformer(source_wav, bs_instrumental,
                                                    resolve_bs_roformer_model(self.app), settings.engine,
                                                    cancel_event, work)
                if engine_callback:
                    engine_callback(f'BS-RoFormer 高质量 · {engine_name}')
                instrumental_input = ['-i', str(bs_instrumental)]
            if progress_callback:
                progress_callback(0.92, '正在封装第一音轨原唱、第二音轨伴奏')
            self.run([self.ffmpeg, '-v', 'error', '-y', '-i', str(source), *instrumental_input,
                      '-map', f'0:{video["index"]}', '-map', f'0:{audio["index"]}', '-map', '1:a:0',
                      '-map_metadata', '0', '-map_chapters', '0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k',
                      '-metadata:s:a:0', 'title=Original', '-metadata:s:a:0', 'handler_name=Original',
                      '-metadata:s:a:1', 'title=Instrumental', '-metadata:s:a:1', 'handler_name=Instrumental',
                      '-metadata:s:a:1', 'language=und', '-disposition:a:0', 'default', '-disposition:a:1', '0',
                      '-movflags', '+faststart', str(mux)], cancel_event, work)
            result = self.probe(mux)
            output_video = next(s for s in result['streams'] if s['codec_type'] == 'video')
            output_audio = [s for s in result['streams'] if s['codec_type'] == 'audio']
            if (len(output_audio) != 2 or any(s['codec_name'] != 'aac' for s in output_audio)
                    or output_video['codec_name'] != video['codec_name']
                    or (output_video.get('width'), output_video.get('height')) != (video.get('width'), video.get('height'))
                    or abs(float(result['format']['duration']) - float(metadata['format']['duration'])) > 0.3
                    or abs(float(output_audio[1].get('duration', 0)) - duration) > 0.2):
                raise ValueError('双音轨输出校验失败，未替换目标文件')
            check_cancel(cancel_event)
            if target.exists() and not overwrite:
                raise FileExistsError(f'结果已存在：{target}')
            mux.replace(target)
        if progress_callback:
            progress_callback(1, '完成 · 音轨1原唱 / 音轨2伴奏')
        return target


def plan_jobs(sources, output_dir=None):
    """Stable collision avoidance; never select an input path as an output."""
    used = {Path(s).resolve() for s in sources}
    jobs = []
    for source in sources:
        source = Path(source).resolve()
        folder = Path(output_dir).resolve() if output_dir else source.parent
        target = folder / (source.stem + '_karaoke.mp4')
        counter = 2
        while target in used:
            target = folder / f'{source.stem}_karaoke_{counter}.mp4'
            counter += 1
        used.add(target)
        jobs.append((source, target))
    return jobs
