"""Local Real-ESRGAN restoration and cancellable video transport."""
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import numpy as np
from PIL import Image
from inference_engine import create_session
from restoration_models import MODELS, DEFAULT_MODEL

OUTPUT_CHOICES = {"原尺寸增强": "1x", "2 倍高清": "2x", "4 倍高清": "4x", "1080p（保持比例）": "1080p"}
DENOISE_CHOICES = {"关闭额外降噪": "off", "轻度降噪": "light", "强降噪": "strong"}


class RestorationCancelled(RuntimeError):
    pass


def check_cancel(event):
    if event is not None and event.is_set():
        raise RestorationCancelled("已停止画质修复")


@dataclass(frozen=True)
class RestoreOptions:
    size: str = "2x"
    denoise: str = "off"
    deinterlace: bool = False
    strength: float = 1.0
    engine: str = "auto"
    model: str = DEFAULT_MODEL

    def validate(self):
        if self.model not in MODELS:
            raise ValueError("不支持的画质修复模型")
        if self.size not in OUTPUT_CHOICES.values() or self.denoise not in DENOISE_CHOICES.values():
            raise ValueError("无效的输出尺寸或降噪选项")
        if self.engine not in ("auto", "cpu", "gpu") or not math.isfinite(self.strength) or not 0 <= self.strength <= 1:
            raise ValueError("修复强度必须为 0–100%，引擎必须为自动、CPU 或 GPU")


def output_size(width, height, mode):
    if mode == "1080p":
        scale = min(1920 / width, 1080 / height) if width >= height else min(1080 / width, 1920 / height)
    elif mode in ("1x", "2x", "4x"):
        scale = int(mode[0])
    else:
        raise ValueError("无效的输出尺寸")
    result = (max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2))
    if result[0] * result[1] > 3840 * 2160 or max(result) > 4096:
        raise ValueError("输出超过 4K，请选择较小倍率或 1080p")
    return result


class RealESRGAN:
    """Verified RGB float32 NCHW models, with model-specific tile context."""
    def __init__(self, path, engine="auto", tile=None, model=DEFAULT_MODEL):
        if model not in MODELS:
            raise ValueError("不支持的画质修复模型")
        self.spec = MODELS[model]
        path = Path(path)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest().upper() != self.spec.sha256:
            raise ValueError("Real-ESRGAN 模型缺失或校验失败，请重新安装完整程序")
        self.session, self.engine_label = create_session(path, engine, cpu_threads=4)
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].name != "image" or outputs[0].name != "restored"
                or inputs[0].type != "tensor(float)" or inputs[0].shape[:2] != [1, 3]):
            raise ValueError("Real-ESRGAN 接口不匹配：需要 image → restored，RGB float32 NCHW")
        self.tile = max(32, int(tile or self.spec.tile))

    def restore(self, image, size, strength=1.0, cancel_event=None):
        image = image.convert("RGB")
        width, height = image.size
        # Assemble directly at the requested size, avoiding a full 4x float image.
        output = Image.new("RGB", size)
        halo = self.spec.halo
        for y in range(0, height, self.tile):
            for x in range(0, width, self.tile):
                check_cancel(cancel_event)
                right, bottom = min(x + self.tile, width), min(y + self.tile, height)
                left0, top0 = max(0, x - halo), max(0, y - halo)
                right0, bottom0 = min(width, right + halo), min(height, bottom + halo)
                patch = np.asarray(image.crop((left0, top0, right0, bottom0)), dtype=np.float32) / 255.0
                tensor = np.ascontiguousarray(patch.transpose(2, 0, 1)[None])
                prediction = self.session.run(["restored"], {"image": tensor})[0]
                expected = (1, 3, (bottom0-top0)*4, (right0-left0)*4)
                if prediction.shape != expected or not np.isfinite(prediction).all():
                    raise ValueError("Real-ESRGAN 返回无效帧")
                rgb = np.rint(np.clip(prediction[0].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
                patch_out = Image.fromarray(rgb)
                # Resample with surrounding context so Lanczos has no tile-edge seams.
                dest = (round(x*size[0]/width), round(y*size[1]/height),
                        round(right*size[0]/width), round(bottom*size[1]/height))
                box = ((dest[0]*width/size[0]-left0)*4, (dest[1]*height/size[1]-top0)*4,
                       (dest[2]*width/size[0]-left0)*4, (dest[3]*height/size[1]-top0)*4)
                piece = patch_out.resize((dest[2]-dest[0], dest[3]-dest[1]), Image.Resampling.LANCZOS, box=box)
                output.paste(piece, dest[:2])
        check_cancel(cancel_event)
        if strength < 1:
            output = Image.blend(image.resize(size, Image.Resampling.LANCZOS), output, strength)
        return output


class ProcessGroup:
    """Watch cancellation even while Python is blocked reading/writing FFmpeg pipes."""
    def __init__(self, event, process_options):
        self.event = event
        self.options = process_options
        self.processes = []
        self.lock = threading.Lock()
        self.done = threading.Event()

    def __enter__(self):
        self.watcher = threading.Thread(target=self._watch, daemon=True)
        self.watcher.start()
        return self

    def _watch(self):
        while not self.done.wait(0.1):
            if self.event is not None and self.event.is_set():
                with self.lock:
                    for proc in self.processes:
                        if proc.poll() is None:
                            try:
                                proc.kill()
                            except OSError:
                                pass
                return

    def start(self, command, **kwargs):
        with self.lock:
            check_cancel(self.event)
            proc = subprocess.Popen(command, **kwargs, **self.options)
            self.processes.append(proc)
            return proc

    def __exit__(self, *_):
        self.done.set()
        self.watcher.join()
        for proc in self.processes:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream:
                    try:
                        stream.close()
                    except OSError:
                        pass


class RestorationService:
    """Uses the host's registration, bundled tools and output verification."""
    def __init__(self, app):
        self.app = app
        self.ffmpeg = app.find_binary("ffmpeg")
        self.ffprobe = app.find_binary("ffprobe")

    def inspect(self, source):
        result = subprocess.run([self.ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(source)],
                                capture_output=True, timeout=30, **self.app._hidden_process_options())
        if result.returncode:
            raise ValueError("无法读取视频文件")
        data = json.loads(result.stdout)
        stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
        if not stream:
            raise ValueError("文件没有视频画面")
        if stream.get("color_transfer") in ("smpte2084", "arib-std-b67") or stream.get("color_primaries") == "bt2020":
            raise ValueError("当前画质修复支持 SDR 视频；HDR 请先正确转换为 SDR")
        fps_text = stream.get("avg_frame_rate", "0/0")
        if fps_text in ("0/0", "0"):
            fps_text = stream.get("r_frame_rate", "25/1")
        fps = float(Fraction(fps_text))
        if not 1 <= fps <= 120:
            raise ValueError("暂不支持该视频的帧率（支持 1–120 帧/秒）")
        sar_text = stream.get("sample_aspect_ratio", "1:1")
        sar = float(Fraction(sar_text.replace(":", "/"))) if sar_text not in ("N/A", "0:1") else 1.0
        width, height = max(2, round(int(stream["width"]) * sar)), int(stream["height"])
        rotation = next((int(round(float(s["rotation"]))) % 360 for s in stream.get("side_data_list", []) if "rotation" in s), 0)
        if rotation not in (0, 90, 180, 270):
            raise ValueError("暂不支持任意角度旋转的视频，请先转为标准方向")
        if rotation in (90, 270):
            width, height = height, width
        if width * height > 3840 * 2160 or max(width, height) > 4096:
            raise ValueError("当前支持 4K 以内的输入视频")
        video_start = float(stream.get("start_time", 0))
        for audio in data["streams"]:
            if audio.get("codec_type") == "audio" and abs(float(audio.get("start_time", video_start)) - video_start) > 0.1:
                raise ValueError("此视频的音画起始时间相差较大，请先对齐时间轴后修复")
        duration = float(stream.get("duration") or data.get("format", {}).get("duration") or 0)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("无法确定视频时长")
        return {"width": width, "height": height, "fps": fps, "fps_text": fps_text, "duration": duration}

    def filters(self, info, options):
        filters = ["setpts=PTS-STARTPTS"]
        if options.deinterlace:
            filters.append("bwdif=mode=send_frame:parity=auto:deint=all")
        filters += [f"fps={info['fps_text']}", f"scale={info['width']}:{info['height']}:flags=lanczos", "setsar=1"]
        if options.denoise != "off":
            filters.append("hqdn3d=" + ("1.5:1.5:3:3" if options.denoise == "light" else "4:3:6:4.5"))
        return ",".join(filters)

    def preview(self, source, options, seconds=0, cancel_event=None, engine_callback=None):
        self.app.require_registration()
        options.validate()
        info = self.inspect(source)
        size = output_size(info["width"], info["height"], options.size)
        if not math.isfinite(seconds) or seconds < 0 or seconds >= info["duration"]:
            raise ValueError("预览时间必须位于视频时长内")
        check_cancel(cancel_event)
        spec = MODELS[options.model]
        model = RealESRGAN(self.app.find_resource(spec.file) or spec.file, options.engine, model=options.model)
        if engine_callback:
            engine_callback(f"{spec.name} · {model.engine_label}")
        frames = []
        # Decode one second of preceding context for temporal denoising.
        lead = min(seconds, 1.0)
        with ProcessGroup(cancel_event, self.app._hidden_process_options()) as group:
            for settings in (replace(options, denoise="off", deinterlace=False), options):
                command = [self.ffmpeg, "-v", "error", "-nostdin", "-ss", str(seconds-lead), "-i", str(source),
                           "-map", "0:v:0", "-vf", self.filters(info, settings), "-ss", str(lead),
                           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
                process = group.start(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                raw, error = process.communicate()
                check_cancel(cancel_event)
                if process.returncode or len(raw) != info["width"]*info["height"]*3:
                    raise ValueError("预览解码失败：" + error.decode("utf-8", "replace")[-500:])
                frames.append(Image.frombytes("RGB", (info["width"], info["height"]), raw))
        restored = model.restore(frames[1], size, options.strength, cancel_event)
        return frames[0].resize(size, Image.Resampling.LANCZOS), restored

    def export(self, source, target, options, *, overwrite=False, cancel_event=None,
               progress_callback=None, engine_callback=None):
        self.app.require_registration()
        options.validate()
        source, target = Path(source), Path(target)
        if source.resolve() == target.resolve():
            raise ValueError("不能覆盖源视频")
        if target.suffix.lower() != ".mp4":
            raise ValueError("画质修复输出必须为 MP4")
        if target.exists() and not overwrite:
            raise ValueError("输出已存在，请更换名称")
        info = self.inspect(source)
        size = output_size(info["width"], info["height"], options.size)
        media = self.app.probe_media(self.ffprobe, source)
        if not media:
            raise ValueError("无法读取音轨信息")
        check_cancel(cancel_event)
        spec = MODELS[options.model]
        model = RealESRGAN(self.app.find_resource(spec.file) or spec.file, options.engine, model=options.model)
        if engine_callback:
            engine_callback(f"{spec.name} · {model.engine_label}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".h265-restore-", dir=target.parent) as folder:
            video = Path(folder) / "frames.mp4"
            mux = Path(folder) / "result.mp4"
            with tempfile.TemporaryFile() as log, ProcessGroup(cancel_event, self.app._hidden_process_options()) as group:
                decoder = group.start([self.ffmpeg, "-v", "error", "-nostdin", "-i", str(source), "-map", "0:v:0",
                                       "-vf", self.filters(info, options), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                      stdout=subprocess.PIPE, stderr=log)
                encoder = group.start([self.ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                       "-s", f"{size[0]}x{size[1]}", "-r", info["fps_text"], "-i", "-", "-an",
                                       "-c:v", "libx265", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                                       "-profile:v", "main", "-tag:v", "hvc1", "-x265-params", "log-level=error:pools=4",
                                       str(video)], stdin=subprocess.PIPE, stderr=log)
                count, frame_bytes = 0, info["width"]*info["height"]*3
                started = time.monotonic()
                try:
                    while True:
                        check_cancel(cancel_event)
                        raw = decoder.stdout.read(frame_bytes)
                        if not raw:
                            break
                        if len(raw) != frame_bytes:
                            raise ValueError("视频解码出现不完整帧")
                        frame = Image.frombytes("RGB", (info["width"], info["height"]), raw)
                        restored = model.restore(frame, size, options.strength, cancel_event)
                        encoder.stdin.write(restored.tobytes())
                        count += 1
                        if progress_callback:
                            progress_callback(min(0.98, count/(info["fps"]*info["duration"])),
                                              f"已修复 {count} 帧 · {count/max(0.01,time.monotonic()-started):.2f} 帧/秒")
                    encoder.stdin.close()
                    decoder.wait()
                    encoder.wait()
                    check_cancel(cancel_event)
                    if decoder.returncode or encoder.returncode or count == 0:
                        raise ValueError("逐帧解码或编码失败")
                    if abs(count/info["fps"]-info["duration"]) > max(0.25, 2/info["fps"]):
                        raise ValueError("解码时长与源视频不一致，已取消输出")
                    command = [self.ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(video), "-i", str(source),
                               "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1", "-map_chapters", "1", "-c:v", "copy"]
                    for i, audio in enumerate(media.audio_streams):
                        command += [f"-c:a:{i}", "copy"] if audio.codec_name.lower() in self.app.COPYABLE_MP4_AUDIO else [f"-c:a:{i}", "aac", f"-b:a:{i}", "192k"]
                    command += ["-metadata:s:v:0", "rotate=0", "-movflags", "+faststart", str(mux)]
                    merger = group.start(command, stdout=subprocess.DEVNULL, stderr=log)
                    merger.wait()
                    check_cancel(cancel_event)
                    if merger.returncode:
                        raise ValueError("音视频合并失败")
                except Exception as exc:
                    check_cancel(cancel_event)
                    log.seek(0)
                    detail = log.read().decode("utf-8", "replace")[-1200:]
                    raise RuntimeError(f"{exc}\n{detail}".strip()) from exc
            actual = self.app.probe_media(self.ffprobe, mux)
            if not actual:
                raise ValueError("输出校验失败")
            self.app.verify_output(replace(media, width=size[0], height=size[1]), actual, "copy")
            if not actual.duration or abs(actual.duration-(media.duration or info["duration"])) > max(0.3, 2/info["fps"]):
                raise ValueError("输出时长校验失败")
            check_cancel(cancel_event)
            if not overwrite and target.exists():
                raise ValueError("输出文件已被其他程序创建，请更换名称")
            mux.replace(target)
        if progress_callback:
            progress_callback(1.0, f"完成：{target.name}")
