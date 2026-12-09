"""Remove soft subtitle streams without re-encoding the media."""

from pathlib import Path
import json
import math
import subprocess
import tempfile

from video_restoration import ProcessGroup, RestorationCancelled


VIDEO_EXTENSIONS = {'.mp4', '.mkv', '.mov', '.m4v', '.ts', '.m2ts', '.avi', '.webm', '.flv', '.wmv'}


def check_cancel(event):
    if event is not None and event.is_set():
        raise RestorationCancelled('已停止移除字幕轨道')


def plan_jobs(sources, output_dir=None, *, overwrite=False):
    """Create stable targets and never choose a source as its own output."""
    sources = [Path(source).resolve() for source in sources]
    used = set(sources)
    jobs = []
    for source in sources:
        folder = Path(output_dir).resolve() if output_dir else source.parent
        stem = source.stem + '_nosub'
        candidate = folder / f'{stem}{source.suffix}'
        number = 1
        while candidate in used or (candidate.exists() and not overwrite):
            candidate = folder / f'{stem}_{number}{source.suffix}'
            number += 1
        used.add(candidate)
        jobs.append((source, candidate))
    return jobs


class SubtitleRemovalService:
    def __init__(self, app):
        self.app = app
        self.ffmpeg = app.find_binary('ffmpeg')
        self.ffprobe = app.find_binary('ffprobe')

    def probe(self, path):
        result = subprocess.run(
            [self.ffprobe, '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30,
            **self.app._hidden_process_options(),
        )
        if result.returncode:
            raise ValueError('无法读取媒体：' + result.stderr[-1000:])
        return json.loads(result.stdout)

    @staticmethod
    def _streams(metadata, kind):
        return [stream for stream in metadata.get('streams', []) if stream.get('codec_type') == kind]

    def run(self, command, cancel_event, directory):
        check_cancel(cancel_event)
        log = directory / 'ffmpeg.log'
        with log.open('wb') as handle:
            with ProcessGroup(cancel_event, self.app._hidden_process_options()) as group:
                process = group.start(command, stdout=subprocess.DEVNULL, stderr=handle)
                code = process.wait()
        check_cancel(cancel_event)
        if code:
            raise ValueError('移除字幕轨道失败：' + log.read_text(encoding='utf-8', errors='replace')[-1800:])

    def export(self, source, target, *, remove_all=False, overwrite=False, cancel_event=None, progress_callback=None):
        self.app.require_registration()
        source, target = Path(source).resolve(), Path(target).resolve()
        if source == target or (target.exists() and source.exists() and source.samefile(target)):
            raise ValueError('不能覆盖源视频，请另存为 _nosub 文件')
        if not source.is_file() or target.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError('请选择有效的视频源文件和输出文件')
        if target.exists() and not overwrite:
            raise FileExistsError(f'结果已存在：{target}')
        check_cancel(cancel_event)
        metadata = self.probe(source)
        videos = self._streams(metadata, 'video')
        audios = self._streams(metadata, 'audio')
        subtitles = self._streams(metadata, 'subtitle')
        removed = [s for s in subtitles if remove_all or s.get('codec_name') in ('ass', 'ssa')]
        if not videos:
            raise ValueError('源文件没有视频轨道')
        if not subtitles:
            raise ValueError('源文件没有可移除的软字幕轨道；硬字幕无法通过此模块删除')
        if not removed:
            raise ValueError('源文件没有 ASS/SSA 轨道；可选择“全部软字幕”移除其他格式')
        expected = [s for s in metadata['streams'] if s not in removed]
        source_duration = float(metadata.get('format', {}).get('duration') or videos[0].get('duration') or 0)
        if not math.isfinite(source_duration) or source_duration <= 0:
            raise ValueError('无法确定源视频时长')
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.h265-nosub-', dir=target.parent) as name:
            work = Path(name)
            mux = work / target.name
            if progress_callback:
                progress_callback(.1, f'移除 {len(removed)} 条软字幕，开始重新封装')
            mapping = [arg for stream in removed for arg in ('-map', f'-0:{stream["index"]}')]
            self.run([
                self.ffmpeg, '-v', 'error', '-y', '-i', str(source),
                '-map', '0', *mapping, '-c', 'copy',
                '-map_metadata', '0', '-map_chapters', '0', str(mux),
            ], cancel_event, work)
            result = self.probe(mux)
            output_videos = self._streams(result, 'video')
            output_audios = self._streams(result, 'audio')
            def signature(stream):
                return tuple(stream.get(key) for key in ('codec_type', 'codec_name', 'width', 'height', 'sample_rate', 'channels'))
            if (len(output_videos) != len(videos) or len(output_audios) != len(audios)
                    or [signature(s) for s in result['streams']] != [signature(s) for s in expected]):
                raise ValueError('输出校验失败：视频或音频轨道发生变化')
            output_duration = float(result.get('format', {}).get('duration') or 0)
            if (not math.isfinite(output_duration) or output_duration <= 0
                    or abs(output_duration - source_duration) > max(.5, source_duration * .01)):
                raise ValueError('输出时长与源视频不匹配，未替换结果')
            check_cancel(cancel_event)
            if target.exists():
                if not overwrite:
                    raise FileExistsError(f'结果已存在：{target}')
            mux.replace(target)
        if progress_callback:
            progress_callback(1, f'完成 · 保留 {len(videos)} 个视频轨道、{len(audios)} 个音频轨道，已移除 {len(removed)} 条字幕')
        return target
