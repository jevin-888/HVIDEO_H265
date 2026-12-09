"""Automatic clean-MV replacement pipeline built on the H265 services."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from lyrics_log import LyricsTaskLog
import json
import math
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from typing import Callable, Optional, Sequence

from kugou_downloader import (KugouVideo, resolve_and_download, search_and_download,
                              search_mv_candidates, resolve_mv_candidate, download_file, parse_kugou_page,
                              resolve_kugou_artist, _looks_like_karaoke)
from mv_cache import MVCache
from timeline_alignment import TimelineAlignment, estimate_alignment
from lyrics import LyricsOptions, LyricsService, build_ass, save_project, verification_summary
from lyrics_reference import candidate_rank, candidate_text, clean_lyric_candidate, filter_sung_lyric_lines, parse_lyric_lines, search_lyrics, timed_lyric_lines
from lyrics_languages import subtitle_language_code
from song_catalog import (clean_song_name, display_song_name, match_song,
                          normalize_display_singer, pinyin_artist_aliases, read_catalog)
from overlay_detector import detect_overlay_regions


class PipelineError(RuntimeError):
    """Raised when an automatic replacement step cannot be completed."""


@dataclass(frozen=True)
class PipelineOptions:
    source: Path
    mv_source: str
    output: Path
    title: str = ""
    artist: str = ""
    sheet: Optional[Path] = None
    song_no: str = ""
    asr_language: str = "auto"
    asr_model: str = "qwen"
    engine: str = "auto"
    vocal_separation: str = "auto"
    watermark_rect: Optional[tuple[int, int, int, int]] = None
    watermark_rects: tuple[tuple[int, int, int, int], ...] = ()
    watermark_model: str = "sttn"
    watermark_engine: str = "auto"
    skip_watermark: bool = False
    sync_tolerance: float = 0.5
    overwrite: bool = False
    burn_lyrics: bool = False
    catalog_row: Optional[dict] = None


@dataclass(frozen=True)
class PipelineResult:
    output: Path
    ass: Path
    log: Path
    status: str
    review_reasons: tuple[str, ...]
    downloaded: Optional[KugouVideo]


# The screenshot's Kugou logo and burned-in title/credits occupy these areas.
# Keep the caption mask tight to avoid repainting the performer or stage.
# Explicit --watermark-rect values always override these defaults.
_STANDARD_OVERLAY_RECTS = (
    (1540, 10, 1920, 145),
    (0, 920, 760, 1010),
)


def suggest_watermark_rects(width: int, height: int) -> tuple[tuple[int, int, int, int], ...]:
    """Return scaled overlay regions for the standard 16:9 Kugou layout."""
    if width <= 0 or height <= 0 or abs(width / height - 16 / 9) > 0.04:
        return ()
    sx, sy = width / 1920.0, height / 1080.0
    result = []
    for left, top, right, bottom in _STANDARD_OVERLAY_RECTS:
        rect = (round(left * sx), round(top * sy), round(right * sx), round(bottom * sy))
        if 0 <= rect[0] < rect[2] <= width and 0 <= rect[1] < rect[3] <= height:
            result.append(rect)
    return tuple(result)


def _find_reference_lines(title: str, artist: str, duration: float, *, artist_aliases=(), cancel_event, progress_callback, return_timed=False):
    """Fetch matching public lyrics and return clean lines for forced alignment."""
    try:
        rows = search_lyrics(title, artist, artist_aliases=artist_aliases, cancel_event=cancel_event,
                             progress_callback=(lambda message: progress_callback(0.46, message))
                             if progress_callback else None)
        if not rows:
            raise ValueError("歌词搜索没有返回候选")
        row = min(rows, key=lambda item: candidate_rank(item, duration))
        row = clean_lyric_candidate(row, title, [artist, *artist_aliases])
        lines = filter_sung_lyric_lines(parse_lyric_lines(candidate_text(row)))
        # Preserve provider phrase spaces until alignment. Removing them
        # loses useful breaks such as "不要问我 / 一生曾经爱过多少人".
        if not lines:
            raise ValueError("候选歌词没有有效行")
        provider = str(row.get("provider") or "在线歌词参考")
        timed = timed_lyric_lines(row)
        # Keep only timed sung lines when a provider supplies them.  This
        # prevents metadata at 00:00 and an untimed preface from shifting the
        # first real lyric onto a spurious CTC peak.
        if timed:
            timed = [item for item in timed if item['text'] in lines]
            if len(timed) == len(lines):
                result = (lines, provider, "", timed)
                return result if return_timed else result[:3]
        result = (lines, provider, "", [])
        return result if return_timed else result[:3]
    except Exception as exc:
        result = ([], "", str(exc)[:300], [])
        return result if return_timed else result[:3]


def parse_rect(value: str) -> tuple[int, int, int, int]:
    parts = [part.strip() for part in str(value).split(",")]
    if len(parts) != 4:
        raise ValueError("水印区域必须是 left,top,right,bottom")
    try:
        left, top, right, bottom = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError("水印区域必须全部为整数") from exc
    if not (0 <= left < right and 0 <= top < bottom):
        raise ValueError("水印区域必须满足 left < right、top < bottom")
    return left, top, right, bottom


def parse_rects(value: str) -> tuple[tuple[int, int, int, int], ...]:
    """Parse one or more rectangles separated by semicolons."""
    parts = [part.strip() for part in str(value).split(";") if part.strip()]
    if not parts:
        raise ValueError("水印区域不能为空")
    return tuple(parse_rect(part) for part in parts)


def _duration(meta: dict) -> float:
    try:
        value = float(meta.get("format", {}).get("duration") or 0)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value) or value <= 0:
        raise PipelineError("无法读取视频时长")
    return value


def _probe(app, ffprobe: str, path: Path) -> dict:
    import subprocess

    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        **app._hidden_process_options(),
    )
    if result.returncode:
        raise PipelineError(f"FFprobe 失败：{result.stderr[-1200:]}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise PipelineError("FFprobe 返回的数据格式无效") from exc


def _copy_or_download(source: str, target: Path, callback, *, title='', artist='', artist_aliases=(), cache=None, validate=None) -> tuple[Path, Optional[KugouVideo]]:
    candidate = Path(source).expanduser()
    if not str(source).strip():
        return target, search_and_download(title, artist, target, artist_aliases=artist_aliases,
                                           progress_callback=callback)
    if candidate.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate.resolve(), target)
        return target, None
    if not source.startswith(("http://", "https://")):
        raise PipelineError("MV 来源必须是本地视频文件、酷狗页面地址或直接视频地址")
    if cache is not None:
        cached, video, _ = cache.fetch({'url': source}, lambda: parse_kugou_page(source),
            lambda url, path: download_file(url, path, progress_callback=callback), validate)
        shutil.copy2(cached, target)
        return target, video
    return target, resolve_and_download(source, target, progress_callback=callback)


def _validate_cached_mv(app, service, path):
    try:
        metadata = _probe(app, service.ffprobe, path)
        _duration(metadata)
        streams = metadata.get('streams', [])
        if not any(s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic') for s in streams):
            raise ValueError('MV 没有有效视频画面')
        if not any(s.get('codec_type') == 'audio' for s in streams):
            raise ValueError('MV 没有音轨，无法验证版本与时间轴')
    except PipelineError as exc:
        raise ValueError(str(exc)) from exc


def _karaoke_subtitle_evidence(visual_check):
    """Flag suspected lyric bands conservatively, including non-bottom text."""
    diagnostics = visual_check.diagnostics or {}
    regions = diagnostics.get('dynamic_subtitle_regions') or []
    evidence = []
    bands = {}
    for index, frame in enumerate(diagnostics.get('frames') or []):
        shape = frame.get('shape') or ()
        if frame.get('status') != 'complete' or len(shape) < 2 or min(shape[:2]) <= 0:
            continue
        height, width = shape[:2]
        for item in frame.get('detections') or []:
            rect = item.get('rectangle') or ()
            text = str(item.get('text') or '').strip()
            score = item.get('confidence')
            if len(rect) != 4 or not text or score is None or score < .65:
                continue
            left, top, right, bottom = rect
            if not (0 < bottom - top <= height * .18 and right - left >= width * .12):
                continue
            # Nearby vertical bands overlap so a small OCR box shift cannot
            # hide subtitles. A changing line in the middle/top also counts.
            center = (top + bottom) / (2 * height)
            entry = dict(frame=index + 1, text=text, rectangle=list(rect), confidence=score)
            evidence.append(entry)
            for band in (int(center * 10), int(center * 10) + 1):
                bands.setdefault(band, []).append((index, text, top / height))
    suspect = any(len({i for i, _, _ in rows}) >= 3 and
                  (all(y >= .55 for _, _, y in rows) or
                   len({text for _, text, _ in rows}) >= 3)
                  for rows in bands.values())
    return dict(detected=bool(regions) or suspect, regions=regions, observations=evidence)


def _check_mv_subtitles(app, service, source, metadata, duration, work, task_log):
    """Shared mandatory gate for search, cached and manually supplied videos."""
    video = next((s for s in metadata.get('streams', []) if s.get('codec_type') == 'video'
                  and not s.get('disposition', {}).get('attached_pic')), {})
    report = work / 'overlay-detection.json'
    try:
        detection = detect_overlay_regions(
            service.ffmpeg, source, work, hidden_options=app._hidden_process_options(),
            output_width=int(video.get('width') or 0), output_height=int(video.get('height') or 0),
            sample_fps=.5, duration=duration, diagnostics_path=report)
        evidence = _karaoke_subtitle_evidence(detection)
        check = dict(method=detection.method, error=detection.error, samples=detection.samples,
                     subtitle_evidence=evidence, diagnostics=detection.diagnostics or {})
        if detection.error or not detection.method.startswith('rapidocr-') or detection.samples < 3:
            check['rejection'] = 'MV OCR 检查失败或有效样本不足，无法确认无卡拉 OK 字幕；禁止使用'
        elif evidence['detected']:
            check['rejection'] = 'MV 检出卡拉 OK 或疑似歌词字幕；禁止使用，继续寻找无字幕版本'
        else:
            check['rejection'] = ''
    except Exception as exc:
        check = dict(method='precheck-error', error=str(exc), samples=0,
                     rejection='MV OCR 检查失败，无法确认无卡拉 OK 字幕；禁止使用')
    # Persist the actual evidence in the per-song log before temporary work
    # cleanup. No dangling diagnostic paths in the final report.
    task_log.write('MV 卡拉 OK 字幕强制检查', json.dumps(check, ensure_ascii=False))
    return check


def _download_matching_mv(app, service, source, target, source_duration, *, title, artist,
                          artist_aliases, version_title, cancel_event, progress_callback,
                          download_progress, task_log, cache=None):
    """Try distinct candidates; only an acoustically stable full MV proceeds."""
    attempts = []
    report_path = target.with_name('mv-search.json')
    def save():
        payload = dict(title=title, artist=artist,
            version_title=version_title, source_duration=source_duration, attempts=attempts)
        _write_manifest(report_path, payload)
        task_log.write('MV 匹配记录', json.dumps(payload, ensure_ascii=False))
    def check_cancel():
        if cancel_event.is_set():
            raise PipelineError('用户已停止 MV 匹配')
    check_cancel()
    save()
    def search():
        rows = search_mv_candidates(title, artist, artist_aliases=artist_aliases,
            source_duration=source_duration, version_title=version_title, cancel_event=cancel_event)
        task_log.write('MV 搜索候选', json.dumps(rows, ensure_ascii=False))
        return rows
    query = dict(title=title, artist=artist, artist_aliases=list(artist_aliases),
                 version_title=version_title, source_duration=round(source_duration, 3))
    candidates = cache.candidates(query, search) if cache is not None else search()
    for number, candidate in enumerate(candidates, 1):
        check_cancel()
        trial_path = target.with_name(f'mv-candidate-{number}.mp4')
        attempt = dict(number=number, mvhash=candidate['mvhash'],
            title=candidate.get('songname') or candidate.get('songname_original'),
            artist=candidate.get('singername'), search_duration=candidate.get('duration'), status='trying')
        attempts.append(attempt)
        save()
        task_log.write('尝试 MV 候选', json.dumps(attempt, ensure_ascii=False))
        if progress_callback:
            progress_callback(.04, f'匹配 MV {number}：{attempt["title"]}')
        try:
            if _looks_like_karaoke(str(candidate.get('songname') or '') + ' ' + str(candidate.get('songname_original') or '')):
                raise PipelineError('候选标注卡拉 OK / KTV / 歌词版本；禁止使用')
            if cache is not None:
                cached, video, hit = cache.fetch({'mvhash': str(candidate['mvhash']).casefold()},
                    lambda: resolve_mv_candidate(candidate),
                    lambda url, path: download_file(url, path, progress_callback=download_progress),
                    lambda path: _validate_cached_mv(app, service, path))
                check_cancel()
                shutil.copy2(cached, trial_path)
                attempt['cache'] = dict(hit=hit, path=str(cached))
                if progress_callback:
                    progress_callback(.20, '复用已下载 MV，校验歌曲时间轴' if hit else 'MV 已保存缓存，校验歌曲时间轴')
            else:
                video = resolve_mv_candidate(candidate)
                download_file(video.media_url, trial_path, progress_callback=download_progress)
            attempt['download'] = asdict(video)
            if _looks_like_karaoke(video.title):
                raise PipelineError('MV 详情标注卡拉 OK / KTV / 歌词版本；禁止使用')
            save()
            check_cancel()
            metadata = _probe(app, service.ffprobe, trial_path)
            duration = _duration(metadata)
            attempt['actual_duration'] = duration
            # Search metadata can describe a different release. The acoustic
            # alignment below decides whether a shorter/longer edit is usable.
            if not any(s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic')
                       for s in metadata.get('streams', [])):
                raise PipelineError('候选没有有效视频画面')
            if not any(s.get('codec_type') == 'audio' for s in metadata.get('streams', [])):
                raise PipelineError('MV 没有音轨，无法验证版本与时间轴')
            check = _check_mv_subtitles(app, service, trial_path, metadata, duration,
                                        trial_path.parent / f'mv-candidate-{number}-ocr', task_log)
            attempt['karaoke_check'] = check
            save()
            check_cancel()
            if check['rejection']:
                raise PipelineError(check['rejection'])
            alignment = estimate_alignment(service.ffmpeg, source, trial_path,
                source_duration, duration, app._hidden_process_options(), max_offset=30.0)
            check_cancel()
            if alignment is None:
                raise PipelineError('音频匹配点不足，无法确定时间轴')
            attempt['alignment'] = asdict(alignment)
            if alignment.review_reasons or alignment.confidence < .55 or alignment.spread > .35:
                raise PipelineError('音频版本或时间轴不匹配：' + '；'.join(alignment.review_reasons or
                    (f'置信度 {alignment.confidence:.3f}，偏移跨度 {alignment.spread:.3f} 秒',)))
            trial_path.replace(target)
            attempt.update(status='selected', message='实际时长与音频时间轴校验通过')
            save()
            task_log.write('选中 MV', json.dumps(attempt, ensure_ascii=False))
            return video, duration, alignment, attempts
        except Exception as exc:
            attempt.update(status='cancelled' if cancel_event.is_set() else 'rejected', message=str(exc))
            save()
            task_log.write('MV 候选未采用', json.dumps(attempt, ensure_ascii=False))
            check_cancel()
        finally:
            trial_path.unlink(missing_ok=True)
            trial_path.with_name(trial_path.name + '.part').unlink(missing_ok=True)
    raise PipelineError(f'已尝试 {len(attempts)} 个 MV，均未通过无卡拉 OK 字幕、版本或时间轴校验；详见歌曲错误日志')


def _detect_content_crop(service, source: Path, work: Path) -> str:
    """Detect pillar/letterbox bars and return a safe crop filter."""
    import re
    result = subprocess.run(
        [service.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "info", "-i", str(source),
         "-t", "2", "-vf", "cropdetect=24:16:0", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    matches = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", result.stderr)
    if not matches:
        return "scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080"
    width, height, left, top = (int(value) for value in matches[-1])
    if width < 320 or height < 180:
        return "scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080"
    return f"crop={width}:{height}:{left}:{top},scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080"


def _align_video(app, service, source: Path, target: Path, alignment: TimelineAlignment, duration: float, work: Path, cancel_event, progress_callback, *, candidate_duration: Optional[float] = None) -> None:
    """Trim and normalize the MV, filling missing time with moving scene clips."""
    crop_filter = _detect_content_crop(service, source, work)
    missing_head = max(0.0, alignment.pad_head)
    missing_tail = max(0.0, alignment.pad_tail)
    if missing_head > 0.03 or missing_tail > 0.03:
        if not candidate_duration or candidate_duration <= alignment.trim_head + 1:
            raise PipelineError('MV 时长不足，无法选择可用画面片段补齐时间轴')
        body_duration = duration - missing_head - missing_tail
        if body_duration <= 0:
            raise PipelineError('MV 可对齐画面时长不足，无法补齐')
        graph, output_labels = [], []
        for kind, span in (('head', missing_head), ('body', body_duration), ('tail', missing_tail)):
            if span <= 0.03:
                continue
            if kind == 'body':
                label = 'body'
                graph.append(f'[0:v]trim=start={alignment.trim_head:.3f}:duration={span:.3f},setpts=PTS-STARTPTS,{crop_filter}[{label}]')
                output_labels.append(f'[{label}]')
                continue
            chunk = min(3.0, max(0.5, (candidate_duration - alignment.trim_head) / 8))
            count = max(1, math.ceil(span / chunk))
            length = span / count
            latest_start = max(0.0, candidate_duration - length)
            for index in range(count):
                start = latest_start * ((index + .5) / count)
                label = f'{kind}{index}'
                graph.append(f'[0:v]trim=start={start:.3f}:duration={length:.3f},setpts=PTS-STARTPTS,{crop_filter}[{label}]')
                output_labels.append(f'[{label}]')
        graph.append(''.join(output_labels) + f'concat=n={len(output_labels)}:v=1:a=0,trim=duration={duration:.3f},setpts=PTS-STARTPTS[v]')
        command = [service.ffmpeg, '-hide_banner', '-nostdin', '-loglevel', 'error', '-y', '-i', str(source),
                   '-an', '-filter_complex', ';'.join(graph), '-map', '[v]', '-c:v', 'libx264',
                   '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)]
        service.run(command, work, cancel_event)
        if progress_callback:
            progress_callback(.32, f'时间轴已对齐：裁头 {alignment.trim_head:.2f} 秒，插入动态画面 {missing_head + missing_tail:.2f} 秒')
        return
    filters = [f"trim=start={alignment.trim_head:.3f}:duration={duration:.3f}", "setpts=PTS-STARTPTS", crop_filter,
               f'trim=duration={duration:.3f}', 'setpts=PTS-STARTPTS']
    command = [
        service.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
        "-an", "-vf", ",".join(filters), "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
    ]
    service.run(command, work, cancel_event)
    if progress_callback:
        progress_callback(0.32, f"时间轴已对齐：裁头 {alignment.trim_head:.2f} 秒，补头 {alignment.pad_head:.2f} 秒，补尾 {alignment.pad_tail:.2f} 秒")


def _fast_remove_overlays(service, source: Path, target: Path, rects, work: Path, cancel_event, progress_callback) -> None:
    """Fast full-video fallback for demo validation; quality still needs review."""
    metadata = service.probe(source)
    stream = next((item for item in metadata.get("streams", []) if item.get("codec_type") == "video"), {})
    width, height = int(stream.get("width") or 0), int(stream.get("height") or 0)
    if width < 3 or height < 3:
        raise PipelineError("快速滤镜无法读取有效视频尺寸")
    filters = []
    for left, top, right, bottom in rects:
        x, y = max(1, left), max(1, top)
        w, h = min(right - left, width - x - 1), min(bottom - top, height - y - 1)
        if w < 1 or h < 1:
            raise PipelineError(f"快速滤镜区域无效：{left},{top},{right},{bottom}")
        filters.append(f"delogo=x={x}:y={y}:w={w}:h={h}")
    service.run([
        service.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
        "-an", "-vf", ",".join(filters), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", str(target),
    ], work, cancel_event)
    if progress_callback:
        progress_callback(0.46, "快速滤镜已完成右上水印和下方硬字幕区域处理（需人工检查修复质量）")


def _opencv_remove_overlays(service, source: Path, target: Path, rects, work: Path, cancel_event, progress_callback) -> None:
    """Fast frame inpainting for static logos detected by OCR."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise PipelineError("OpenCV 修复后端不可用，请选择 STTN") from exc
    metadata = service.probe(source)
    stream = next((item for item in metadata.get("streams", []) if item.get("codec_type") == "video"), {})
    width, height = int(stream.get("width") or 0), int(stream.get("height") or 0)
    fps = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "30/1"
    if width < 3 or height < 3:
        raise PipelineError("OpenCV 修复无法读取有效视频尺寸")
    # Logo masks are small and static; run Telea at half resolution and scale
    # the repaired frame back to the source size to keep batch processing fast.
    work_width, work_height = max(2, width // 2), max(2, height // 2)
    mask = np.zeros((work_height, work_width), dtype=np.uint8)
    for left, top, right, bottom in rects:
        margin = 24
        mask[max(0, (top - margin) // 2):min(work_height, (bottom + margin + 1) // 2),
             max(0, (left - margin) // 2):min(work_width, (right + margin + 1) // 2)] = 255
    decode = [service.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(source),
              "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    temp_video = work / "opencv-clean.mp4"
    encode = [service.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
              "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
              "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(temp_video)]
    import subprocess
    decoder = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **service.app._hidden_process_options())
    encoder = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=subprocess.PIPE, **service.app._hidden_process_options())
    frame_bytes = width * height * 3
    count = 0
    try:
        while True:
            if cancel_event.is_set():
                raise PipelineError("用户已停止水印处理")
            raw = decoder.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
            small = cv2.resize(frame, (work_width, work_height), interpolation=cv2.INTER_AREA)
            repaired = cv2.inpaint(small, mask, 3, cv2.INPAINT_TELEA)
            restored = cv2.resize(repaired, (width, height), interpolation=cv2.INTER_LANCZOS4)
            encoder.stdin.write(restored.tobytes())
            count += 1
            if progress_callback and count % 30 == 0:
                progress_callback(min(0.46, count / max(1, int(float(metadata.get("format", {}).get("duration") or 1) * 30)) * 0.46),
                                  f"OpenCV 已处理 {count} 帧")
    finally:
        decoder.stdout.close()
        encoder.stdin.close()
        decoder.wait()
        encoder.wait()
    if decoder.returncode != 0 or encoder.returncode != 0 or not temp_video.is_file():
        detail = encoder.stderr.read().decode("utf-8", "replace")[-1000:] if encoder.stderr else ""
        raise PipelineError(f"OpenCV 视频修复失败：{detail}")
    service.run([service.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", str(temp_video), "-i", str(source),
                 "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1", "-c:v", "copy", "-c:a", "copy", str(target)],
                work, cancel_event)
    temp_video.unlink(missing_ok=True)
    if progress_callback:
        progress_callback(0.46, f"OpenCV 自动修复完成，共 {count} 帧")


def _write_manifest(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def valid_song_code(code):
    return bool(re.fullmatch(r'[A-Za-z0-9_-]+', code)) and code.upper() not in {
        'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}


def run_pipeline(app, options, *, progress_callback=None, cancel_event=None):
    code = options.song_no.strip()
    if not code:
        rows = read_catalog(str(options.sheet) if options.sheet else None)
        row = match_song(rows, options.source)
        if row is None:
            raise PipelineError('无法确定歌曲编号，请选择歌曲数据或提供 --song-no')
        code = row['song_no']
        options = replace(options, catalog_row=row)
    if not valid_song_code(code):
        raise PipelineError('歌曲编号无效，不能生成文件名')
    options = replace(options, song_no=code, output=Path(options.output).with_name(code + '.mkv'))
    if options.output.resolve() == Path(options.source).resolve():
        raise PipelineError('输出不能覆盖原歌曲视频')
    task_log = LyricsTaskLog(Path(options.output).with_suffix(".error.log"), append=True)
    task_log.write("流水线参数", json.dumps(asdict(options), ensure_ascii=False, default=str))
    def progress(fraction, message):
        task_log.write("流水线进度", f"{fraction:.1%} {message}")
        if progress_callback:
            progress_callback(fraction, message)
    try:
        return _run_pipeline(app, options, progress_callback=progress,
                             cancel_event=cancel_event, task_log=task_log)
    except Exception:
        task_log.exception("流水线失败")
        raise


def _ass_filter(path):
    value = str(path).replace(chr(92), "/").replace(":", r"\:")
    value = value.replace("'", "'" + chr(92) + "''")
    return "ass=filename='" + value + "'"


def _mux_ass_tracks(service, video, source, ass_path, output, source_audio, language,
                    work, cancel_event=None, *, burned=False):
    """Copy the clean picture and original audio; let the player render ASS."""
    service.run([
        service.ffmpeg, "-v", "error", "-y",
        "-i", str(video), "-i", str(source), "-f", "ass", "-i", str(ass_path),
        "-map", "0:v:0", "-map", f"1:{source_audio[0]['index']}", "-map", f"1:{source_audio[1]['index']}", "-map", "2:s:0",
        "-map_metadata", "1", "-map_chapters", "1", "-c", "copy",
        "-metadata:s:a:0", "title=Original", "-metadata:s:a:1", "title=Instrumental",
        "-disposition:a:0", "default", "-disposition:a:1", "0",
        "-metadata:s:s:0", f"language={subtitle_language_code(language)}",
        "-metadata:s:s:0", f"title={language} Lyrics",
        "-disposition:s:0", "0" if burned else "default", str(output),
    ], work, cancel_event)


def _overlay_frame_intervals(mask_info, fps):
    intervals = mask_info.get('intervals_seconds')
    if intervals is None:
        return None
    return tuple((max(0, math.floor(lo*fps+1e-9)), max(0, math.ceil(hi*fps-1e-9)-1)) for lo,hi in intervals)


def _run_pipeline(
    app,
    options: PipelineOptions,
    *,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    task_log=None,
) -> PipelineResult:
    """Run one automatic replacement and publish only after validation."""
    source = Path(options.source).expanduser().resolve()
    output = Path(options.output).expanduser().resolve()
    if not source.is_file():
        raise PipelineError(f"原歌曲视频不存在：{source}")
    if output == source:
        raise PipelineError("输出不能覆盖原歌曲视频")
    if output.suffix.lower() != ".mkv":
        raise PipelineError("自动替换输出必须使用 .mkv")
    if output.exists() and not options.overwrite:
        raise PipelineError(f"输出已存在：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    service = LyricsService(app)
    service.task_log = task_log
    meta, source_video, source_audio, source_duration = service.inspect(source)
    title, artist = clean_song_name(options.title), normalize_display_singer(options.artist)
    version_title = title
    song_no = options.song_no.strip()
    artist_aliases = []
    if options.catalog_row is not None:
        row = options.catalog_row
        version_title = clean_song_name(row.get('song_name', title))
        if song_no != str(row.get('song_no', '')).strip():
            raise PipelineError('选中数据与歌曲编号不一致')
        title = display_song_name(row.get('song_name', ''))
        artist = normalize_display_singer(row.get('singer_name', ''))
        artist_aliases.extend(row.get('singer_aliases', []) if isinstance(row.get('singer_aliases'), list) else [])
    elif options.sheet or not (title and artist):
        rows = read_catalog(str(options.sheet) if options.sheet else None)
        row = next((item for item in rows if song_no and item["song_no"] == song_no), None) if song_no else match_song(rows, source)
        if row is None:
            raise PipelineError("数据表中找不到当前歌曲；请提供 --title、--artist 或 --song-no")
        version_title = clean_song_name(row.get('song_name', title))
        song_no = song_no or row["song_no"]
        title = title or display_song_name(row["song_name"])
        artist = artist or normalize_display_singer(row["singer_name"])
        artist_aliases.extend(row.get("singer_aliases", []) if isinstance(row.get("singer_aliases", []), list) else [])
    if not title or not artist:
        raise PipelineError("缺少歌名或歌手，无法可靠执行音频歌词识别")
    # A pinyin artist in the sheet must be resolved before the automatic MV
    # search; Kugou generally indexes the Chinese artist spelling.
    artist_aliases.extend(pinyin_artist_aliases(artist))
    if not re.search(r'[\u3400-\u9fff]', artist):
        provider_artist = resolve_kugou_artist(title, artist,
                                               artist_aliases=tuple(dict.fromkeys(artist_aliases)))
        if provider_artist != artist:
            task_log.write('歌手名称转换', json.dumps({'catalog': artist, 'provider': provider_artist}, ensure_ascii=False)) if task_log else None
            artist = provider_artist

    if progress_callback:
        progress_callback(0.02, f"准备：{title} - {artist}")
    cancel_event = cancel_event or threading.Event()
    work_context = tempfile.TemporaryDirectory(prefix=".h265-pipeline-", dir=output.parent)
    with work_context as temp_name:
        work = Path(temp_name)
        task_log.write("工作目录", work)
        cache = MVCache(cancel=cancel_event, log=lambda message: task_log.write('MV 缓存', message))
        task_log.write('MV 缓存目录', cache.root)
        downloaded_path = work / "downloaded-mv.mp4"

        def download_progress(done: int, total: Optional[int]) -> None:
            if cancel_event.is_set():
                raise PipelineError('用户已停止下载')
            if progress_callback:
                text = f"下载无字幕 MV：{done / total:.0%}" if total else f"下载无字幕 MV：{done / 1048576:.1f} MB"
                progress_callback(0.05 + min(0.20, done / total * 0.20) if total else 0.10, text)

        if cancel_event.is_set():
            raise PipelineError('用户已停止当前歌曲')
        mv_attempts = []
        if not options.mv_source.strip():
            downloaded, downloaded_duration, alignment, mv_attempts = _download_matching_mv(
                app, service, source, downloaded_path, source_duration, title=title, artist=artist,
                artist_aliases=tuple(dict.fromkeys(artist_aliases)),
                version_title=version_title,
                cancel_event=cancel_event, progress_callback=progress_callback,
                download_progress=download_progress, task_log=task_log, cache=cache)
        else:
            _, downloaded = _copy_or_download(options.mv_source, downloaded_path, download_progress,
                                          title=title, artist=artist,
                                          artist_aliases=tuple(dict.fromkeys(artist_aliases)), cache=cache,
                                          validate=lambda path: _validate_cached_mv(app, service, path))
            downloaded_meta = _probe(app, service.ffprobe, downloaded_path)
            downloaded_duration = _duration(downloaded_meta)
            if downloaded is not None and _looks_like_karaoke(downloaded.title):
                raise PipelineError('手动 MV 标注卡拉 OK / KTV / 歌词版本；禁止使用')
            check = _check_mv_subtitles(app, service, downloaded_path, downloaded_meta,
                                        downloaded_duration, work / 'manual-mv-ocr', task_log)
            if check['rejection']:
                raise PipelineError(check['rejection'])
            alignment = estimate_alignment(
                service.ffmpeg, source, downloaded_path, source_duration, downloaded_duration,
                app._hidden_process_options(),
            )
        if alignment is None:
            raise PipelineError("无法从 MV 音频确定时间轴，请人工确认裁剪头尾")
        if alignment.review_reasons:
            review_reasons = list(alignment.review_reasons)
        else:
            review_reasons = []
        if alignment.trim_head > downloaded_duration - 1:
            raise PipelineError("自动对齐结果超出 MV 时长，请人工确认")
        if progress_callback:
            progress_callback(0.25, f"MV 对齐分析：偏移 {alignment.offset:+.2f} 秒，置信度 {alignment.confidence:.3f}")

        aligned_video = work / "aligned-mv.mp4"
        _align_video(app, service, downloaded_path, aligned_video, alignment, source_duration, work,
                     cancel_event, progress_callback, candidate_duration=downloaded_duration)
        clean_video = work / "clean-mv.mp4"
        rects = options.watermark_rects or ((options.watermark_rect,) if options.watermark_rect else ())
        aligned_meta = _probe(app, service.ffprobe, aligned_video)
        video_stream = next((item for item in aligned_meta.get("streams", []) if item.get("codec_type") == "video"), {})
        detection = None
        if not rects and not options.skip_watermark:
            width, height = int(video_stream.get("width") or 0), int(video_stream.get("height") or 0)
            try:
                detection = detect_overlay_regions(
                    service.ffmpeg, aligned_video, work, hidden_options=app._hidden_process_options(),
                    output_width=width, output_height=height,
                    progress_callback=(lambda message: progress_callback(0.33, message)) if progress_callback else None,
                    diagnostics_callback=lambda stage, details: task_log.write(
                        "OCR / " + stage, json.dumps(details, ensure_ascii=False)),
                )
                rects = detection.rectangles
                task_log.write("覆盖层检测", json.dumps(detection.as_dict(), ensure_ascii=False))
                _write_manifest(work / "overlay-detection.json", detection.as_dict())
            except Exception as exc:
                task_log.exception("覆盖层检测异常（完整 traceback）")
                review_reasons.append(f"自动检测覆盖层失败，未执行去水印：{str(exc)[:160]}")
            if not rects:
                review_reasons.append("自动检测未得到可靠文字区域，未套用固定坐标、未执行去水印；必须人工确认")
                if progress_callback:
                    progress_callback(0.33, "未检测到可靠覆盖层：跳过去水印并标记人工审核")
        if options.skip_watermark or not rects:
            shutil.copy2(aligned_video, clean_video)
            review_reasons.append("未执行 AI 去水印，请人工检查视频中的水印和硬字幕")
            if progress_callback:
                progress_callback(0.34, "跳过去水印：等待审核确认")
        elif options.watermark_model == "fast":
            _fast_remove_overlays(service, aligned_video, clean_video, rects, work, cancel_event, progress_callback)
            review_reasons.append("使用快速 delogo 滤镜，需人工检查自动检测区域修复质量")
        elif options.watermark_model == "opencv":
            _opencv_remove_overlays(service, aligned_video, clean_video, rects, work, cancel_event, progress_callback)
            review_reasons.append("使用 OpenCV Telea 自动修复，需人工抽帧检查边缘纹理")
        else:
            from rk3566_h265_transcoder import remove_watermark_video

            model_name = "sttn_det_fp32.onnx" if options.watermark_model == "sttn" else "lama_fp32.onnx"
            model_path = Path(app.find_resource(f"models/{model_name}") or "")
            if not model_path.is_file():
                raise PipelineError(f"去水印模型缺失：{model_name}")
            # Repair each independently detected region in its own pass. A
            # single mask containing distant logos creates one large crop and
            # makes STTN repaint the unrelated scene between them.
            from PIL import Image, ImageDraw
            width = int(video_stream.get("width") or 0)
            height = int(video_stream.get("height") or 0)
            current = aligned_video
            timed_info = app.probe_video(service.ffprobe, aligned_video)
            if timed_info is None:
                raise PipelineError('无法读取已对齐视频的帧率，不能定位文字出现区间')
            for index, rect in enumerate(rects):
                last = index == len(rects) - 1
                target = clean_video if last else work / f"clean-mv-{index + 1}.mp4"
                painted_mask = Image.new("L", (width, height), 0)
                ImageDraw.Draw(painted_mask).rectangle(rect, fill=255)
                mask_info = ((detection.diagnostics or {}).get("masks", []) if detection else [])
                if index < len(mask_info):
                    mask_path = Path(mask_info[index]["path"])
                    with Image.open(mask_path) as image:
                        painted_mask = image.convert("L")
                    task_log.write("去文字蒙版", json.dumps(mask_info[index], ensure_ascii=False))
                    if mask_info[index].get('requires_review'):
                        review_reasons.append('短时文字按 OCR 出现区间处理，需审核转场和修复画面')
                remove_watermark_video(
                    current,
                    target,
                    ffmpeg=service.ffmpeg,
                    ffprobe=service.ffprobe,
                    rectangle=None,
                    painted_mask=painted_mask,
                    watermark_intervals=(_overlay_frame_intervals(mask_info[index], timed_info.fps)
                                         if index < len(mask_info) else None),
                    feather=(2 if index < len(mask_info) and mask_info[index]["mode"] == "temporal-glyphs"
                             else 5 if index < len(mask_info) and mask_info[index]["mode"] in ('temporal-subtitle-band','timed-text') else 8),
                    model_path=model_path,
                    model_kind=options.watermark_model,
                    compute_engine=options.watermark_engine,
                    crf=18,
                    preset="medium",
                    audio_mode="copy",
                    overwrite=False,
                    progress_callback=(lambda fraction, message, offset=index: progress_callback(
                        0.25 + (offset + fraction) * 0.20 / max(len(rects), 1), message
                    )) if progress_callback else None,
                    cancel_event=cancel_event,
                )
                if current != aligned_video:
                    current.unlink(missing_ok=True)
                current = target

        overlay_verification = None
        if detection is not None and rects and not options.skip_watermark:
            # Inspect the clean picture before adding new lyric subtitles. Otherwise
            # a successful encoder return hides partial masks and missed text.
            verification_work = work / 'overlay-verification'
            verification_work.mkdir(exist_ok=True)
            overlay_verification = detect_overlay_regions(
                service.ffmpeg, clean_video, verification_work,
                hidden_options=app._hidden_process_options(), output_width=width, output_height=height,
                progress_callback=(lambda message: progress_callback(0.46, '去文字复检：' + message)) if progress_callback else None,
                diagnostics_callback=lambda stage, details: task_log.write(
                    '去文字复检 / ' + stage, json.dumps(details, ensure_ascii=False)),
            )
            if overlay_verification.error:
                review_reasons.append('去文字后的 OCR 复检失败，不能确认画面文字已清除')
            elif overlay_verification.rectangles:
                review_reasons.append(f'去文字后仍检出 {len(overlay_verification.rectangles)} 处疑似文字或 Logo，必须审核画面')
        reference_lines, reference_name, reference_error, timed_reference_lines = [], '', '', []
        if options.asr_model == 'qwen':
            if progress_callback:
                progress_callback(0.48, "搜索参考歌词并使用原视频音频逐行对齐")
            reference_lines, reference_name, reference_error, timed_reference_lines = _find_reference_lines(
                title, artist, source_duration, artist_aliases=tuple(dict.fromkeys(artist_aliases)),
                cancel_event=cancel_event, progress_callback=progress_callback, return_timed=True)
        if reference_lines:
            if progress_callback:
                progress_callback(0.47, f"已取得 {reference_name} 歌词：{len(reference_lines)} 行，开始逐行对齐")
        elif options.asr_model == 'qwen':
            review_reasons.append("在线歌词参考获取失败，已回退 ASR；必须人工检查是否逐行显示")
            if reference_error and progress_callback:
                progress_callback(0.47, "歌词参考获取失败，回退 ASR：" + reference_error)
        lyric_options = LyricsOptions(
            engine=options.engine,
            asr_model=options.asr_model,
            # Keep the matched song metadata in the generated ASS.  The
            # automatic pipeline previously blanked these fields, which
            # silently removed the title/singer/producer header from output.
            title=title,
            artist=artist,
            producer="火山视觉",
            asr_language=options.asr_language,
            vocal_separation=options.vocal_separation,
        )
        project = service.recognize(source, lyric_options,
                                    reference_lines=reference_lines or None,
                                    reference_timed_lines=timed_reference_lines or None,
                                    reference_name=reference_name,
                                    cancel_event=cancel_event,
                                    progress_callback=(lambda fraction, message: progress_callback(0.48 + fraction * 0.30, message)) if progress_callback else None)
        long_lines = [cue.text for cue in project.cues if len(cue.text.replace(" ", "")) > lyric_options.max_line_chars]
        if long_lines:
            review_reasons.append(f"检测到 {len(long_lines)} 条超长歌词行，需人工确认分行")
        project_path = work / "lyrics.json"
        save_project(project, project_path)
        task_log.write('逐字识别数据', project_path.read_text(encoding='utf-8-sig'))
        ass_path = work / "lyrics.ass"
        template = app.find_resource("lyrics_template.ass")
        if not template:
            raise PipelineError("ASS 模板缺失：lyrics_template.ass")
        ass_path.write_text(build_ass(project, template, lyric_options), encoding="utf-8-sig", newline="")
        verification = verification_summary(project.lyric_verification)
        if project.lyric_verification.get("needs_review"):
            review_reasons.append("歌词识别报告标记为需要复核")

        mux_video = clean_video
        if options.burn_lyrics:
            if progress_callback:
                progress_callback(0.80, "烧录歌词（显式启用）并封装双音轨和 ASS")
            mux_video = work / "lyrics-burned.mp4"
            service.run([
                service.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
                "-i", str(clean_video), "-vf", _ass_filter(ass_path),
                "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-pix_fmt", "yuv420p", str(mux_video),
            ], work, cancel_event)
        elif progress_callback:
            progress_callback(0.80, "封装原双音轨和逐字 ASS，由播放器显示歌词")
        mux = work / "result.mkv"
        _mux_ass_tracks(service, mux_video, source, ass_path, mux, source_audio,
                        project.language, work, cancel_event, burned=options.burn_lyrics)
        result_meta = _probe(app, service.ffprobe, mux)
        videos = [stream for stream in result_meta.get("streams", []) if stream.get("codec_type") == "video"]
        audios = [stream for stream in result_meta.get("streams", []) if stream.get("codec_type") == "audio"]
        subtitles = [stream for stream in result_meta.get("streams", []) if stream.get("codec_type") == "subtitle"]
        result_duration = _duration(result_meta)
        if len(videos) != 1 or len(audios) != 2 or len(subtitles) != 1 or subtitles[0].get("codec_name") != "ass":
            raise PipelineError("输出校验失败：必须包含 1 个视频、2 个音轨和 1 个 ASS 字幕轨")
        if abs(result_duration - source_duration) > options.sync_tolerance:
            raise PipelineError("输出时长与原视频不一致，未发布结果")

        staged = [mux, ass_path]
        destinations = [output, output.with_suffix(".ass")]
        backups = []
        published = []
        try:
            for temp, destination in zip(staged, destinations):
                if destination.exists():
                    if not options.overwrite:
                        raise PipelineError(f"结果已存在：{destination}")
                    backup = work / (destination.name + ".backup")
                    destination.replace(backup)
                    backups.append((backup, destination))
                temp.replace(destination)
                published.append(destination)
        except Exception:
            for item in reversed(published):
                item.unlink(missing_ok=True)
            for backup, destination in reversed(backups):
                backup.replace(destination)
            raise
        manifest_payload = {
            "source": str(source), "mv_source": downloaded.source_url if downloaded else options.mv_source, "output": str(output),
            "song_no": song_no, "title": title, "artist": artist,
            "catalog_row": options.catalog_row,
            "artist_aliases": list(dict.fromkeys(artist_aliases)),
            "status": "review_required" if review_reasons else "ready_for_review",
            "review_reasons": review_reasons, "lyrics_verification": verification,
            "source_duration": source_duration, "downloaded_duration": downloaded_duration,
            "alignment": asdict(alignment),
            "watermark_rects": [list(rect) for rect in rects],
            "overlay_detection": detection.as_dict() if detection else {"method": "manual-or-fallback"},
            "overlay_verification": overlay_verification.as_dict() if overlay_verification else {"method": "not-run"},
            "lyrics_reference": reference_name or None,
            "lyrics_reference_lines": len(reference_lines),
            "subtitle_rendering": "burned-and-embedded" if options.burn_lyrics else "player-ass",
            "result_duration": result_duration, "streams": {"video": len(videos), "audio": len(audios), "subtitle": len(subtitles)},
            "download": asdict(downloaded) if downloaded else {"source": "local"},
            "mv_candidates": mv_attempts,
        }
        task_log.write('合成校验与审核信息', json.dumps(manifest_payload, ensure_ascii=False, indent=2))
        if progress_callback:
            progress_callback(1.0, "完成：待人工审核" if review_reasons else "完成：可进入人工审核")
        return PipelineResult(output, destinations[1], task_log.path,
                              "review_required" if review_reasons else "ready_for_review",
                              tuple(review_reasons), downloaded)

