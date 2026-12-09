"""Detect likely burned-in text/logo regions from sampled video frames.

FFmpeg supplies scaled frames; RapidOCR detects text and temporal/geometry
filters select conservative rectangles for the existing inpainting backends.
Diagnostics survive temporary-frame cleanup and distinguish failures from
successful detection with no retained regions.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime
import json
import math
import subprocess
import sys
import traceback
from difflib import SequenceMatcher
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class OverlayDetection:
    rectangles: tuple[tuple[int, int, int, int], ...]
    confidence: float
    samples: int
    method: str = "contrast-temporal"
    error: str = ""
    diagnostics: Optional[dict] = None

    def as_dict(self) -> dict:
        value = asdict(self)
        value["rectangles"] = [list(item) for item in self.rectangles]
        return value


def _sample_paths(ffmpeg: str, source: Path, work: Path, *, sample_fps: float, width: int,
                  hidden_options: Optional[dict] = None, max_samples: Optional[int] = None,
                  duration: Optional[float] = None) -> list[Path]:
    target = work / "overlay-samples"
    target.mkdir(parents=True, exist_ok=True)
    pattern = target / "frame-%04d.jpg"
    filters = [f"fps={sample_fps:g}", f"scale={width}:-2:flags=fast_bilinear"]
    if max_samples and duration and duration > 0:
        frame_stride = max(1, math.ceil(sample_fps * duration / max_samples))
        filters.append(f"select='not(mod(n\\,{frame_stride}))'")
    command = [
        ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
        "-vf", ",".join(filters),
        "-q:v", "3", str(pattern),
    ]
    result = subprocess.run(command, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=300,
                            **(hidden_options or {}))
    if result.returncode:
        raise RuntimeError(f"检测抽帧失败：{result.stderr[-800:]}")
    return sorted(target.glob("frame-*.jpg"))


def _merge(rectangles: list[tuple[int, int, int, int]], gap: int = 18) -> tuple[tuple[int, int, int, int], ...]:
    merged: list[list[int]] = []
    for rect in sorted(rectangles, key=lambda item: (item[1], item[0])):
        left, top, right, bottom = rect
        for current in merged:
            if (left <= current[2] + gap and right >= current[0] - gap and
                    top <= current[3] + gap and bottom >= current[1] - gap):
                current[0] = min(current[0], left)
                current[1] = min(current[1], top)
                current[2] = max(current[2], right)
                current[3] = max(current[3], bottom)
                break
        else:
            merged.append([left, top, right, bottom])
    return tuple(tuple(item) for item in merged)


def _stable_text_boxes(boxes: list[tuple[int, int, int, int]], sample_count: int,
                       *, decisions: Optional[list] = None, frame_ids: Optional[list] = None,
                       texts: Optional[list] = None) -> tuple[tuple[int, int, int, int], ...]:
    """Keep OCR boxes recurring at the same position across sampled frames."""
    minimum_hits = 3
    stable = []
    for index, candidate in enumerate(boxes):
        supporting = []
        for other_index, other in enumerate(boxes):
            intersection = max(0, min(candidate[2], other[2]) - max(candidate[0], other[0])) * max(
                0, min(candidate[3], other[3]) - max(candidate[1], other[1]))
            area = max((candidate[2] - candidate[0]) * (candidate[3] - candidate[1]),
                       (other[2] - other[0]) * (other[3] - other[1]), 1)
            if intersection / area < 0.55:
                continue
            if texts is not None and texts[index] and texts[other_index]:
                if SequenceMatcher(None, texts[index].casefold(), texts[other_index].casefold()).ratio() < 0.65:
                    continue
            supporting.append(frame_ids[other_index] if frame_ids is not None else other_index)
        hits = len(set(supporting))
        if hits >= minimum_hits:
            stable.append(candidate)
        if decisions is not None:
            decisions.append({"rectangle": list(candidate), "overlap_hits": hits,
                              "minimum_hits": minimum_hits, "accepted": hits >= minimum_hits})
    return _merge(stable, gap=10)


def _dynamic_subtitle_regions(boxes, frame_ids, texts, sample_width, sample_height):
    """Find a recurring bottom subtitle band when every frame has new text."""
    candidates = []
    for rect, frame_id, text in zip(boxes, frame_ids, texts):
        left, top, right, bottom = rect
        if not str(text or '').strip() or top < sample_height * 0.55 or bottom <= top:
            continue
        if bottom - top > sample_height * 0.15:
            continue
        candidates.append((rect, frame_id, text))
    groups = []
    y_tolerance = max(12, round(sample_height * 0.06))
    for rect, frame_id, text in candidates:
        center_y = (rect[1] + rect[3]) / 2
        for group in groups:
            horizontal_match = any(rect[0] <= other[2] and rect[2] >= other[0]
                                   for other, _, _ in group['items'])
            if abs(center_y - group['center_y']) <= y_tolerance and horizontal_match:
                group['items'].append((rect, frame_id, text))
                group['center_y'] = sum((item[0][1] + item[0][3]) / 2
                                        for item in group['items']) / len(group['items'])
                break
        else:
            groups.append({'center_y': center_y, 'items': [(rect, frame_id, text)]})
    regions = []
    for group in groups:
        items = group['items']
        if len({frame_id for _, frame_id, _ in items}) < 3:
            continue
        left = min(rect[0] for rect, _, _ in items)
        top = min(rect[1] for rect, _, _ in items)
        right = max(rect[2] for rect, _, _ in items)
        bottom = max(rect[3] for rect, _, _ in items)
        if right - left <= sample_width * 0.90:
            regions.append((left, top, right, bottom))
    return _merge(regions, gap=10)


def _corner_color_boxes(images: list[np.ndarray]) -> list[tuple[int, int, int, int]]:
    """Find recurring saturated corner marks that OCR cannot read (logos)."""
    boxes = []
    for rgb in images:
        height, width = rgb.shape[:2]
        top = rgb[:max(1, int(height * 0.28))]
        corner_width = max(1, int(width * 0.42))
        regions = ((top[:, :corner_width], 0),
                   (top[:, width - corner_width:], width - corner_width))
        for crop, x_offset in regions:
            red = ((crop[:, :, 0] > 95) & (crop[:, :, 0] > crop[:, :, 1] * 1.35) &
                   (crop[:, :, 0] > crop[:, :, 2] * 1.25))
            blue = ((crop[:, :, 2] > 95) & (crop[:, :, 2] > crop[:, :, 0] * 1.25) &
                    (crop[:, :, 2] > crop[:, :, 1] * 1.05))
            ys, xs = np.where(red | blue)
            if len(xs) < 24:
                continue
            rect = (int(xs.min()) + x_offset, int(ys.min()),
                    int(xs.max()) + x_offset + 1, int(ys.max()) + 1)
            if 20 <= rect[2] - rect[0] <= width * 0.35 and 10 <= rect[3] - rect[1] <= height * 0.12:
                boxes.append(rect)
    return boxes


def _stable_color_regions(images, boxes, frame_ids):
    """Require matching coloured pixels, not just similar scenery bounds."""
    patterns = []
    for rect, frame_id in zip(boxes, frame_ids):
        l, t, r, b = rect
        rgb = images[frame_id].astype(np.float32)
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        crop = rgb[t:b, l:r]
        mask[t:b, l:r] = (((crop[:, :, 0] > 95) & (crop[:, :, 0] > crop[:, :, 1] * 1.35) &
                          (crop[:, :, 0] > crop[:, :, 2] * 1.25)) |
                         ((crop[:, :, 2] > 95) & (crop[:, :, 2] > crop[:, :, 0] * 1.25) &
                          (crop[:, :, 2] > crop[:, :, 1] * 1.05)))
        patterns.append(mask)
    stable = []
    for i, mask in enumerate(patterns):
        frames = {frame_ids[j] for j, other in enumerate(patterns)
                  if np.count_nonzero(mask & other) / max(1, np.count_nonzero(mask | other)) >= .70}
        if len(frames) >= 3:
            stable.append(boxes[i])
    return _merge(stable, gap=10)


def _overlay_candidate(rect: tuple[int, int, int, int], width: int, height: int) -> bool:
    return not _overlay_rejection_reason(rect, width, height)


def _overlay_rejection_reason(rect: tuple[int, int, int, int], width: int, height: int) -> str:
    left, top, right, bottom = rect
    box_width = right - left
    box_height = bottom - top
    if box_width <= 0 or box_height <= 0:
        return "invalid-geometry"
    subtitle_geometry = top >= height * 0.55 and box_height <= height * 0.15
    if box_width > width * (0.90 if subtitle_geometry else 0.40):
        return "too-wide"
    # Scaling/cropping can leave large, clipped logos at the frame edge.
    # They still have to recur in distinct frames before becoming a mask.
    max_height = 0.25 if top <= height * 0.04 else 0.15
    if box_height > height * max_height:
        return "too-tall"
    near_top = top < height * 0.20
    near_bottom = bottom > height * 0.78
    near_side = left < width * 0.12 or right > width * 0.88
    return "" if subtitle_geometry or near_top or near_bottom or (near_side and top < height * 0.35) else "interior-position"


def _pad_overlay_region(rect, width, height):
    """Include text outlines and the clipped line above an edge-touching box."""
    left, top, right, bottom = rect
    box_height = bottom - top
    padding = max(4, round(box_height * 0.10))
    horizontal = padding
    if top <= height * 0.04:
        # OCR often reads the second line while the first line is clipped.
        # Derive the context margin from detected glyph size, never video-specific coordinates.
        horizontal = max(padding, round(box_height * 0.75))
        top = 0
    return (max(0, left - horizontal), max(0, top - padding),
            min(width, right + horizontal), min(height, bottom + padding))


def _build_overlay_masks(images, frames, rectangles, output_size, work):
    """Build masks for fixed logos and changing subtitle bands separately.

    A temporal glyph consensus is useful for a persistent logo, but it cannot
    cover a karaoke line whose characters change every sampled frame.  Bottom
    OCR regions with changing text therefore use the detected subtitle band as
    a full mask; the band is still derived from OCR geometry and is not a
    song-specific coordinate.
    """
    sample_height, sample_width = images[0].shape[:2]
    output_width, output_height = output_size
    masks = []
    for index, rect in enumerate(rectangles):
        left, top, right, bottom = scale_overlay_rectangles(
            (rect,), output_width, output_height, sample_width, sample_height)[0]
        supporting = []
        supporting_texts = []
        for frame_index, frame in enumerate(frames):
            for item in frame["detections"]:
                l, t, r, b = item["rectangle"]
                if (item["decision"] == "accepted" and
                        left <= (l + r) / 2 <= right and top <= (t + b) / 2 <= bottom):
                    supporting.append(frame_index)
                    text = str(item.get("text") or "").strip()
                    if text:
                        supporting_texts.append(text.casefold())
                    break
        candidate = np.zeros((sample_height, sample_width), dtype=np.uint8)
        mode = "rectangle"
        coverage = 1.0
        # Subtitle text changes from line to line.  Consensus would retain
        # only strokes shared by different characters, which is exactly the
        # residual seen in generated karaoke videos.
        dynamic_bottom = (top >= sample_height * 0.50 and
                          len(supporting) >= 3 and len(set(supporting_texts)) >= 3)
        if dynamic_bottom:
            candidate[top:bottom, left:right] = 255
            mode = "temporal-subtitle-band"
        elif len(supporting) >= 3:
            votes = []
            # Small local top-hat keeps bright strokes and rejects smooth background.
            for frame_index in supporting:
                gray = Image.fromarray(images[frame_index][top:bottom, left:right]).convert("L")
                opened = gray.filter(ImageFilter.MinFilter(13)).filter(ImageFilter.MaxFilter(13))
                votes.append(np.asarray(gray, dtype=np.int16) - np.asarray(opened, dtype=np.int16) > 35)
            glyphs = (np.mean(votes, axis=0) >= 0.60).astype(np.uint8) * 255
            glyphs = np.asarray(Image.fromarray(glyphs).filter(ImageFilter.MaxFilter(13)))
            coverage = float((glyphs > 0).mean())
            if 0.02 <= coverage <= 0.65:
                candidate[top:bottom, left:right] = glyphs
                mode = "temporal-glyphs"
        if mode == "rectangle":
            candidate[top:bottom, left:right] = 255
        path = work / f"overlay-mask-{index}.png"
        Image.fromarray(candidate).resize(output_size, Image.Resampling.NEAREST).save(path)
        masks.append({"path": str(path.resolve()), "mode": mode, "supporting_frames": supporting,
                      "supporting_texts": sorted(set(supporting_texts)),
                      "glyph_coverage": coverage, "rectangle": list(rect)})
    return masks


def scale_overlay_rectangles(
    rectangles: tuple[tuple[int, int, int, int], ...],
    sample_width: int,
    sample_height: int,
    output_width: int,
    output_height: int,
) -> tuple[tuple[int, int, int, int], ...]:
    """Scale OCR rectangles independently by the real sampled frame dimensions."""
    if min(sample_width, sample_height, output_width, output_height) <= 0:
        raise ValueError("视频尺寸必须是正数")
    scale_x = output_width / sample_width
    scale_y = output_height / sample_height
    scaled = []
    for left, top, right, bottom in rectangles:
        rect = (
            max(0, min(output_width, round(left * scale_x))),
            max(0, min(output_height, round(top * scale_y))),
            max(0, min(output_width, round(right * scale_x))),
            max(0, min(output_height, round(bottom * scale_y))),
        )
        if rect[0] < rect[2] and rect[1] < rect[3]:
            scaled.append(rect)
    return tuple(scaled)


def _timed_text_masks(frames, covered, sample_size, output_size, sample_fps, work, index_start=0):
    """Keep short-lived/full-frame OCR text, with explicit appearance windows.

    Persistent edge filtering is inappropriate for opening titles. These
    regions are restricted to their sampled time windows, not the whole MV.
    Single-sample candidates remain visible in the review diagnostics.
    """
    sw, sh = sample_size
    ow, oh = output_size
    groups = []
    for frame_index, frame in enumerate(frames):
        for item in frame['detections']:
            text = str(item.get('text') or '').strip()
            score = item.get('confidence')
            l, t, r, b = item['rectangle']
            if (score is None or not math.isfinite(score) or score < .80 or
                    len(''.join(text.split())) < 2 or not 2 < r-l <= sw*.95 or
                    not 4 < b-t <= sh*.30 or (r-l)*(b-t) > sw*sh*.25):
                continue
            scaled = scale_overlay_rectangles(((l,t,r,b),),sw,sh,ow,oh)[0]
            if any(x1 <= scaled[0] and y1 <= scaled[1] and x2 >= scaled[2] and y2 >= scaled[3]
                   for x1,y1,x2,y2 in covered):
                continue
            for group in groups:
                x1,y1,x2,y2 = group['rectangle']
                intersection = max(0,min(r,x2)-max(l,x1))*max(0,min(b,y2)-max(t,y1))
                area = max((r-l)*(b-t),(x2-x1)*(y2-y1),1)
                if intersection/area >= .55 and SequenceMatcher(None,text.casefold(),group['text'].casefold()).ratio() >= .65:
                    group['rectangle'] = (min(l,x1),min(t,y1),max(r,x2),max(b,y2))
                    group['frames'].add(frame_index)
                    break
            else:
                groups.append(dict(rectangle=(l,t,r,b),text=text,frames={frame_index}))
    joined = []
    for group in groups:
        l,t,r,b = group['rectangle']
        for previous in joined:
            x1,y1,x2,y2 = previous['rectangle']
            if (group['frames'] == previous['frames'] and
                    l <= x2 and r >= x1 and t <= y2 and b >= y1):
                previous['rectangle'] = (min(l,x1),min(t,y1),max(r,x2),max(b,y2))
                previous['text'] += ' / ' + group['text']
                break
        else:
            joined.append(group)
    masks = []
    for group in joined:
        rect = scale_overlay_rectangles((group['rectangle'],),sw,sh,ow,oh)[0]
        l,t,r,b = rect
        padding = max(4,round((b-t)*.12))
        # OCR commonly excludes a spaced ellipsis after an opening caption.
        # Extend long, single-line text by its own glyph height so punctuation
        # is not left behind; tall stacked titles keep the smaller margin.
        horizontal = max(padding,round((b-t)*1.25)) if r-l >= (b-t)*3 else padding
        rect = (max(0,l-horizontal),max(0,t-padding),min(ow,r+horizontal),min(oh,b+padding))
        intervals = []
        # fps sampling represents the centre of each time bin; include one
        # extra half-bin on either side to cover fades between sample frames.
        for frame_index in sorted(group['frames']):
            lo,hi = max(0,(frame_index-.5)/sample_fps),(frame_index+1.5)/sample_fps
            if intervals and lo <= intervals[-1][1]:
                intervals[-1][1] = max(intervals[-1][1],hi)
            else:
                intervals.append([lo,hi])
        candidate = Image.new('L',output_size,0)
        candidate.paste(255,rect)
        path = work/f'overlay-mask-{index_start+len(masks)}.png'
        candidate.save(path)
        masks.append(dict(path=str(path.resolve()),mode='timed-text',rectangle=list(rect),
                          supporting_frames=sorted(group['frames']),supporting_texts=[group['text']],
                          intervals_seconds=intervals,requires_review=True,glyph_coverage=1.0))
    return masks


def _rapidocr_model_root() -> Path:
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        bundled = Path(bundle_root) / "models" / "rapidocr"
        if bundled.is_dir():
            return bundled
    try:
        import rapidocr
        package_models = Path(rapidocr.__file__).resolve().parent / "models"
        if package_models.is_dir():
            return package_models
    except ImportError:
        pass
    return Path(r"D:\HVIDEO\KaraokeASSBatch\.venv-ocr\Lib\site-packages\rapidocr\models")


def detect_overlay_regions(ffmpeg: str, source: Path, work: Path, *, hidden_options: Optional[dict] = None,
                           output_width: Optional[int] = None, output_height: Optional[int] = None,
                           sample_fps: float = 0.5, sample_width: int = 960,
                           max_samples: Optional[int] = None, duration: Optional[float] = None,
                           progress_callback: Optional[Callable[[str], None]] = None,
                           diagnostics_path: Optional[Path] = None,
                           diagnostics_callback: Optional[Callable[[str, dict], None]] = None) -> OverlayDetection:
    """Detect overlays, persisting each completed stage outside temporary frames."""
    if sample_fps <= 0 or not math.isfinite(sample_fps):
        raise ValueError("sample_fps 必须是正数")
    diagnostics = {
        "schema_version": 1, "source": str(source), "status": "running",
        "python": sys.version, "executable": sys.executable,
        "frozen": bool(getattr(sys, "frozen", False)),
        "bundle_root": str(getattr(sys, "_MEIPASS", "")),
        "sample_fps": sample_fps, "sample_width": sample_width,
        "max_samples": max_samples, "duration": duration,
        "output_size": [output_width, output_height],
        "thresholds": {"score": 0.65, "max_width_ratio": 0.40, "max_height_ratio": 0.15,
                       "clipped_edge_max_height_ratio": 0.25, "minimum_distinct_frames": 3,
                       "subtitle_top_ratio": 0.55, "subtitle_max_width_ratio": 0.90,
                       "top_ratio": 0.20, "bottom_ratio": 0.78, "side_ratio": 0.12},
        "import_attempts": [], "frames": [], "aggregate": {},
    }
    paths = []

    def emit(stage, details):
        diagnostics["stage"] = stage
        diagnostics["updated_at"] = datetime.now().astimezone().isoformat()
        if diagnostics_path is not None:
            target = Path(diagnostics_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            pending = target.with_name(target.name + ".partial")
            pending.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
            pending.replace(target)
        if diagnostics_callback:
            diagnostics_callback(stage, details)

    def finish(method, rectangles=(), error=""):
        diagnostics["status"] = method
        diagnostics["error"] = error
        diagnostics["rectangles"] = [list(rect) for rect in rectangles]
        diagnostics["aggregate"]["final_region_count"] = len(rectangles)
        emit("result", {"status": method, "error": error, "aggregate": diagnostics["aggregate"],
                        "diagnostics_path": str(diagnostics_path or "")})
        if progress_callback:
            progress_callback(f"OCR 检测：{method}，保留 {len(rectangles)} 个区域")
        return OverlayDetection(rectangles, min(1.0, len(rectangles) / 2), len(paths),
                                method, error, diagnostics)

    def failure(stage):
        details = {"stage": stage, "traceback": traceback.format_exc()}
        diagnostics["failure"] = details
        emit(stage + "-failed", details)
        return finish(stage + "-error", error=details["traceback"])

    emit("sampling-start", {"source": str(source), "sample_fps": sample_fps, "sample_width": sample_width})
    try:
        paths = _sample_paths(ffmpeg, source, work, sample_fps=sample_fps, width=sample_width,
                              hidden_options=hidden_options, max_samples=max_samples, duration=duration)
    except Exception:
        return failure("frame-extraction")
    diagnostics["sample_count"] = len(paths)
    emit("sampling-complete", {"sample_count": len(paths)})
    if not paths:
        return finish("no-sample-frames")

    try:
        from rapidocr import RapidOCR
        diagnostics["import_attempts"].append({"source": "current-runtime", "success": True})
    except Exception:
        diagnostics["import_attempts"].append({"source": "current-runtime", "success": False,
                                               "traceback": traceback.format_exc()})
        emit("import-attempt", diagnostics["import_attempts"][-1])
        # The frozen release must use its own dependencies; the development
        # interpreter can use the existing dedicated OCR environment.
        if getattr(sys, "frozen", False):
            return failure("rapidocr-import")
        ocr_site = Path(r"D:\HVIDEO\KaraokeASSBatch\.venv-ocr\Lib\site-packages")
        if ocr_site.is_dir() and str(ocr_site) not in sys.path:
            sys.path.append(str(ocr_site))
        try:
            from rapidocr import RapidOCR
            diagnostics["import_attempts"].append({"source": str(ocr_site), "success": True})
        except Exception:
            diagnostics["import_attempts"].append({"source": str(ocr_site), "success": False,
                                                   "traceback": traceback.format_exc()})
            return failure("rapidocr-import")
    emit("import-complete", {"attempts": diagnostics["import_attempts"]})

    try:
        model_root = _rapidocr_model_root()
        import rapidocr
        diagnostics["engine"] = {"module_file": str(rapidocr.__file__), "model_root": str(model_root),
                                 "models": [{"name": p.name, "bytes": p.stat().st_size}
                                            for p in sorted(model_root.glob("*.onnx"))]}
        emit("initialization-start", diagnostics["engine"])
        engine = RapidOCR(params={"Global.model_root_dir": str(model_root)})
        diagnostics["engine"]["initialized"] = True
        emit("initialization-complete", diagnostics["engine"])
    except Exception:
        return failure("rapidocr-initialization")

    ocr_width = int(output_width or 1920)
    ocr_height = int(output_height or 1080)
    boxes = []
    box_frames = []
    box_texts = []
    images = []
    sample_size = None
    for frame_index, path in enumerate(paths):
        frame_info = {"frame": frame_index + 1, "sample": path.name, "status": "running", "detections": []}
        diagnostics["frames"].append(frame_info)
        emit("frame-start", {"frame": frame_index + 1, "sample": path.name})
        try:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            sample_height, actual_sample_width = rgb.shape[:2]
            sample_size = (actual_sample_width, sample_height)
            frame_info["shape"] = list(rgb.shape[:2])
            images.append(rgb)
            result = engine(rgb)
            raw_boxes = result.boxes if result.boxes is not None else ()
            scores = result.scores if result.scores is not None else ()
            texts = result.txts if result.txts is not None else ()
            for index, box in enumerate(raw_boxes):
                points = np.asarray(box).reshape(-1, 2)
                rectangle = (int(points[:, 0].min()), int(points[:, 1].min()),
                             int(points[:, 0].max()), int(points[:, 1].max()))
                confidence = float(scores[index]) if index < len(scores) else None
                reason = ("missing-score" if confidence is None else
                          "invalid-score" if not math.isfinite(confidence) else
                          "low-confidence" if confidence < 0.65 else
                          _overlay_rejection_reason(rectangle, actual_sample_width, sample_height) or "accepted")
                frame_info["detections"].append({
                    "text": str(texts[index]) if index < len(texts) else "",
                    "confidence": confidence if confidence is None or math.isfinite(confidence) else None,
                    "rectangle": list(rectangle), "decision": reason,
                })
                if reason == "accepted":
                    boxes.append(rectangle)
                    box_frames.append(frame_index)
                    box_texts.append(str(texts[index]) if index < len(texts) else "")
            frame_info["status"] = "complete"
        except Exception:
            frame_info["status"] = "failed"
            return failure("rapidocr-inference")
        emit("frame-complete", frame_info)

    try:
        detections = [item for frame in diagnostics["frames"] for item in frame["detections"]]
        decisions = {}
        for item in detections:
            decisions[item["decision"]] = decisions.get(item["decision"], 0) + 1
        color_boxes, color_frames = [], []
        for frame_index, rgb in enumerate(images):
            frame_colors = _corner_color_boxes([rgb])
            color_boxes.extend(frame_colors)
            color_frames.extend([frame_index] * len(frame_colors))
        diagnostics["aggregate"].update({"raw_detection_count": len(detections), "decisions": decisions,
                                         "color_candidate_count": len(color_boxes), "candidate_count": len(boxes)})
        diagnostics["color_candidates"] = [list(rect) for rect in color_boxes]
        color_stable = _stable_color_regions(images, color_boxes, color_frames)
        diagnostics['stable_color_regions'] = [list(rect) for rect in color_stable]
        diagnostics["temporal_decisions"] = []
        stable = _stable_text_boxes(boxes, len(paths), decisions=diagnostics["temporal_decisions"],
                                    frame_ids=box_frames, texts=box_texts)
        dynamic = _dynamic_subtitle_regions(boxes, box_frames, box_texts,
                                            actual_sample_width, sample_height)
        diagnostics["dynamic_subtitle_regions"] = [list(rect) for rect in dynamic]
        stable = _merge(list(stable) + list(dynamic) + list(color_stable), gap=10)
        diagnostics["aggregate"]["stable_region_count"] = len(stable)
        diagnostics["stable_regions"] = [list(rect) for rect in stable]
        emit("temporal-filter", {"decisions": diagnostics["temporal_decisions"], "regions": diagnostics["stable_regions"]})
        scaled = scale_overlay_rectangles(stable, *sample_size, ocr_width, ocr_height)
        diagnostics["final_filter"] = [{"rectangle": list(rect),
            "decision": _overlay_rejection_reason(rect, ocr_width, ocr_height) or "accepted"} for rect in scaled]
        filtered = tuple(_pad_overlay_region(rect, ocr_width, ocr_height)
                         for rect in scaled if _overlay_candidate(rect, ocr_width, ocr_height))
        diagnostics["padded_regions"] = [list(rect) for rect in filtered]
        diagnostics["masks"] = _build_overlay_masks(images, diagnostics["frames"], filtered,
                                                    (ocr_width, ocr_height), work)
        timed_masks = _timed_text_masks(diagnostics['frames'], filtered, sample_size,
                                      (ocr_width,ocr_height),sample_fps,work,len(filtered))
        diagnostics['masks'].extend(timed_masks)
        diagnostics['timed_text_regions'] = [m['rectangle'] for m in timed_masks]
        filtered = filtered + tuple(tuple(m['rectangle']) for m in timed_masks)
        diagnostics['padded_regions'] = [list(rect) for rect in filtered]
        emit("final-filter", {"decisions": diagnostics["final_filter"]})
    except Exception:
        return failure("rapidocr-filter")
    status = ("rapidocr-temporal" if filtered else
              "rapidocr-filtered-merged-regions" if stable else
              "rapidocr-no-stable-region" if boxes or color_stable else
              "rapidocr-filtered-regions" if detections else "rapidocr-no-text-detected")
    return finish(status, filtered)
