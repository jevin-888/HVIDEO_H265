"""Audio feature alignment for replacing a song-library video with an MV."""

from __future__ import annotations

from dataclasses import dataclass
import subprocess
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class TimelineAlignment:
    """Relationship between source time and candidate MV time."""

    offset: float
    trim_head: float
    trim_tail: float
    pad_tail: float
    confidence: float
    spread: float
    review_reasons: tuple[str, ...] = ()
    pad_head: float = 0.0


def _audio_features(ffmpeg: str, path, hidden_options, *, sample_rate: int = 8000) -> np.ndarray:
    command = [
        ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-err_detect", "ignore_err",
        "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-",
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180, **hidden_options)
    if result.returncode and not result.stdout:
        return np.empty(0, dtype=np.float32)
    raw = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32)
    if raw.size < sample_rate * 8:
        return np.empty(0, dtype=np.float32)
    raw -= raw.mean()
    peak = float(np.max(np.abs(raw))) or 1.0
    return raw / peak


def _features(audio: np.ndarray, *, sample_rate: int = 8000) -> np.ndarray:
    frame = int(sample_rate * 0.2)
    hop = int(sample_rate * 0.1)
    if audio.size < frame:
        return np.empty((0, 48), dtype=np.float32)
    window = np.hanning(frame).astype(np.float32)
    rows = []
    for start in range(0, audio.size - frame, hop):
        spectrum = np.abs(np.fft.rfft(audio[start:start + frame] * window))[1:481]
        bands = np.array_split(spectrum, 48)
        vector = np.log1p(np.asarray([np.mean(band) for band in bands], dtype=np.float32))
        vector -= vector.mean()
        vector /= vector.std() + 1e-6
        rows.append(vector)
    return np.asarray(rows, dtype=np.float32)


def estimate_alignment(
    ffmpeg: str,
    source,
    candidate,
    source_duration: float,
    candidate_duration: float,
    hidden_options: Optional[dict] = None,
    *,
    max_offset: float = 8.0,
) -> Optional[TimelineAlignment]:
    """Estimate candidate timestamp relative to source using audio spectra.

    A positive offset means ``candidate[t + offset]`` matches ``source[t]``;
    the candidate therefore needs its head trimmed by that amount.
    """
    options = hidden_options or {}
    try:
        source_audio = _audio_features(ffmpeg, source, options)
        candidate_audio = _audio_features(ffmpeg, candidate, options)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    source_features = _features(source_audio)
    candidate_features = _features(candidate_audio)
    if len(source_features) < 80 or len(candidate_features) < 80:
        return None

    # Use several well-spaced 12-second windows. This avoids a single quiet
    # intro or outro deciding the complete alignment.
    anchors = [max(8.0, min(source_duration - 14.0, source_duration * ratio)) for ratio in (0.15, 0.35, 0.55, 0.75, 0.90)]
    offsets = np.arange(-max_offset, max_offset + 0.001, 0.1)
    estimates = []
    scores = []
    window = 120  # 12 seconds at 100 ms feature hop
    for anchor in anchors:
        source_index = round(anchor * 10)
        if source_index + window >= len(source_features):
            continue
        source_window = source_features[source_index:source_index + window]
        candidates = []
        for offset in offsets:
            candidate_index = source_index + round(float(offset) * 10)
            if candidate_index < 0 or candidate_index + window >= len(candidate_features):
                continue
            candidate_window = candidate_features[candidate_index:candidate_index + window]
            numer = np.sum(source_window * candidate_window, axis=1)
            denom = np.linalg.norm(source_window, axis=1) * np.linalg.norm(candidate_window, axis=1) + 1e-6
            candidates.append((float(np.mean(numer / denom)), float(offset)))
        if candidates:
            score, offset = max(candidates)
            estimates.append(offset)
            scores.append(score)
    if len(estimates) < 3:
        return None
    offset = float(np.median(estimates))
    spread = float(max(estimates) - min(estimates))
    confidence = float(np.median(scores))
    trim_head = max(0.0, offset)
    pad_head = max(0.0, -offset)
    available = max(0.0, candidate_duration - trim_head) + pad_head
    trim_tail = max(0.0, available - source_duration)
    pad_tail = max(0.0, source_duration - available)
    reasons = []
    if confidence < 0.55:
        reasons.append(f"音频对齐置信度偏低：{confidence:.3f}")
    if spread > 0.35:
        reasons.append(f"音频对齐偏移不稳定：跨度 {spread:.3f} 秒")
    return TimelineAlignment(offset, trim_head, trim_tail, pad_tail, confidence, spread, tuple(reasons), pad_head)
