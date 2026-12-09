#!/usr/bin/env python3
"""Transcode videos to a conservative RK3566-compatible HEVC profile.

The source version can use FFmpeg from ``tools`` or ``PATH``. The Windows
release bundles FFmpeg, the probe utility, and the optional local AI model in
one GUI executable.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from collections import deque
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageTk, ImageOps
except ImportError:  # Optional until the watermark tool is opened.
    np = None  # type: ignore[assignment]
    Image = ImageDraw = ImageFilter = ImageTk = ImageOps = None  # type: ignore[assignment]

try:
    import onnxruntime as ort
except ImportError:  # Optional: the blur fallback remains available without a model.
    ort = None  # type: ignore[assignment]


APP_VERSION = "1.7.1"

from inference_engine import ENGINE_CHOICES, create_session

from software_registration import Registration, add_registration_controls
_registration = None
_registration_lock = threading.Lock()

def registration():
    global _registration
    with _registration_lock:
        if _registration is None:
            _registration = Registration(APP_VERSION)
    return _registration

def require_registration():
    try:
        registration().require()
    except Exception as exc:
        raise TranscodeError(str(exc)) from exc


VIDEO_EXTENSIONS = {
    ".avi",
    ".flv",
    ".m2ts",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".ts",
    ".webm",
    ".wmv",
}

HARDWARE_ENCODERS = {
    "nvenc": "hevc_nvenc",
    "qsv": "hevc_qsv",
    "amf": "hevc_amf",
}
COPYABLE_MP4_AUDIO = {"aac", "alac", "mp3", "ac3", "eac3"}
MOV_CONTAINER_EXTENSIONS = {".mp4", ".mov", ".m4v"}
HEVC_OUTPUT_MUXERS = {
    ".mp4": "mp4",
    ".mov": "mov",
    ".m4v": "mp4",
    ".mkv": "matroska",
    ".ts": "mpegts",
    ".m2ts": "mpegts",
    ".avi": "avi",
    ".flv": "flv",
}
INPAINT_MODEL_STTN = "sttn"
INPAINT_MODEL_LAMA = "lama"
STTN_MODEL_SIZE = (432, 240)
STTN_TARGET_BATCH = 5
DEFAULT_CLEAN_PREFIX_SECONDS = 0.0


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    fps_text: str
    frame_count: Optional[int]
    duration: Optional[float]
    pixel_format: str
    audio_streams: Tuple["AudioStream", ...]


FrameInterval = Tuple[int, int]
Rectangle = Tuple[int, int, int, int]
# A region is (rectangle, start_seconds, end_seconds). Times use [start, end);
# ``None`` at the end means the end of the video.
WatermarkRegion = Tuple[Rectangle, Optional[float], Optional[float]]


class LocalInpaintModel:
    """Run a local two-input ONNX inpainter on a square crop.

    MI-GAN exports commonly use uint8 RGB plus an inverted uint8 mask, while
    LaMa exports use float32 RGB/mask tensors.  The adapter detects the tensor
    types and keeps the model-specific wire format out of the UI and worker.
    """

    def __init__(self, model_path: Path, compute_engine: str = "auto") -> None:
        if ort is None or np is None:
            raise TranscodeError("本地模型需要 onnxruntime 和 numpy。")
        if not model_path.is_file():
            raise TranscodeError(f"找不到本地模型：{model_path}")
        # The bundled LaMa Fourier graph is not compatible with DirectML's
        # MatMul implementation. STTN supplies the GPU path for both media.
        if compute_engine == "gpu":
            raise TranscodeError("LaMa 仅支持 CPU；使用 GPU 请选择 STTN 模型。")
        compute_engine = "cpu"
        self.session, self.engine_label = create_session(model_path, compute_engine)
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) < 2 or not outputs:
            raise TranscodeError("模型接口不兼容：需要 image、mask 两个输入和一个输出。")
        lower_names = [item.name.lower() for item in inputs]
        image_index = next((index for index, name in enumerate(lower_names) if "image" in name or "img" in name), 0)
        mask_index = next((index for index, name in enumerate(lower_names) if "mask" in name), -1)
        if mask_index < 0 or mask_index == image_index:
            mask_index = next((index for index in range(len(inputs)) if index != image_index), -1)
        if mask_index < 0:
            raise TranscodeError("模型接口不兼容：找不到 mask 输入。")
        self.image_input = inputs[image_index]
        self.mask_input = inputs[mask_index]
        self.image_name = self.image_input.name
        self.mask_name = self.mask_input.name
        self.output_name = outputs[0].name
        self.image_type = str(getattr(self.image_input, "type", "tensor(float)")).lower()
        self.mask_type = str(getattr(self.mask_input, "type", "tensor(float)")).lower()
        self.output_type = str(getattr(outputs[0], "type", "tensor(float)")).lower()
        shape = self.image_input.shape
        if (
            len(shape) != 4
            or shape[1] not in (3, "3")
        ):
            raise TranscodeError("当前模型接口必须是 NCHW、3 通道图像输入。")
        self.input_size = 512
        if isinstance(shape[2], int) and isinstance(shape[3], int) and shape[2] == shape[3] and shape[2] > 0:
            self.input_size = int(shape[2])
        self.invert_mask = "migan" in model_path.stem.lower() or "uint8" in self.mask_type

    @staticmethod
    def _as_input(data: "np.ndarray", tensor_type: str) -> "np.ndarray":
        if "uint8" in tensor_type:
            return np.asarray(data, dtype=np.uint8)
        if "float16" in tensor_type:
            return np.asarray(data, dtype=np.float16)
        return np.asarray(data, dtype=np.float32)

    def _infer_region(self, frame: "Image.Image", mask: "Image.Image", bounds: Tuple[int, int, int, int]) -> "Image.Image":
        """Run the fixed 512 model on one local region without stretching a full video frame."""
        left, top, right, bottom = bounds
        region_mask = mask.crop(bounds)
        mask_array = np.asarray(region_mask, dtype=np.uint8)
        ys, xs = np.where(mask_array >= 16)
        if len(xs) == 0 or len(ys) == 0:
            return frame.copy()

        # MI-GAN is trained for a tight local context.  A very large square
        # makes a thin watermark occupy too few model pixels and causes broad
        # colour bands. LaMa benefits from a little more context, but still
        # stays bounded so the source texture is not over-smoothed.
        box_width = int(xs.max() - xs.min() + 1)
        box_height = int(ys.max() - ys.min() + 1)
        margin = 64 if self.invert_mask else max(96, int(max(box_width, box_height) * 0.75))
        margin = min(margin, 256)
        crop_left = max(0, left + int(xs.min()) - margin)
        crop_top = max(0, top + int(ys.min()) - margin)
        crop_right = min(frame.width, left + int(xs.max()) + 1 + margin)
        crop_bottom = min(frame.height, top + int(ys.max()) + 1 + margin)
        crop = frame.crop((crop_left, crop_top, crop_right, crop_bottom))
        crop_mask = mask.crop((crop_left, crop_top, crop_right, crop_bottom))
        crop_array = np.asarray(crop, dtype=np.uint8)
        crop_mask_array = np.asarray(crop_mask, dtype=np.uint8)
        crop_height, crop_width = crop_array.shape[:2]
        side = max(crop_width, crop_height)
        pad_left = (side - crop_width) // 2
        pad_top = (side - crop_height) // 2
        pad_right = side - crop_width - pad_left
        pad_bottom = side - crop_height - pad_top
        padded_array = np.pad(crop_array, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="reflect")
        padded_mask_array = np.pad(crop_mask_array, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant")
        input_size = self.input_size
        image = Image.fromarray(padded_array, "RGB").resize((input_size, input_size), Image.Resampling.BILINEAR)
        mask_image = Image.fromarray(padded_mask_array, "L").resize((input_size, input_size), Image.Resampling.NEAREST)
        image_array = np.asarray(image, dtype=np.uint8).transpose(2, 0, 1)[None, ...]
        if "uint8" not in self.image_type:
            image_array = image_array.astype(np.float32) / 255.0
        mask_binary = (np.asarray(mask_image, dtype=np.uint8) >= 127).astype(np.uint8)
        if self.invert_mask:
            mask_array = (1 - mask_binary) * 255
        else:
            mask_array = mask_binary
        if "uint8" not in self.mask_type:
            mask_array = mask_binary.astype(np.float32)
        model_mask = mask_array[None, None, ...]
        feeds = {
            self.image_name: self._as_input(image_array, self.image_type),
            self.mask_name: self._as_input(model_mask, self.mask_type),
        }
        output = self.session.run([self.output_name], feeds)[0]
        output_array = np.asarray(output)
        if output_array.ndim != 4 or output_array.shape[1] < 3:
            raise TranscodeError("模型输出不兼容：需要 NCHW、3 通道图像。")
        output_array = output_array[0, :3].transpose(1, 2, 0)
        if "uint8" in self.output_type or output_array.dtype.kind in "ui":
            output_array = np.clip(output_array, 0.0, 255.0)
        else:
            output_array = output_array.astype(np.float32)
            if float(output_array.min()) < -0.01:
                output_array = output_array * 127.5 + 127.5
            elif float(output_array.max()) <= 1.5:
                output_array = output_array * 255.0
            output_array = np.clip(output_array, 0.0, 255.0)
        repaired_square = Image.fromarray(output_array.astype(np.uint8), "RGB").resize((side, side), Image.Resampling.BICUBIC)
        repaired_crop = repaired_square.crop((pad_left, pad_top, pad_left + crop_width, pad_top + crop_height))
        repaired_crop = Image.composite(repaired_crop, crop, crop_mask)
        result = frame.copy()
        result.paste(repaired_crop, (crop_left, crop_top))
        return result

    def __call__(self, frame: "Image.Image", mask: "Image.Image") -> "Image.Image":
        _require_watermark_dependencies()
        mask_array = np.asarray(mask, dtype=np.uint8)
        ys, xs = np.where(mask_array >= 16)
        if len(xs) == 0 or len(ys) == 0:
            return frame.copy()

        # A long watermark line should not force the entire 16:9 image into a
        # single square. Split only the long axis into overlapping regions;
        # each model call receives local background and only its own mask.
        left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        width, height = right - left, bottom - top
        tile_core, overlap = (576, 96) if self.invert_mask else (640, 128)
        regions: List[Tuple[int, int, int, int]] = []
        if width > 900:
            start = left
            while start < right:
                end = min(right, start + tile_core)
                regions.append((start, top, end, bottom))
                if end >= right:
                    break
                start = end - overlap
        elif height > 900:
            start = top
            while start < bottom:
                end = min(bottom, start + tile_core)
                regions.append((left, start, right, end))
                if end >= bottom:
                    break
                start = end - overlap
        else:
            regions.append((left, top, right, bottom))

        # Blend overlapping tiles instead of overwriting them. Independent
        # 512px inferences can have slightly different tone/texture; a ramp
        # through the overlap removes the visible vertical seams.
        frame_array = np.asarray(frame, dtype=np.float32)
        mask_binary = (mask_array >= 16).astype(np.float32)
        accumulated = np.zeros_like(frame_array, dtype=np.float32)
        weights = np.zeros(mask_binary.shape, dtype=np.float32)
        split_axis = "x" if width > 900 else "y" if height > 900 else ""
        for index, region in enumerate(regions):
            candidate = np.asarray(self._infer_region(frame, mask, region), dtype=np.float32)
            region_left, region_top, region_right, region_bottom = region
            coverage = np.zeros_like(mask_binary, dtype=np.float32)
            coverage[region_top:region_bottom, region_left:region_right] = 1.0
            alpha = mask_binary * coverage
            if split_axis == "x":
                start, _, end, _ = region
                if index > 0:
                    ramp_end = min(end, start + overlap)
                    if ramp_end > start:
                        alpha[:, start:ramp_end] *= np.linspace(0.0, 1.0, ramp_end - start, endpoint=False, dtype=np.float32)[None, :]
                if index < len(regions) - 1:
                    ramp_start = max(start, end - overlap)
                    if end > ramp_start:
                        alpha[:, ramp_start:end] *= np.linspace(1.0, 0.0, end - ramp_start, endpoint=False, dtype=np.float32)[None, :]
            elif split_axis == "y":
                _, start, _, end = region
                if index > 0:
                    ramp_end = min(end, start + overlap)
                    if ramp_end > start:
                        alpha[start:ramp_end, :] *= np.linspace(0.0, 1.0, ramp_end - start, endpoint=False, dtype=np.float32)[:, None]
                if index < len(regions) - 1:
                    ramp_start = max(start, end - overlap)
                    if end > ramp_start:
                        alpha[ramp_start:end, :] *= np.linspace(1.0, 0.0, end - ramp_start, endpoint=False, dtype=np.float32)[:, None]
            accumulated += candidate * alpha[..., None]
            weights += alpha
        result_array = frame_array.copy()
        valid = weights > 1e-6
        result_array[valid] = accumulated[valid] / weights[valid, None]
        return Image.fromarray(np.clip(result_array, 0.0, 255.0).astype(np.uint8), "RGB")


class SttnVideoModel:
    """Run mask-driven STTN over a short, scene-consistent frame sequence."""

    def __init__(self, model_path: Path, cpu_threads: Optional[int] = None, compute_engine: str = "auto",
                 fixed_time: Optional[int] = None, prefer_cuda: bool = True) -> None:
        if ort is None or np is None:
            raise TranscodeError("STTN 模型需要 onnxruntime 和 numpy。")
        if not model_path.is_file():
            raise TranscodeError(f"找不到 STTN 模型：{model_path}")
        threads = max(1, int(cpu_threads)) if cpu_threads is not None else 0
        # Fix the usual temporal length before graph optimisation. DirectML
        # can then fold the CPU shape operations and compile one GPU graph.
        self.session = None
        self.cuda_error = None
        if compute_engine != "cpu" and prefer_cuda:
            try:
                import hashlib
                if hashlib.sha256(model_path.read_bytes()).hexdigest() != "90a3e8d7858e62f4db7228cecfba7446ebce1fa74a516de2fe40a8d8b1ba2166":
                    raise RuntimeError("自定义 STTN 模型使用 ONNX 引擎")
                from sttn_cuda import CudaSttnSession
                self.session = CudaSttnSession(sys.modules[__name__])
                self.engine_label = "GPU · CUDA"
                fixed_time = None
            except Exception as exc:
                self.cuda_error = str(exc)
        if self.session is None:
            self.session, self.engine_label = create_session(
                model_path, compute_engine, threads, free_dimensions={"time": fixed_time} if fixed_time else None,
            )
        self.model_path = model_path
        self.fixed_time = fixed_time
        self.dynamic_session = None
        self.timings = {"preprocess": 0.0, "inference": 0.0, "inference_wait": 0.0, "compose": 0.0, "frame_conversion": 0.0, "batches": 0}
        self.timings_lock = threading.Lock()
        inputs = {item.name: item for item in self.session.get_inputs()}
        outputs = self.session.get_outputs()
        if set(inputs) != {"frames", "masks"} or len(outputs) != 1:
            raise TranscodeError("STTN 模型接口不兼容：必须是一一对应的 frames、masks 输入和单一输出。")
        frame_shape = inputs["frames"].shape
        mask_shape = inputs["masks"].shape
        if (
            len(frame_shape) != 5
            or len(mask_shape) != 5
            or frame_shape[2] not in (3, "3")
            or mask_shape[2] not in (1, "1")
            or tuple(frame_shape[-2:]) != (STTN_MODEL_SIZE[1], STTN_MODEL_SIZE[0])
            or tuple(mask_shape[-2:]) != (STTN_MODEL_SIZE[1], STTN_MODEL_SIZE[0])
        ):
            raise TranscodeError("STTN 模型接口不兼容：需要 N,T,C,240,432 动态时序输入。")
        self.frame_name = "frames"
        self.mask_name = "masks"
        self.output_name = outputs[0].name
        self.cpu_threads = threads

    def close(self):
        if hasattr(self.session, "close"):
            self.session.close()

    def add_timing(self, name, value):
        with self.timings_lock:
            self.timings[name] += value

    @staticmethod
    def _crop_bounds(mask: "Image.Image") -> Tuple[int, int, int, int]:
        mask_array = np.asarray(mask.convert("L"), dtype=np.uint8)
        ys, xs = np.where(mask_array >= 16)
        if len(xs) == 0 or len(ys) == 0:
            raise TranscodeError("STTN 蒙版为空。")
        box_left, box_top = int(xs.min()), int(ys.min())
        box_right, box_bottom = int(xs.max()) + 1, int(ys.max()) + 1
        box_width, box_height = box_right - box_left, box_bottom - box_top
        aspect = STTN_MODEL_SIZE[0] / STTN_MODEL_SIZE[1]
        desired_width = max(box_width + max(96, box_width // 2), int((box_height + max(96, box_height * 2)) * aspect))
        desired_height = int(math.ceil(desired_width / aspect))
        if desired_height > mask.height:
            desired_height = mask.height
            desired_width = min(mask.width, int(desired_height * aspect))
        if desired_width > mask.width:
            desired_width = mask.width
            desired_height = min(mask.height, int(math.ceil(desired_width / aspect)))
        desired_width = max(box_width, desired_width)
        desired_height = max(box_height, desired_height)
        center_x = (box_left + box_right) // 2
        center_y = (box_top + box_bottom) // 2
        left = min(max(0, center_x - desired_width // 2), mask.width - desired_width)
        top = min(max(0, center_y - desired_height // 2), mask.height - desired_height)
        return left, top, left + desired_width, top + desired_height

    @staticmethod
    def _scene_metrics(
        left: "Image.Image",
        right: "Image.Image",
        mask: "Image.Image",
        bounds: Tuple[int, int, int, int],
    ) -> Tuple[float, float, float]:
        sample_size = (96, 54)
        left_values = np.asarray(left.crop(bounds).resize(sample_size, Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
        right_values = np.asarray(right.crop(bounds).resize(sample_size, Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
        sample_mask = np.asarray(mask.crop(bounds).resize(sample_size, Image.Resampling.NEAREST), dtype=np.uint8) < 16
        if int(sample_mask.sum()) < 128:
            sample_mask = np.ones(sample_size[::-1], dtype=bool)
        left_clean = left_values[sample_mask]
        right_clean = right_values[sample_mask]
        left_hist = np.histogram(left_clean, bins=32, range=(0, 256))[0].astype(np.float32)
        right_hist = np.histogram(right_clean, bins=32, range=(0, 256))[0].astype(np.float32)
        left_hist /= max(float(left_hist.sum()), 1.0)
        right_hist /= max(float(right_hist.sum()), 1.0)
        histogram_distance = float(np.abs(left_hist - right_hist).sum() * 0.5)
        pixel_distance = float(np.abs(left_clean - right_clean).mean() / 255.0)
        brightness_distance = float(abs(left_clean.mean() - right_clean.mean()))
        return histogram_distance, pixel_distance, brightness_distance

    @classmethod
    def _same_scene(
        cls,
        left: "Image.Image",
        right: "Image.Image",
        mask: "Image.Image",
        bounds: Tuple[int, int, int, int],
    ) -> bool:
        histogram, pixels, brightness = cls._scene_metrics(left, right, mask, bounds)
        return histogram < 0.42 and brightness < 48.0 and not (histogram > 0.28 and pixels > 0.24)

    @classmethod
    def _scene_ranges(
        cls,
        frames: Sequence["Image.Image"],
        mask: "Image.Image",
        bounds: Tuple[int, int, int, int],
    ) -> List[Tuple[int, int]]:
        starts = [0]
        for index in range(1, len(frames)):
            histogram, pixels, _ = cls._scene_metrics(frames[index - 1], frames[index], mask, bounds)
            if histogram > 0.48 or (histogram > 0.34 and pixels > 0.25):
                starts.append(index)
        starts.append(len(frames))
        return [(starts[index], starts[index + 1]) for index in range(len(starts) - 1)]

    @staticmethod
    def _model_mask(mask: "Image.Image", bounds: Tuple[int, int, int, int]) -> "np.ndarray":
        resized = mask.crop(bounds).resize(STTN_MODEL_SIZE, Image.Resampling.NEAREST)
        binary = resized.point(lambda value: 255 if value >= 16 else 0)
        binary = binary.filter(ImageFilter.MaxFilter(7))
        return (np.asarray(binary, dtype=np.uint8) >= 127).astype(np.float32)

    def _repair_scene(
        self,
        frames: Sequence["Image.Image"],
        masks: Sequence["Image.Image"],
        base_mask: "Image.Image",
        bounds: Tuple[int, int, int, int],
        before_reference: Optional["Image.Image"],
        after_reference: Optional["Image.Image"],
    ) -> List["Image.Image"]:
        stage_start = time.perf_counter()
        sequence_frames: List["Image.Image"] = []
        sequence_masks: List["Image.Image"] = []
        if before_reference is not None and self._same_scene(before_reference, frames[0], base_mask, bounds):
            sequence_frames.append(before_reference)
            # A processing interval does not prove adjacent frames are clean.
            # Mask the same region so attention cannot copy its watermark back.
            sequence_masks.append(base_mask)
        target_offset = len(sequence_frames)
        sequence_frames.extend(frames)
        sequence_masks.extend(masks)
        if after_reference is not None and self._same_scene(frames[-1], after_reference, base_mask, bounds):
            sequence_frames.append(after_reference)
            sequence_masks.append(base_mask)
        while len(sequence_frames) < 3:
            sequence_frames.append(frames[-1])
            sequence_masks.append(masks[-1])

        frame_arrays = []
        mask_arrays = []
        prepared_masks = {}
        for frame, frame_mask in zip(sequence_frames, sequence_masks, strict=True):
            crop = frame.crop(bounds).resize(STTN_MODEL_SIZE, Image.Resampling.BILINEAR)
            array = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0
            frame_arrays.append(array)
            if id(frame_mask) not in prepared_masks:
                prepared_masks[id(frame_mask)] = self._model_mask(frame_mask, bounds)[None, ...]
            mask_arrays.append(prepared_masks[id(frame_mask)])
        feeds = {
            self.frame_name: np.stack(frame_arrays, axis=0)[None, ...].astype(np.float32, copy=False),
            self.mask_name: np.stack(mask_arrays, axis=0)[None, ...].astype(np.float32, copy=False),
        }
        session = self.session
        if self.fixed_time is not None and len(sequence_frames) != self.fixed_time:
            # Keep the exact original sequence at cuts, references and EOF;
            # padding it to five would change the attention and repair result.
            if self.dynamic_session is None:
                actual_engine = "cpu" if self.engine_label == "CPU" else "gpu"
                self.dynamic_session, _ = create_session(self.model_path, actual_engine, self.cpu_threads)
            session = self.dynamic_session
        self.add_timing("preprocess", time.perf_counter() - stage_start)
        inference_start = time.perf_counter()
        prediction = np.asarray(session.run([self.output_name], feeds)[0])
        waited = getattr(getattr(session, "run_timing", None), "wait_seconds", 0.0)
        self.add_timing("inference", max(0.0, time.perf_counter() - inference_start - waited))
        self.add_timing("inference_wait", waited)
        self.add_timing("batches", 1)
        compose_start = time.perf_counter()
        if prediction.shape[:3] != (1, len(sequence_frames), 3):
            raise TranscodeError(f"STTN 输出接口不兼容：{prediction.shape}")

        left, top, right, bottom = bounds
        repaired_frames: List["Image.Image"] = []
        for index, (frame, frame_mask) in enumerate(zip(frames, masks, strict=True)):
            predicted = prediction[0, target_offset + index].transpose(1, 2, 0)
            predicted = np.clip((predicted + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
            repaired_crop = Image.fromarray(predicted, "RGB").resize((right - left, bottom - top), Image.Resampling.LANCZOS)
            original_crop = frame.crop(bounds)
            blend_mask = frame_mask.crop(bounds).convert("L")
            result = frame.copy()
            result.paste(Image.composite(repaired_crop, original_crop, blend_mask), (left, top))
            repaired_frames.append(result)
        self.add_timing("compose", time.perf_counter() - compose_start)
        return repaired_frames

    def repair_frames(
        self,
        frames: Sequence["Image.Image"],
        mask: "Image.Image",
        *,
        frame_masks: Optional[Sequence["Image.Image"]] = None,
        reference_frames: Tuple[Optional["Image.Image"], Optional["Image.Image"]] = (None, None),
    ) -> List["Image.Image"]:
        _require_watermark_dependencies()
        if not frames or len(frames) > STTN_TARGET_BATCH:
            raise TranscodeError(f"STTN 每批必须包含 1-{STTN_TARGET_BATCH} 帧。")
        if any(frame.size != frames[0].size for frame in frames) or mask.size != frames[0].size:
            raise TranscodeError("STTN 帧与蒙版尺寸不一致。")
        masks = list(frame_masks) if frame_masks is not None else [mask] * len(frames)
        if len(masks) != len(frames) or any(item.size != frames[0].size for item in masks):
            raise TranscodeError("STTN 每帧必须一一对应一个同尺寸蒙版。")
        bounds = self._crop_bounds(mask)
        return self._repair_frames_at_bounds(frames, masks, mask, bounds, reference_frames)

    def _repair_frames_at_bounds(self, frames, masks, mask, bounds, reference_frames):
        before_reference, after_reference = reference_frames
        results: List[Optional["Image.Image"]] = [None] * len(frames)
        for start, end in self._scene_ranges(frames, mask, bounds):
            repaired = self._repair_scene(
                frames[start:end],
                masks[start:end],
                mask,
                bounds,
                before_reference if start == 0 else None,
                after_reference if end == len(frames) else None,
            )
            results[start:end] = repaired
        if any(item is None for item in results):
            raise TranscodeError("STTN 未返回完整的逐帧结果。")
        return [item for item in results if item is not None]

    def repair_rgb_frames(self, frames, size, mask, *, reference_frames=(None, None)):
        """Repair the identical context crop without converting full RGB frames."""
        _require_watermark_dependencies()
        width, height = size
        if not frames or len(frames) > STTN_TARGET_BATCH or mask.size != size:
            raise TranscodeError("STTN RGB帧与蒙版接口不兼容。")
        if any(len(frame) != width * height * 3 for frame in frames):
            raise TranscodeError("STTN RGB帧数据不完整。")
        started = time.perf_counter()
        bounds = self._crop_bounds(mask)
        left, top, right, bottom = bounds
        cropped_mask = mask.crop(bounds)
        cropped_frames = [Image.fromarray(np.frombuffer(frame, np.uint8).reshape(height, width, 3)[top:bottom, left:right])
                          for frame in frames]
        cropped_references = tuple(frame.crop(bounds) if frame is not None else None for frame in reference_frames)
        self.add_timing("frame_conversion", time.perf_counter() - started)
        # Reuse the original bounds exactly: recomputing context on the cropped
        # mask could change the model input near image edges.
        repaired = self._repair_frames_at_bounds(cropped_frames, [cropped_mask] * len(frames), cropped_mask,
                                                 (0, 0, right-left, bottom-top), cropped_references)
        started = time.perf_counter()
        results = []
        for original, crop in zip(frames, repaired, strict=True):
            result = bytearray(original)
            np.frombuffer(result, np.uint8).reshape(height, width, 3)[top:bottom, left:right] = np.asarray(crop)
            results.append(result)
        self.add_timing("frame_conversion", time.perf_counter() - started)
        return results


class TranscodeError(RuntimeError):
    """A user-actionable probing or transcoding error."""


def _hidden_process_options() -> dict[str, int]:
    """Prevent bundled FFmpeg from opening a second console on Windows."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def _safe_print(*values: object, file: object = None) -> None:
    """Print only when a console stream exists (PyInstaller --windowed has none)."""
    stream = file if file is not None else getattr(sys, "stdout", None)
    if stream is not None and hasattr(stream, "write"):
        print(*values, file=stream)


@dataclass(frozen=True)
class AudioStream:
    codec_name: str = ""
    sample_rate: str = ""
    channels: Optional[int] = None
    channel_layout: str = ""


@dataclass(frozen=True)
class MediaInfo:
    audio_streams: Tuple[AudioStream, ...]
    duration: Optional[float] = None
    video_codec: str = ""
    video_profile: str = ""
    video_tag: str = ""
    pixel_format: str = ""
    width: Optional[int] = None
    height: Optional[int] = None
    format_name: str = ""


def _binary_candidates(name: str, explicit: Optional[str]) -> Iterable[str]:
    if explicit:
        yield explicit

    # A portable folder layout for both a source checkout and a PyInstaller
    # one-file/one-folder build.
    here = Path(__file__).resolve().parent
    roots = [here]
    # PyInstaller one-file applications unpack bundled files under _MEIPASS.
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        roots.insert(0, Path(bundle_root))
    for root in roots:
        for candidate in (root / name, root / f"{name}.exe", root / "tools" / name, root / "tools" / f"{name}.exe"):
            yield str(candidate)

    path_value = os.environ.get(name.upper() + "_PATH")
    if path_value:
        yield path_value
    found = shutil.which(name)
    if found:
        yield found


def find_binary(name: str, explicit: Optional[str] = None, required: bool = True) -> Optional[str]:
    """Find an FFmpeg executable without relying on the current directory."""
    seen = set()
    for candidate in _binary_candidates(name, explicit):
        if candidate in seen:
            continue
        seen.add(candidate)
        path = Path(candidate)
        if path.is_file():
            return str(path)
    if required:
        raise TranscodeError(
            f"找不到 {name}。请将 {name}.exe 加入 PATH，或放入脚本同目录/tools，"
            f"也可以使用 --{name} 指定完整路径。"
        )
    return None


def find_resource(relative_name: str) -> Optional[Path]:
    """Find bundled resources, then sidecar files beside the frozen EXE."""
    roots: List[Path] = []
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        roots.append(Path(bundle_root))
    roots.append(Path(__file__).resolve().parent)
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)
    for root in roots:
        candidate = root / relative_name
        if candidate.is_file():
            return candidate
    return None


def _hardware_quality_args(encoder: str, crf: int) -> List[str]:
    """Map the quality target to exactly one hardware encoder API."""
    qp = str(max(18, min(35, crf + 2)))
    if encoder in ("hevc_nvenc", "h264_nvenc"):
        return ["-rc", "constqp", "-qp", qp]
    if encoder in ("hevc_qsv", "h264_qsv"):
        return ["-global_quality", qp]
    if encoder in ("hevc_amf", "h264_amf"):
        return ["-rc", "cqp", "-qp_i", qp, "-qp_p", qp]
    raise TranscodeError(f"没有为硬件编码器定义质量参数：{encoder}")


def _encoder_can_start(ffmpeg: str, encoder: str) -> bool:
    """Probe one frame so auto hardware selection does not depend on driver luck."""
    command = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=320x180:r=24",
        "-frames:v",
        "1",
        "-an",
        "-c:v",
        encoder,
        *_hardware_quality_args(encoder, 20),
        "-profile:v",
        "main",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "null",
        "-",
    ]
    try:
        completed = subprocess.run(
            [ffmpeg, *command],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            **_hidden_process_options(),
        )
        return completed.returncode == 0
    except OSError:
        return False


def choose_video_encoder(ffmpeg: str, requested: str) -> Tuple[str, bool]:
    """Choose a working encoder and whether CPU fallback is allowed."""
    if requested == "cpu":
        return "libx265", False
    if requested in HARDWARE_ENCODERS:
        encoder = HARDWARE_ENCODERS[requested]
        if not _encoder_can_start(ffmpeg, encoder):
            raise TranscodeError(f"当前电脑无法启动 {encoder}，请改用 CPU 或自动模式。")
        return encoder, False
    if requested not in ("auto", "gpu"):
        raise TranscodeError(f"不支持的编码器模式：{requested}")
    for encoder in HARDWARE_ENCODERS.values():
        if _encoder_can_start(ffmpeg, encoder):
            return encoder, requested == "auto"
    if requested == "gpu":
        raise TranscodeError("没有可用的 GPU 视频编码器，请更新显卡驱动或选择 CPU。")
    return "libx265", False


def _choose_watermark_encoder(ffmpeg: str, requested: str, video_codec: str = "hevc") -> Tuple[str, str]:
    """Probe the requested codec, including the older NVENC runtime."""
    if video_codec not in ("hevc", "h264"):
        raise TranscodeError(f"不支持的视频编码：{video_codec}")
    cpu_encoder = "libx265" if video_codec == "hevc" else "libx264"
    if requested == "cpu":
        return ffmpeg, cpu_encoder
    if requested not in ("auto", "gpu"):
        raise TranscodeError(f"不支持的编码器模式：{requested}")
    nvenc = f"{video_codec}_nvenc"
    if _encoder_can_start(ffmpeg, nvenc):
        return ffmpeg, nvenc
    compatible = find_resource("tools/ffmpeg-nvenc-compat.exe")
    if compatible is not None and _encoder_can_start(str(compatible), nvenc):
        return str(compatible), nvenc
    for encoder in (f"{video_codec}_qsv", f"{video_codec}_amf"):
        if _encoder_can_start(ffmpeg, encoder):
            return ffmpeg, encoder
    if requested == "gpu":
        label = "H.265" if video_codec == "hevc" else "H.264"
        raise TranscodeError(f"没有可用的 GPU {label} 编码器，请更新显卡驱动或选择 CPU。")
    return ffmpeg, cpu_encoder


def expand_inputs(raw_inputs: Sequence[str], recursive: bool = False) -> List[Path]:
    """Expand files and directories, preserving command-line order and de-duping."""
    result: List[Path] = []
    seen = set()
    for raw in raw_inputs:
        path = Path(raw).expanduser()
        if not path.exists():
            raise TranscodeError(f"输入不存在：{path}")
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            iterator = path.rglob("*") if recursive else path.glob("*")
            candidates = [item for item in iterator if item.is_file()]
        else:
            candidates = []
        for item in candidates:
            if item.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            resolved = item.resolve()
            if resolved not in seen:
                seen.add(resolved)
                result.append(resolved)
    if not result:
        raise TranscodeError("没有找到可处理的视频文件。支持的扩展名：" + ", ".join(sorted(VIDEO_EXTENSIONS)))
    return result


def probe_media(ffprobe: str, source: Path) -> Optional[MediaInfo]:
    """Read stream metadata.  A missing/old ffprobe is non-fatal for encoding."""
    command = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(source),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            **_hidden_process_options(),
        )
        if completed.returncode != 0:
            return None
        payload = json.loads(completed.stdout or "{}")
    except (OSError, ValueError, json.JSONDecodeError):
        return None

    streams = payload.get("streams", [])
    audio: List[AudioStream] = []
    first_video = {}
    for stream in streams:
        kind = stream.get("codec_type")
        if kind == "audio":
            channels = stream.get("channels")
            audio.append(
                AudioStream(
                    codec_name=str(stream.get("codec_name", "")),
                    sample_rate=str(stream.get("sample_rate", "")),
                    channels=int(channels) if isinstance(channels, int) else None,
                    channel_layout=str(stream.get("channel_layout", "")),
                )
            )
        elif kind == "video" and not first_video:
            first_video = stream
    duration: Optional[float] = None
    try:
        parsed_duration = float(payload.get("format", {}).get("duration", ""))
        if math.isfinite(parsed_duration) and parsed_duration > 0:
            duration = parsed_duration
    except (TypeError, ValueError):
        pass

    return MediaInfo(
        audio_streams=tuple(audio),
        duration=duration,
        video_codec=str(first_video.get("codec_name", "")),
        video_profile=str(first_video.get("profile", "")),
        video_tag=str(first_video.get("codec_tag_string", "")),
        pixel_format=str(first_video.get("pix_fmt", "")),
        width=first_video.get("width") if isinstance(first_video.get("width"), int) else None,
        height=first_video.get("height") if isinstance(first_video.get("height"), int) else None,
        format_name=str(payload.get("format", {}).get("format_name", "")),
    )


def probe_video(ffprobe: str, source: Path) -> Optional[VideoInfo]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames,pix_fmt:format=duration",
        str(source),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", **_hidden_process_options())
        payload = json.loads(completed.stdout or "{}")
        stream = (payload.get("streams") or [{}])[0]
        width, height = int(stream.get("width", 0)), int(stream.get("height", 0))
        if not width or not height:
            return None
        fps_text = str(stream.get("r_frame_rate", "25/1"))
        numerator, denominator = (fps_text.split("/", 1) + ["1"])[:2]
        fps = float(numerator) / max(1.0, float(denominator))
        duration_value = payload.get("format", {}).get("duration")
        duration = float(duration_value) if duration_value else None
        frame_count = int(stream["nb_frames"]) if str(stream.get("nb_frames", "")).isdigit() else None
        return VideoInfo(width, height, fps, fps_text, frame_count, duration, str(stream.get("pix_fmt", "")), ())
    except (OSError, ValueError, TypeError, json.JSONDecodeError, ZeroDivisionError):
        return None


def _require_watermark_dependencies() -> None:
    if np is None or Image is None:
        raise TranscodeError("逐帧水印处理需要 numpy 和 Pillow；发布版会内置这些组件。")


def _total_video_frames(info: VideoInfo) -> int:
    """Return a usable frame count even when ffprobe omits ``nb_frames``."""
    if info.frame_count and info.frame_count > 0:
        return int(info.frame_count)
    if info.duration and info.duration > 0:
        return max(1, int(round(info.duration * max(info.fps, 1.0))))
    return 1


def _normalise_frame_intervals(
    intervals: Optional[Sequence[FrameInterval]],
    total_frames: int,
) -> Tuple[FrameInterval, ...]:
    """Clamp, sort, and merge inclusive frame intervals."""
    if not intervals or total_frames <= 0:
        return ()
    clamped: List[FrameInterval] = []
    last_frame = max(0, int(total_frames) - 1)
    for item in intervals:
        try:
            start, end = int(item[0]), int(item[1])
        except (IndexError, TypeError, ValueError):
            continue
        start, end = max(0, min(last_frame, start)), max(0, min(last_frame, end))
        if end < start:
            start, end = end, start
        clamped.append((start, end))
    if not clamped:
        return ()
    clamped.sort()
    merged: List[FrameInterval] = [clamped[0]]
    for start, end in clamped[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end + 1:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _normalise_watermark_regions(
    regions: Optional[Sequence[WatermarkRegion]],
    size: Tuple[int, int],
    fps: float,
    total_frames: int,
) -> Tuple[Tuple[Rectangle, FrameInterval], ...]:
    """Validate rectangle/time rows and convert seconds to inclusive frames."""
    if not regions:
        return ()
    width, height = size
    last_frame = max(0, int(total_frames) - 1)
    result: List[Tuple[Rectangle, FrameInterval]] = []
    for item in regions:
        try:
            rectangle, start_seconds, end_seconds = item
            left, top, right, bottom = (int(value) for value in rectangle)
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError
            start_time = 0.0 if start_seconds is None else float(start_seconds)
            end_time = None if end_seconds is None else float(end_seconds)
            if not math.isfinite(start_time) or start_time < 0 or (end_time is not None and (not math.isfinite(end_time) or end_time <= start_time)):
                raise ValueError
            start = int(math.ceil(start_time * max(fps, 1.0) - 1e-8))
            end = last_frame if end_time is None else min(last_frame, int(math.ceil(end_time * max(fps, 1.0) - 1e-8)) - 1)
        except (TypeError, ValueError, IndexError, OverflowError):
            raise TranscodeError("水印矩形或开始/结束时间无效。")
        if start <= end:
            result.append(((left, top, right, bottom), (start, end)))
    return tuple(result)


def _watermark_region_segments(regions, total_frames, intervals=None):
    """Split at every mask change so STTN never repairs a frame outside its time."""
    allowed = ((0, total_frames - 1),) if intervals is None else _normalise_frame_intervals(intervals, total_frames)
    boundaries = {value for _rect, (start, end) in regions for value in (start, end + 1)}
    boundaries.update(value for start, end in allowed for value in (start, end + 1))
    points = sorted(boundaries)
    result = []
    for start, stop in zip(points, points[1:]):
        active = tuple(rect for rect, (a, b) in regions if a <= start <= b)
        if active and any(a <= start <= b for a, b in allowed):
            result.append((start, stop - 1, active))
    return tuple(result)


def _mask_black_rectangles(frame, rectangles):
    if not rectangles:
        return frame
    result = frame.copy()
    draw = ImageDraw.Draw(result)
    for left, top, right, bottom in rectangles:
        draw.rectangle((left, top, right - 1, bottom - 1), fill=(0, 0, 0))
    return result


def _split_selection_regions(regions):
    """UI rows optionally carry a fourth field: inpaint (default) or black."""
    repair, black = [], []
    for row in regions:
        kind = row[3] if len(row) == 4 else "inpaint"
        if kind not in ("inpaint", "black"):
            raise TranscodeError("未知的矩形处理方式。")
        (black if kind == "black" else repair).append(tuple(row[:3]))
    return tuple(repair), tuple(black)


def _scale_watermark_selection(mask, regions, size):
    """Reuse only matching aspect ratios and scale coordinates with the mask."""
    width, height = mask.size
    if abs(width / height - size[0] / size[1]) > 0.01:
        raise TranscodeError("画幅不同，请在队列中选择此视频并单独确认选区。")
    scaled = None if not regions else tuple(
        ((max(0, int(left * size[0] / width)), max(0, int(top * size[1] / height)),
          min(size[0], int(math.ceil(right * size[0] / width))),
          min(size[1], int(math.ceil(bottom * size[1] / height)))), start, end, *kind)
        for (left, top, right, bottom), start, end, *kind in regions
    )
    return mask.resize(size, Image.Resampling.NEAREST), scaled


def _watermark_output_paths(sources, output_directory=None):
    """Allocate unique destinations even for equal stems in different folders."""
    reserved = {str(Path(source).resolve()).casefold() for source in sources}
    targets = []
    for source in sources:
        source = Path(source).resolve()
        directory = Path(output_directory).resolve() if output_directory else source.parent
        target = directory / f"{source.stem}_watermark_removed.mp4"
        index = 2
        while str(target).casefold() in reserved:
            target = directory / f"{source.stem}_watermark_removed_{index}.mp4"
            index += 1
        reserved.add(str(target).casefold())
        targets.append(target)
    return targets


def _watermark_mask(
    size: Tuple[int, int],
    rectangle: Optional[Rectangle],
    feather: int,
    painted_mask: Optional["Image.Image"] = None,
    rectangles: Optional[Sequence[Rectangle]] = None,
) -> "Image.Image":
    _require_watermark_dependencies()
    if painted_mask is not None:
        if painted_mask.size != size:
            raise TranscodeError("画笔蒙版尺寸与视频帧不一致。")
        mask = painted_mask.convert("L").copy()
    else:
        selected = list(rectangles or ())
        if rectangle is not None:
            selected.append(rectangle)
        if not selected:
            raise TranscodeError("请先画出水印蒙版或框选水印区域。")
        mask = Image.new("L", size, 0)
        for current in selected:
            left, top, right, bottom = current
            mask.paste(255, (left, top, right, bottom))
    if feather > 0:
        # Keep the selected core opaque, then smoothly decay from 255 to zero
        # outside it. max(core, GaussianBlur(core)) jumps at the core boundary.
        values = np.asarray(mask)
        if np.any(values == 255):
            expanded = mask.point(lambda value: 255 if value == 255 else 0)
            softened = values.copy()
            for distance in range(1, min(feather, max(size)) + 1):
                expanded = expanded.filter(ImageFilter.MaxFilter(3))
                ramp = max(0.0, 1.0 - distance / (feather + 1.0))
                alpha = round(255.0 * ramp * ramp * (3.0 - 2.0 * ramp))
                np.maximum(softened, np.minimum(np.asarray(expanded), alpha), out=softened)
        else:
            softened = np.asarray(mask.filter(ImageFilter.GaussianBlur(feather)))
        mask = Image.fromarray(np.maximum(values, softened))
    return mask


def extract_video_frames(
    source: Path,
    ffmpeg: str,
    info: VideoInfo,
    start_frame: int,
    count: int,
) -> List["Image.Image"]:
    """Decode a short contiguous frame range for preview or STTN references."""
    _require_watermark_dependencies()
    if count <= 0:
        return []
    start_frame = max(0, start_frame)
    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-ss",
        str(start_frame / max(info.fps, 1.0)),
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-frames:v",
        str(count),
        "-",
    ]
    completed = subprocess.run(command, capture_output=True, **_hidden_process_options())
    if completed.returncode != 0 or not completed.stdout:
        raise TranscodeError("无法读取视频帧序列。")
    frame_bytes = info.width * info.height * 3
    available = min(count, len(completed.stdout) // frame_bytes)
    if available <= 0:
        raise TranscodeError("FFmpeg 返回了无效的预览帧序列。")
    raw = np.frombuffer(completed.stdout, dtype=np.uint8, count=available * frame_bytes)
    raw = raw.reshape((available, info.height, info.width, 3))
    return [Image.fromarray(raw[index], "RGB").copy() for index in range(available)]


def extract_video_frame(source: Path, ffmpeg: str, info: VideoInfo, frame_index: int) -> "Image.Image":
    """Decode one source frame for selection or repaired-preview rendering."""
    return extract_video_frames(source, ffmpeg, info, frame_index, 1)[0]


def _optional_video_frame(
    source: Path,
    ffmpeg: str,
    info: VideoInfo,
    frame_index: int,
) -> Optional["Image.Image"]:
    """Read an STTN reference frame, tolerating inaccurate container duration."""
    try:
        return extract_video_frame(source, ffmpeg, info, frame_index)
    except TranscodeError:
        return None


def _inpaint_frame(frame: "Image.Image", mask: "Image.Image", radius: int, model: Optional[LocalInpaintModel]) -> "Image.Image":
    """Repair one frame with a local model, or a deterministic local fallback."""
    _require_watermark_dependencies()
    if model is not None:
        return model(frame, mask)
    # Pillow's local median/blur fill avoids network services and keeps the
    # operation frame-local. It is deliberately conservative around edges.
    blurred = frame.filter(ImageFilter.GaussianBlur(max(1, radius)))
    return Image.composite(blurred, frame, mask)


IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP", ".bmp": "BMP", ".tif": "TIFF", ".tiff": "TIFF"}


def load_still_image(source: Path) -> "Image.Image":
    _require_watermark_dependencies()
    if source.suffix.lower() not in IMAGE_FORMATS:
        raise TranscodeError("请选择 PNG、JPG、WebP、BMP 或 TIFF 图片。")
    with Image.open(source) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise TranscodeError("暂不支持动图或多页图片，请选择单张静态图片。")
        oriented = ImageOps.exif_transpose(image)
        result = oriented.convert("RGBA" if "A" in oriented.getbands() or "transparency" in oriented.info else "RGB")
        result.info = {key: value for key, value in oriented.info.items() if key in ("exif", "icc_profile", "dpi")}
        image.close()
        oriented.close()
        return result


def image_watermark_preview(source: Path, *, painted_mask: "Image.Image", model_path: Path,
                            feather: int = 8, compute_engine: str = "auto",
                            model_kind: str = INPAINT_MODEL_STTN,
                            engine_callback: Optional[Callable[[str], None]] = None) -> "Image.Image":
    require_registration()
    image = load_still_image(source)
    if painted_mask.size != image.size:
        raise TranscodeError("蒙版尺寸与图片不一致，请重新选择区域。")
    mask = _watermark_mask(image.size, None, feather, painted_mask)
    if not mask.getbbox():
        raise TranscodeError("请先标记水印区域。")
    if model_kind == INPAINT_MODEL_STTN:
        model = SttnVideoModel(model_path, compute_engine=compute_engine)
    elif model_kind == INPAINT_MODEL_LAMA:
        model = LocalInpaintModel(model_path, compute_engine)
    else:
        raise TranscodeError("不支持的图片修复模型。")
    if engine_callback:
        engine_callback(model.engine_label)
    rgb = image.convert("RGB")
    repaired = model.repair_frames([rgb], mask)[0] if model_kind == INPAINT_MODEL_STTN else model(rgb, mask)
    if image.mode == "RGBA":
        repaired.putalpha(image.getchannel("A"))
    repaired.info = image.info.copy()
    return repaired


def remove_watermark_image(source: Path, target: Path, *, painted_mask: "Image.Image", model_path: Path,
                           feather: int = 8, compute_engine: str = "auto", overwrite: bool = False,
                           model_kind: str = INPAINT_MODEL_STTN,
                           cancel_event: Optional[threading.Event] = None,
                           engine_callback: Optional[Callable[[str], None]] = None) -> None:
    require_registration()
    if source.resolve() == target.resolve():
        raise TranscodeError("输出路径不能覆盖原图片。")
    if target.suffix.lower() != source.suffix.lower() or target.suffix.lower() not in IMAGE_FORMATS:
        raise TranscodeError("图片输出须保留原文件格式。")
    if target.exists() and not overwrite:
        raise TranscodeError("输出已存在，请确认覆盖或更换目录。")
    def check_cancel():
        if cancel_event and cancel_event.is_set():
            raise TranscodeError("已停止图片处理。")
    check_cancel()
    repaired = image_watermark_preview(source, painted_mask=painted_mask, model_path=model_path,
                                       feather=feather, compute_engine=compute_engine, model_kind=model_kind, engine_callback=engine_callback)
    check_cancel()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(target)
    fmt = IMAGE_FORMATS[target.suffix.lower()]
    options = {key: value for key, value in repaired.info.items() if key in ("exif", "icc_profile", "dpi")}
    if fmt == "JPEG":
        options.update(quality=95, subsampling=0)
    elif fmt == "WEBP":
        options.update(lossless=True)
    try:
        repaired.save(temporary, format=fmt, **options)
        with Image.open(temporary) as output:
            try:
                output.load()
                if output.size != repaired.size or output.format != fmt:
                    raise TranscodeError("输出图片验证失败。")
            finally:
                # TIFF can keep a second descriptor after load(); explicitly
                # release it before atomically replacing the destination.
                output.close()
        check_cancel()
        if target.exists() and not overwrite:
            raise TranscodeError("输出文件已存在，未覆盖。")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def watermark_preview_frame(
    source: Path,
    ffmpeg: str,
    ffprobe: str,
    rectangle: Optional[Rectangle],
    frame_index: int = 0,
    feather: int = 8,
    radius: int = 5,
    model_path: Optional[Path] = None,
    model_kind: str = INPAINT_MODEL_LAMA,
    painted_mask: Optional["Image.Image"] = None,
    watermark_intervals: Optional[Sequence[FrameInterval]] = None,
    watermark_regions: Optional[Sequence[WatermarkRegion]] = None,
    black_mask_regions: Optional[Sequence[WatermarkRegion]] = None,
    compute_engine: str = "auto",
    engine_callback: Optional[Callable[[str], None]] = None,
) -> "Image.Image":
    require_registration()
    _require_watermark_dependencies()
    info = probe_video(ffprobe, source)
    if not info:
        raise TranscodeError("无法读取视频帧信息。")
    total_frames = _total_video_frames(info)
    frame_index = min(max(0, frame_index), max(0, total_frames - 1))
    if watermark_regions is not None and (rectangle is not None or painted_mask is not None):
        raise TranscodeError("请使用独立矩形时间配置或固定蒙版，不能同时传入。")
    intervals: Tuple[FrameInterval, ...] = ()
    region_specs = _normalise_watermark_regions(watermark_regions, (info.width, info.height), info.fps, total_frames)
    active_rectangles: Optional[Tuple[Rectangle, ...]] = None
    if watermark_regions is not None:
        segments = _watermark_region_segments(region_specs, total_frames, watermark_intervals)
        active_rectangles = next((rects for start, end, rects in segments if start <= frame_index <= end), ())
        intervals = tuple((start, end) for start, end, _rects in segments)
    elif watermark_intervals is not None:
        intervals = _normalise_frame_intervals(watermark_intervals, total_frames)
    black_specs = _normalise_watermark_regions(black_mask_regions, (info.width, info.height), info.fps, total_frames)
    active_black_rectangles = tuple(rect for rect, (start, end) in black_specs if start <= frame_index <= end)
    repair_current = bool(active_rectangles) if watermark_regions is not None else (rectangle is not None or painted_mask is not None)
    if watermark_intervals is not None:
        repair_current = repair_current and any(start <= frame_index <= end for start, end in intervals)
    if not repair_current:
        return _mask_black_rectangles(extract_video_frame(source, ffmpeg, info, frame_index), active_black_rectangles)
    mask = _watermark_mask((info.width, info.height), rectangle, feather, painted_mask, active_rectangles)
    if model_kind == INPAINT_MODEL_STTN:
        if model_path is None:
            raise TranscodeError("STTN 模式需要有效的 ONNX 模型。")
        active_interval = next(
            ((start, end) for start, end in intervals if start <= frame_index <= end),
            (0, max(0, total_frames - 1)),
        )
        sequence_start = max(active_interval[0], frame_index - STTN_TARGET_BATCH // 2)
        sequence_end = min(active_interval[1], sequence_start + STTN_TARGET_BATCH - 1)
        sequence_start = max(active_interval[0], sequence_end - STTN_TARGET_BATCH + 1)
        frames = extract_video_frames(source, ffmpeg, info, sequence_start, sequence_end - sequence_start + 1)
        target_offset = min(frame_index - sequence_start, len(frames) - 1)
        before = _optional_video_frame(source, ffmpeg, info, active_interval[0] - 1) if active_interval[0] > 0 else None
        after = _optional_video_frame(source, ffmpeg, info, active_interval[1] + 1) if active_interval[1] + 1 < total_frames else None
        model = SttnVideoModel(model_path, compute_engine=compute_engine)
        if engine_callback:
            engine_callback(model.engine_label)
        repaired = model.repair_frames(frames, mask, reference_frames=(before, after))
        return _mask_black_rectangles(repaired[target_offset], active_black_rectangles)
    if model_kind != INPAINT_MODEL_LAMA:
        raise TranscodeError(f"不支持的修复模型：{model_kind}")
    frame = extract_video_frame(source, ffmpeg, info, frame_index)
    model = LocalInpaintModel(model_path, compute_engine) if model_path else None
    if model and engine_callback:
        engine_callback(model.engine_label)
    return _mask_black_rectangles(_inpaint_frame(frame, mask, radius, model), active_black_rectangles)


class _OrderedFramePipeline:
    """Overlap independent CUDA batches while publishing frames in input order."""

    def __init__(self, model, size, mask, cancel_event=None):
        self.model, self.size, self.mask = model, size, mask
        self.cancel_event = cancel_event
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="watermark-prepare")
        self.pending = deque()

    def submit(self, frames, references, mask=None):
        if len(self.pending) >= 2:
            raise TranscodeError("STTN流水线队列已满。")
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise TranscodeError("用户已停止水印处理。")
        self.pending.append(self.executor.submit(self.model.repair_rgb_frames, tuple(frames), self.size, mask if mask is not None else self.mask,
                                                 reference_frames=references))

    def take(self):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise TranscodeError("用户已停止水印处理。")
        result = self.pending.popleft().result()
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise TranscodeError("用户已停止水印处理。")
        return result

    def close(self):
        for future in self.pending:
            future.cancel()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()


class _VideoFrameWriter:
    """Feed the encoder while the main thread repairs the next frame batch."""

    def __init__(self, stream, cancel_event=None):
        self.stream = stream
        self.cancel_event = cancel_event
        self.queue = Queue(maxsize=2)
        self.stopped = threading.Event()
        self.done = threading.Event()
        self.error = None
        self.completed = 0
        self.thread = threading.Thread(target=self._run, name="watermark-encoder", daemon=True)
        self.thread.start()

    def _check(self):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise TranscodeError("用户已停止水印处理。")
        if self.error is not None:
            raise TranscodeError("逐帧编码器提前退出。") from self.error
        if self.stopped.is_set():
            raise TranscodeError("逐帧编码已停止。")

    def _run(self):
        try:
            while not self.stopped.is_set():
                try:
                    data = self.queue.get(timeout=0.1)
                except Empty:
                    continue
                if data is None:
                    break
                view = memoryview(data)
                while view and not self.stopped.is_set():
                    written = self.stream.write(view)
                    if not written:
                        raise BrokenPipeError("编码器没有接收完整帧")
                    view = view[written:]
                if not self.stopped.is_set():
                    self.completed += 1
        except Exception as exc:
            self.error = exc
        finally:
            try:
                self.stream.close()
            except Exception as exc:
                if self.error is None:
                    self.error = exc
            self.done.set()

    def submit(self, data):
        while True:
            self._check()
            try:
                self.queue.put(data, timeout=0.1)
                return
            except Full:
                continue

    def finish(self):
        self.submit(None)
        while not self.done.wait(0.1):
            self._check()
        self._check()


def remove_watermark_video(
    source: Path,
    target: Path,
    *,
    ffmpeg: str,
    ffprobe: str,
    rectangle: Optional[Rectangle],
    feather: int = 8,
    radius: int = 5,
    model_path: Optional[Path] = None,
    model_kind: str = INPAINT_MODEL_LAMA,
    crf: int = 18,
    preset: str = "medium",
    video_codec: str = "hevc",
    audio_mode: str = "copy",
    copy_subtitles: bool = False,
    overwrite: bool = False,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    painted_mask: Optional["Image.Image"] = None,
    watermark_intervals: Optional[Sequence[FrameInterval]] = None,
    watermark_regions: Optional[Sequence[WatermarkRegion]] = None,
    black_mask_regions: Optional[Sequence[WatermarkRegion]] = None,
    compute_engine: str = "auto",
    engine_callback: Optional[Callable[[str], None]] = None,
) -> None:
    """Repair selected frames locally and re-encode while preserving audio."""
    require_registration()
    _require_watermark_dependencies()
    if source.resolve() == target.resolve():
        raise TranscodeError("输出路径不能覆盖输入文件。")
    if target.exists() and not overwrite:
        raise TranscodeError(f"输出已存在：{target}（请勾选覆盖已有输出，或更换输出目录）")
    info = probe_video(ffprobe, source)
    media = probe_media(ffprobe, source)
    if not info or not media:
        raise TranscodeError("无法读取视频信息。")
    if rectangle is not None:
        left, top, right, bottom = rectangle
        if not (0 <= left < right <= info.width and 0 <= top < bottom <= info.height):
            raise TranscodeError("水印区域超出视频边界。")
    if painted_mask is not None and painted_mask.size != (info.width, info.height):
        raise TranscodeError("画笔蒙版尺寸与视频帧不一致。")
    total_frames = _total_video_frames(info)
    if watermark_regions is not None and (rectangle is not None or painted_mask is not None):
        raise TranscodeError("请使用独立矩形时间配置或固定蒙版，不能同时传入。")
    normalised_regions = _normalise_watermark_regions(
        watermark_regions, (info.width, info.height), info.fps, total_frames
    )
    normalised_black_regions = _normalise_watermark_regions(
        black_mask_regions, (info.width, info.height), info.fps, total_frames
    )
    if black_mask_regions and len(normalised_black_regions) != len(black_mask_regions):
        raise TranscodeError("有黑色遮罩的时间范围内没有视频帧，请检查开始/结束时间。")
    normalised_intervals = _normalise_frame_intervals(watermark_intervals, total_frames)
    segments = _watermark_region_segments(normalised_regions, total_frames, watermark_intervals)
    if watermark_regions is not None:
        normalised_intervals = tuple((start, end) for start, end, _rects in segments)
    # AI batches retain every mask-change boundary. Black covers are applied
    # independently to ordered output frames, after inference (if any).
    repair_all_frames = watermark_intervals is None and watermark_regions is None
    processing_intervals = ((0, max(0, total_frames - 1)),) if repair_all_frames else normalised_intervals
    if black_mask_regions is not None and watermark_regions is None and rectangle is None and painted_mask is None:
        processing_intervals = ()
    if model_kind not in (INPAINT_MODEL_STTN, INPAINT_MODEL_LAMA):
        raise TranscodeError(f"不支持的修复模型：{model_kind}")
    target.parent.mkdir(parents=True, exist_ok=True)
    has_repairs = bool(processing_intervals)
    frame_model = LocalInpaintModel(model_path, compute_engine) if model_kind == INPAINT_MODEL_LAMA and model_path and has_repairs else None
    if model_kind == INPAINT_MODEL_STTN and model_path is None and has_repairs:
        raise TranscodeError("STTN 模式需要有效的 ONNX 模型。")
    sttn_model = SttnVideoModel(model_path, compute_engine=compute_engine, fixed_time=STTN_TARGET_BATCH) if model_kind == INPAINT_MODEL_STTN and model_path and has_repairs else None
    encoding_ffmpeg, video_encoder = _choose_watermark_encoder(ffmpeg, compute_engine, video_codec)
    codec_label = "H.265" if video_codec == "hevc" else "H.264"
    encoder_label = f"{video_encoder} · {codec_label}"
    ai_label = (sttn_model or frame_model).engine_label if (sttn_model or frame_model) else "无需 AI 修复"
    if engine_callback:
        engine_callback(f"{ai_label} · 编码 {encoder_label}")
    mask = _watermark_mask((info.width, info.height), rectangle, feather, painted_mask) if has_repairs and watermark_regions is None else None
    region_masks: dict[Tuple[Rectangle, ...], "Image.Image"] = {}

    def active_region_rectangles(frame_index: int) -> Tuple[Rectangle, ...]:
        active = tuple(rect for rect, interval in normalised_regions if interval[0] <= frame_index <= interval[1])
        return active

    def mask_for_frame(frame_index: int) -> Optional["Image.Image"]:
        if not has_repairs:
            return None
        if not normalised_regions:
            return mask
        active = active_region_rectangles(frame_index)
        if not active:
            return None
        if active not in region_masks:
            region_masks[active] = _watermark_mask((info.width, info.height), rectangle, feather, painted_mask, active)
        return region_masks[active]

    def black_rectangles_for_frame(frame_index: int) -> Tuple[Rectangle, ...]:
        return tuple(rect for rect, (start, end) in normalised_black_regions if start <= frame_index <= end)
    sttn_references: dict[int, Tuple[Optional["Image.Image"], Optional["Image.Image"]]] = {}
    if sttn_model is not None and not repair_all_frames:
        for index, (start, end) in enumerate(processing_intervals):
            if cancel_event and cancel_event.is_set():
                raise TranscodeError("用户已停止水印处理。")
            before = _optional_video_frame(source, ffmpeg, info, start - 1) if start > 0 else None
            after = _optional_video_frame(source, ffmpeg, info, end + 1) if end + 1 < total_frames else None
            sttn_references[index] = (before, after)
    temp_video = target.with_name(f".{target.stem}.{os.getpid()}.frames.mp4")
    temp_mux = target.with_name(f".{target.stem}.{os.getpid()}.mux.mp4")
    temp_log = target.with_name(f".{target.stem}.{os.getpid()}.encoder.log")
    decode = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(source), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    encode = [
        encoding_ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{info.width}x{info.height}",
        "-r",
        info.fps_text,
        "-i",
        "-",
        "-c:v",
        video_encoder,
    ]
    if video_encoder in ("libx265", "libx264"):
        encode += ["-preset", preset, "-crf", str(crf)]
        if video_encoder == "libx265":
            encode += ["-x265-params", "repeat-headers=1:aud=1"]
    else:
        encode += _hardware_quality_args(video_encoder, crf)
        if video_encoder in ("hevc_nvenc", "h264_nvenc"):
            encode += ["-preset", {"fast": "p2", "medium": "p4", "slow": "p6"}.get(preset, "p4")]
    encode += [
        "-profile:v",
        "main",
        "-pix_fmt",
        "yuv420p",
        "-tag:v",
        "hvc1" if video_codec == "hevc" else "avc1",
        "-an",
        str(temp_video),
    ]
    decoder: Optional[subprocess.Popen[bytes]] = None
    encoder: Optional[subprocess.Popen[bytes]] = None
    writer = None
    repair_pipeline = None
    encoder_log = None
    frame_bytes = info.width * info.height * 3
    decoded = 0
    processed = 0
    repaired_count = 0
    black_mask_count = 0
    interval_index = 0
    processing_started = time.perf_counter()
    last_progress = 0.0
    last_log = 0.0
    transport_times = {"decode": 0.0, "queue_wait": 0.0, "frame_conversion": 0.0, "progress_callback": 0.0}
    performance_log = target.with_suffix('.performance.json')

    def save_performance(state):
        elapsed = time.perf_counter() - processing_started
        if sttn_model is not None:
            with sttn_model.timings_lock:
                metrics = dict(sttn_model.timings)
            transport_times["frame_conversion"] = metrics["frame_conversion"]
        else:
            metrics = {}
        data = {"version": APP_VERSION, "state": state, "ai_engine": ai_label, "video_encoder": video_encoder, "video_codec": video_codec,
                "elapsed_seconds": elapsed, "frames_submitted": processed,
                "frames_written": writer.completed if writer is not None else 0,
                "fps": (writer.completed if writer is not None else 0)/max(elapsed, 0.001),
                "cuda_pipeline_depth": 2 if repair_pipeline is not None else 1,
                "nvidia_gpu": sttn_model.session.gpu_metrics() if sttn_model is not None and hasattr(sttn_model.session, "gpu_metrics") else {},
                "repair_frames": repaired_count, "black_mask_frames": black_mask_count, "model_seconds": metrics, "transport_seconds": transport_times,
                "selection": {"source": str(source), "output": str(target),
                    "size": [info.width, info.height], "fps": info.fps,
                    "repair_regions_seconds": watermark_regions,
                    "black_regions_seconds": black_mask_regions,
                    "repair_regions_frames": normalised_regions,
                    "black_regions_frames": normalised_black_regions,
                    "black_fill_rgb": [0, 0, 0], "black_opacity": 255},
                "cuda_initialization_error": sttn_model.cuda_error if sttn_model is not None else None}
        try:
            performance_log.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass  # A metrics file must never fail a completed video export.
    try:
        save_performance("processing")
        decoder = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **_hidden_process_options())
        encoder_log = temp_log.open("wb")
        encoder = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=encoder_log, **_hidden_process_options())
        assert decoder.stdout is not None and encoder.stdin is not None
        writer = _VideoFrameWriter(encoder.stdin, cancel_event)
        if sttn_model is not None and sttn_model.engine_label == "GPU · CUDA":
            repair_pipeline = _OrderedFramePipeline(sttn_model, (info.width, info.height), mask, cancel_event)
        pending_frames: List[bytes] = []
        pending_interval = -1
        pending_mask_key: Optional[Tuple[Rectangle, ...]] = None
        pending_mask = None

        def write_output(output_bytes: bytes) -> None:
            nonlocal processed, last_progress, last_log, black_mask_count
            # All outputs arrive in frame order, including asynchronous CUDA batches.
            black_rectangles = black_rectangles_for_frame(processed)
            if black_rectangles:
                frame = Image.frombytes("RGB", (info.width, info.height), bytes(output_bytes))
                output_bytes = _mask_black_rectangles(frame, black_rectangles).tobytes()
                black_mask_count += 1
            queued_at = time.perf_counter()
            writer.submit(output_bytes)
            transport_times["queue_wait"] += time.perf_counter() - queued_at
            processed += 1
            now = time.perf_counter()
            if progress_callback and (now-last_progress >= 0.25 or processed == total_frames):
                last_progress = now
                engine = "STTN" if sttn_model is not None else "AI"
                fps = writer.completed / max(now-processing_started, 0.001)
                callback_started = time.perf_counter()
                progress_callback(
                    min(1.0, processed / max(total_frames, 1)),
                    f"{source.name}（{engine} 已修复 {repaired_count} 帧 · 遮罩 {black_mask_count} 帧 · {fps:.1f} 帧/秒 · {encoder_label}）",
                )
                transport_times["progress_callback"] += time.perf_counter()-callback_started
            if now-last_log >= 5:
                save_performance("processing")
                last_log = now

        def publish_repaired(repaired_frames):
            nonlocal repaired_count
            repaired_count += len(repaired_frames)
            for repaired in repaired_frames:
                write_output(repaired)

        def drain_repairs():
            if repair_pipeline is not None:
                while repair_pipeline.pending:
                    publish_repaired(repair_pipeline.take())

        def flush_sttn() -> None:
            nonlocal pending_interval, pending_mask_key
            if not pending_frames:
                return
            if sttn_model is None or pending_mask is None:
                raise TranscodeError("STTN 处理器未正确初始化。")
            references = sttn_references.get(pending_interval, (None, None))
            if repair_pipeline is not None:
                repair_pipeline.submit(pending_frames, references, pending_mask)
                if len(repair_pipeline.pending) == 2:
                    publish_repaired(repair_pipeline.take())
            else:
                publish_repaired(sttn_model.repair_rgb_frames(pending_frames, (info.width, info.height), pending_mask,
                                                              reference_frames=references))
            pending_frames.clear()
            pending_interval = -1
            pending_mask_key = None

        while True:
            if cancel_event and cancel_event.is_set():
                raise TranscodeError("用户已停止水印处理。")
            decode_started = time.perf_counter()
            raw = decoder.stdout.read(frame_bytes)
            transport_times["decode"] += time.perf_counter() - decode_started
            if len(raw) != frame_bytes:
                break
            frame_index = decoded
            decoded += 1
            while interval_index < len(processing_intervals) and frame_index > processing_intervals[interval_index][1]:
                interval_index += 1
            should_repair = (
                interval_index < len(processing_intervals)
                and processing_intervals[interval_index][0] <= frame_index <= processing_intervals[interval_index][1]
            )
            if should_repair and sttn_model is not None:
                current_mask = mask_for_frame(frame_index)
                current_key = active_region_rectangles(frame_index) if normalised_regions else ()
                if current_mask is None:
                    should_repair = False
                if pending_frames and (pending_interval != interval_index or pending_mask_key != current_key):
                    flush_sttn()
                if should_repair:
                    pending_interval = interval_index
                    pending_mask_key = current_key
                    pending_mask = current_mask
                    pending_frames.append(raw)
                    interval_end = processing_intervals[interval_index][1]
                    if len(pending_frames) >= STTN_TARGET_BATCH or frame_index >= interval_end:
                        flush_sttn()
                    continue
            if pending_frames:
                flush_sttn()
            drain_repairs()
            if should_repair:
                frame = Image.fromarray(np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)), "RGB")
                current_mask = mask_for_frame(frame_index)
                if current_mask is None:
                    output_bytes = raw
                    write_output(output_bytes)
                    continue
                repaired = _inpaint_frame(frame, current_mask, radius, frame_model)
                repaired_count += 1
                output_bytes = np.asarray(repaired, dtype=np.uint8).tobytes()
            else:
                # Clean frames do not need a Pillow/NumPy round trip.  Write
                # the decoded RGB bytes straight through to FFmpeg so the
                # interval optimisation saves CPU as well as model calls.
                output_bytes = raw
            write_output(output_bytes)
        flush_sttn()
        drain_repairs()
        writer.finish()
        decoder.wait()
        encoder.wait()
        expected_black_frames = sum(
            end - start + 1 for start, end in _normalise_frame_intervals(
                tuple((start, min(end, processed - 1)) for _rect, (start, end) in normalised_black_regions
                      if start < processed), processed)
        )
        if normalised_black_regions and (not black_mask_count or black_mask_count != expected_black_frames):
            raise TranscodeError("黑色遮罩实际处理帧数与配置不一致，已停止发布输出。")
        if decoder.returncode != 0 or encoder.returncode != 0 or not temp_video.exists():
            encoder_log.flush()
            detail = temp_log.read_text(encoding="utf-8", errors="replace")[-1800:]
            raise TranscodeError(f"逐帧水印处理失败（{encoder_label}）：{detail}")
        mux_command = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", str(temp_video), "-i", str(source), "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1", "-map_chapters", "1", "-c:v", "copy"]
        if copy_subtitles:
            mux_command += ["-map", "1:s?", "-c:s", "copy"]
        if audio_mode == "copy":
            for index, stream in enumerate(media.audio_streams):
                if stream.codec_name.lower() in COPYABLE_MP4_AUDIO:
                    mux_command += [f"-c:a:{index}", "copy"]
                else:
                    mux_command += [f"-c:a:{index}", "aac", f"-b:a:{index}", "192k"]
        else:
            mux_command += ["-c:a", "aac", "-b:a", "192k"]
        mux_command += ["-movflags", "+faststart", str(temp_mux)]
        if subprocess.run(mux_command, **_hidden_process_options()).returncode != 0:
            raise TranscodeError("音视频合并失败。")
        output_info = probe_media(ffprobe, temp_mux)
        verify_output(media, output_info, audio_mode, video_codec=video_codec)
        if cancel_event and cancel_event.is_set():
            raise TranscodeError("用户已停止水印处理。")
        temp_mux.replace(target)
        save_performance("complete")
    except TranscodeError as exc:
        save_performance("cancelled" if cancel_event and cancel_event.is_set() else "failed")
        if not (cancel_event and cancel_event.is_set()) and encoder is not None and encoder.poll() not in (None, 0) and encoder_log is not None:
            encoder_log.flush()
            detail = temp_log.read_text(encoding="utf-8", errors="replace")[-1800:]
            if detail:
                raise TranscodeError(f"水印编码失败（{encoder_label}）：{detail}") from exc
        raise
    finally:
        if repair_pipeline is not None:
            repair_pipeline.close()
        if writer is not None:
            writer.stopped.set()
        for process in (decoder, encoder):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:
                        process.kill()
                    finally:
                        process.wait()
        if writer is not None:
            writer.thread.join(timeout=3)
        if sttn_model is not None:
            sttn_model.close()
        if decoder is not None and decoder.stdout is not None:
            decoder.stdout.close()
        if encoder_log is not None:
            encoder_log.close()
        for path in (temp_video, temp_mux, temp_log):
            if path.exists():
                path.unlink()


@dataclass(frozen=True)
class WatermarkPanel:
    widget: object
    is_busy: Callable[[], bool]
    suspend: Callable[[], None]
    shutdown: Callable[[], None]


def build_watermark_panel(parent: object, initial_source: Optional[str] = None, *, image_mode: bool = False) -> WatermarkPanel:
    """Build the watermark workspace inside the main application window."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    _require_watermark_dependencies()
    ffmpeg = find_binary("ffmpeg")
    ffprobe = find_binary("ffprobe")
    window = tk.Frame(parent)
    media_name = "图片" if image_mode else "视频"
    output_widgets = {}

    app_bg = "#f4f5f7"
    panel_bg = "#ffffff"
    canvas_bg = "#15161a"
    text_primary = "#17181c"
    text_secondary = "#68707d"
    border_color = "#e2e5ea"
    primary = "#6254e7"
    primary_hover = "#5143d4"
    font_family = "Microsoft YaHei UI"
    window.configure(background=app_bg)
    window.columnconfigure(0, weight=1)
    window.rowconfigure(2, weight=1)

    style = ttk.Style(window)
    style.configure(
        "Watermark.Horizontal.TProgressbar",
        troughcolor="#e8eaf0",
        background=primary,
        bordercolor="#e8eaf0",
        lightcolor=primary,
        darkcolor=primary,
    )

    source_var = tk.StringVar(value=initial_source or "")
    output_var = tk.StringVar(value="")
    output_to_source_var = tk.BooleanVar(value=True)
    output_display_var = tk.StringVar()
    frame_var = tk.StringVar(value="0")
    feather_var = tk.StringVar(value="8")
    radius_var = tk.StringVar(value="5")
    crf_var = tk.StringVar(value="18")
    preset_var = tk.StringVar(value="medium")
    codec_var = tk.StringVar(value="H.265")
    known_clean_var = tk.StringVar(value=f"{DEFAULT_CLEAN_PREFIX_SECONDS:g}")
    reuse_fixed_mask_var = tk.BooleanVar(value=True)
    mode_var = tk.StringVar(value="画笔" if image_mode else "矩形")
    brush_size_var = tk.StringVar(value="32")
    engine_labels = {
        INPAINT_MODEL_STTN: "STTN（CPU / GPU）",
        INPAINT_MODEL_LAMA: "LaMa（CPU）",
    }
    bundled_sttn = find_resource("models/sttn_det_fp32.onnx")
    bundled_lama = find_resource("models/lama_fp32.onnx") or find_resource("models/migan.onnx")
    default_model_kind = INPAINT_MODEL_STTN if bundled_sttn else INPAINT_MODEL_LAMA
    model_paths = {
        INPAINT_MODEL_STTN: str(bundled_sttn) if bundled_sttn else "",
        INPAINT_MODEL_LAMA: str(bundled_lama) if bundled_lama else "",
    }
    active_model_kind = {"value": default_model_kind}
    engine_var = tk.StringVar(value=engine_labels[default_model_kind])
    compute_var = tk.StringVar(value="自动")
    model_var = tk.StringVar(value=model_paths[default_model_kind])
    subtitle_note = tk.StringVar(value=f"选择{media_name}后，在画面上标记水印")
    source_meta_var = tk.StringVar(value=f"尚未载入{media_name}")
    selection_status_var = tk.StringVar(value="尚未选择")
    model_status_var = tk.StringVar()
    canvas_image = {
        "value": None,
        "current_image": None,
        "source_size": (0, 0),
        "display_scale": 1.0,
        "display_offset": (0, 0),
        "display_size": (0, 0),
        "rectangle": None,
        "regions": [],
        "region_template": [],
        "paint_mask": None,
        "confirmed_mask": None,
        "mask_template": None,
        "mask_template_size": None,
        "selection_source": None,
        "drag_start": None,
        "paint_last": None,
        "loaded_source": None,
        "overlay_value": None,
        "black_overlay_value": None,
        "overlay_needs_redraw": False,
        "show_overlay": True,
    }
    busy = {"value": False}
    cancel_event = threading.Event()
    batch_sources: List[Path] = []
    batch_count_var = tk.StringVar(value="尚未添加视频")
    source_selections = {}
    region_start_var = tk.StringVar(value="0")
    region_end_var = tk.StringVar(value="")
    region_kind_var = tk.StringVar(value="AI 修复")
    drawing_kind_var = tk.StringVar(value="AI 修复")
    drawing_hint_var = tk.StringVar(value="当前绘制：AI 修复（可连续画框）")
    region_editor_label = tk.StringVar(value="下一个矩形的设置")

    def flat_button(container: object, text: str, command: object, *, kind: str = "plain", width: int = 0) -> "tk.Button":
        colors = {
            "plain": ("#f0f1f4", text_primary, "#e5e7eb"),
            "primary": (primary, "#ffffff", primary_hover),
            "dark": ("#292a31", "#f7f7f8", "#343640"),
        }
        background, foreground, active_background = colors[kind]
        options = {
            "text": text,
            "command": command,
            "font": (font_family, 10),
            "background": background,
            "foreground": foreground,
            "activebackground": active_background,
            "activeforeground": foreground,
            "disabledforeground": "#a5a9b2",
            "relief": "flat",
            "borderwidth": 0,
            "highlightthickness": 0,
            "padx": 12,
            "pady": 5,
            "cursor": "hand2",
        }
        if width:
            options["width"] = width
        return tk.Button(container, **options)

    header = tk.Frame(window, background=panel_bg, height=58, highlightbackground=border_color, highlightthickness=1)
    header.grid(row=0, column=0, sticky="ew")
    header.grid_propagate(False)
    tk.Label(header, text=f"{media_name}去水印", font=(font_family, 15, "bold"), background=panel_bg, foreground=text_primary).pack(side="left", padx=(18, 10), pady=13)
    model_status_label = tk.Label(header, textvariable=model_status_var, font=(font_family, 9), background=panel_bg, foreground="#17804b")
    model_status_label.pack(side="right", padx=18)

    source_bar = tk.Frame(window, background=panel_bg)
    source_bar.grid(row=1, column=0, sticky="ew", padx=12, pady=(10, 0))
    source_bar.columnconfigure(1, weight=1)
    tk.Label(source_bar, text=media_name, font=(font_family, 10, "bold"), background=panel_bg, foreground=text_primary).grid(row=0, column=0, padx=(12, 9), pady=10)
    source_entry = tk.Entry(
        source_bar,
        textvariable=source_var,
        font=(font_family, 9),
        state="readonly",
        readonlybackground="#f7f8fa",
        foreground="#4b5260",
        relief="flat",
        borderwidth=0,
    )
    source_entry.grid(row=0, column=1, sticky="ew", ipady=7)
    tk.Label(source_bar, textvariable=source_meta_var, font=(font_family, 9), background=panel_bg, foreground=text_secondary).grid(row=0, column=2, padx=12)

    def choose_source() -> None:
        filetypes = (("图片", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"),) if image_mode else (("视频", "*.mp4 *.mkv *.mov *.avi *.ts *.m2ts"),)
        path = filedialog.askopenfilename(parent=window, title=f"选择{media_name}", filetypes=filetypes)
        if path:
            save_source_selection()
            stop_playback()
            source_var.set(path)
            playback["info"] = None
            playback["source"] = None
            frame_var.set("0")
            timeline_var.set(0.0)
            playback_time_var.set("00:00 / 00:00")
            source_meta_var.set(f"正在读取{media_name}...")
            window.after(30, load_preview)

    def save_source_selection() -> None:
        selected = canvas_image.get("selection_source")
        if selected and canvas_image.get("confirmed_mask") is not None:
            source_selections[selected] = (
                canvas_image["confirmed_mask"].copy(), tuple(canvas_image["regions"]),
            )

    def add_batch_files() -> None:
        paths = filedialog.askopenfilenames(parent=window, title="批量添加视频", filetypes=(("视频", " ".join("*" + ext for ext in sorted(VIDEO_EXTENSIONS))),))
        if paths and not batch_sources and source_var.get():
            paths = (source_var.get(), *paths)
        for value in paths:
            path = Path(value).resolve()
            if path not in batch_sources:
                batch_sources.append(path)
                batch_list.insert("end", path.name)
        batch_count_var.set(f"已添加 {len(batch_sources)} 个视频" if batch_sources else "尚未添加视频")
        if paths and not source_var.get():
            source_var.set(str(batch_sources[0]))
            load_preview()

    def select_batch_file(_event=None) -> None:
        if busy["value"] or not batch_list.curselection():
            return
        save_source_selection()
        index = batch_list.curselection()[0]
        batch_list.see(index)
        source_var.set(str(batch_sources[index]))
        playback["info"] = None
        frame_var.set("0")
        load_preview()

    def clear_batch() -> None:
        if busy["value"]:
            return
        batch_sources.clear()
        batch_list.delete(0, "end")
        source_selections.clear()
        batch_count_var.set("尚未添加视频")

    def choose_output() -> None:
        path = filedialog.askdirectory(parent=window, title="选择输出目录")
        if path:
            output_var.set(path)
            output_to_source_var.set(False)

    def refresh_output_location(*_args: object) -> None:
        if output_to_source_var.get():
            output_display_var.set("")
        else:
            output_display_var.set(output_var.get() or "请选择输出位置")
        label = output_widgets.get("path")
        if label is not None:
            if output_to_source_var.get():
                label.pack_forget()
            else:
                label.pack(fill="x", padx=16, pady=(0, 4), before=output_widgets["actions"])

    for variable in (source_var, output_var, output_to_source_var):
        variable.trace_add("write", refresh_output_location)
    refresh_output_location()

    def choose_model() -> None:
        path = filedialog.askopenfilename(parent=window, title="选择本地 ONNX 修复模型", filetypes=(("ONNX 模型", "*.onnx"), ("所有文件", "*.*")))
        if path:
            model_paths[active_model_kind["value"]] = path
            model_var.set(path)

    def selected_model_kind() -> str:
        return str(active_model_kind["value"])

    def switch_model_engine(_event: object = None) -> None:
        previous_kind = selected_model_kind()
        model_paths[previous_kind] = model_var.get().strip()
        selected_label = engine_var.get()
        new_kind = next((kind for kind, label in engine_labels.items() if label == selected_label), INPAINT_MODEL_STTN)
        active_model_kind["value"] = new_kind
        if new_kind == INPAINT_MODEL_LAMA and compute_var.get() == "GPU":
            compute_var.set("CPU")
        model_var.set(model_paths[new_kind])

    def refresh_model_status(*_args: object) -> None:
        model_paths[selected_model_kind()] = model_var.get().strip()
        model_path = Path(model_var.get()).expanduser() if model_var.get().strip() else None
        if model_path and model_path.is_file():
            model_status_var.set(f"{compute_var.get()}引擎 · 就绪")
            model_status_label.configure(foreground="#17804b")
        else:
            model_status_var.set(f"●  {engine_labels[selected_model_kind()]} 模型不可用")
            model_status_label.configure(foreground="#c2413b")
        window.after_idle(lambda: update_action_state())

    def show_advanced_settings() -> None:
        settings = tk.Toplevel(window)
        settings.title("高级设置")
        settings.resizable(False, False)
        settings.transient(window.winfo_toplevel())
        settings.grab_set()
        settings.configure(background=panel_bg)
        settings.columnconfigure(1, weight=1)
        fields = [("蒙版羽化", feather_var)]
        if not image_mode:
            fields += [("画质 CRF", crf_var), ("跳过片头（秒）", known_clean_var)]
        for row, (label, variable) in enumerate(fields):
            tk.Label(settings, text=label, background=panel_bg).grid(row=row, column=0, sticky="w", padx=16, pady=8)
            ttk.Entry(settings, textvariable=variable, width=12).grid(row=row, column=1, sticky="w", padx=8, pady=8)
        row = len(fields)
        if not image_mode:
            tk.Label(settings, text="压缩速度", background=panel_bg).grid(row=row, column=0, padx=16, pady=8, sticky="w")
            ttk.Combobox(settings, textvariable=preset_var, values=("fast", "medium", "slow"), state="readonly", width=12).grid(row=row, column=1, padx=8, pady=8, sticky="w")
            row += 1
        tk.Label(settings, text="修复模型", background=panel_bg).grid(row=row, column=0, padx=16, pady=8, sticky="w")
        selector = ttk.Combobox(settings, textvariable=engine_var, values=tuple(engine_labels.values()), state="readonly", width=18)
        selector.grid(row=row, column=1, padx=8, pady=8, sticky="w")
        selector.bind("<<ComboboxSelected>>", switch_model_engine)
        row += 1
        tk.Label(settings, text="模型文件", background=panel_bg).grid(row=row, column=0, padx=16, pady=8, sticky="w")
        ttk.Entry(settings, textvariable=model_var, width=28).grid(row=row, column=1, padx=8, pady=8)
        flat_button(settings, "浏览", choose_model).grid(row=row, column=2, padx=12, pady=8)
        flat_button(settings, "完成", settings.destroy, kind="primary").grid(row=row+1, column=2, padx=12, pady=12)

    action_buttons: dict[str, object] = {}
    mode_buttons: list[object] = []

    action_buttons["open"] = flat_button(source_bar, f"选择{media_name}", choose_source, kind="primary")
    action_buttons["open"].grid(row=0, column=3, padx=10, pady=7)  # type: ignore[attr-defined]
    if not image_mode:
        action_buttons["batch_add"] = flat_button(source_bar, "批量添加", add_batch_files)
        action_buttons["batch_add"].grid(row=0, column=4, padx=(0, 10), pady=7)

    workspace = tk.Frame(window, background=app_bg)
    workspace.grid(row=2, column=0, sticky="nsew", padx=12, pady=10)
    workspace.grid_propagate(False)
    workspace.columnconfigure(0, weight=1, minsize=450)
    workspace.columnconfigure(1, minsize=310)
    workspace.rowconfigure(0, weight=1)

    preview_frame = tk.Frame(workspace, background=panel_bg, highlightbackground=border_color, highlightthickness=1)
    preview_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
    preview_frame.grid_propagate(False)
    preview_frame.columnconfigure(0, weight=1)
    preview_frame.rowconfigure(1, weight=1)

    toolbar = tk.Frame(preview_frame, background=panel_bg, height=52)
    toolbar.grid(row=0, column=0, sticky="ew")
    toolbar.grid_propagate(False)
    tk.Label(toolbar, text="选区", font=(font_family, 9, "bold"), background=panel_bg, foreground=text_secondary).pack(side="left", padx=(12, 7))
    mode_group = tk.Frame(toolbar, background="#f0f1f4")
    mode_group.pack(side="left", pady=8)
    for label, value in (("画笔", "画笔"), ("矩形", "矩形")):
        button = tk.Radiobutton(
            mode_group,
            text=label,
            variable=mode_var,
            value=value,
            indicatoron=False,
            font=(font_family, 9),
            background="#f0f1f4",
            foreground="#505663",
            activebackground="#e8e5ff",
            selectcolor="#dedaff",
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            padx=11,
            pady=5,
            cursor="hand2",
        )
        button.pack(side="left", padx=1, pady=1)
        mode_buttons.append(button)
    tk.Frame(toolbar, background=border_color, width=1, height=24).pack(side="left", padx=12)
    tk.Label(toolbar, text="笔刷", font=(font_family, 9), background=panel_bg, foreground=text_secondary).pack(side="left")
    brush_scale = tk.Scale(
        toolbar,
        variable=brush_size_var,
        from_=8,
        to=120,
        resolution=2,
        orient="horizontal",
        showvalue=False,
        length=115,
        sliderlength=15,
        background=panel_bg,
        activebackground=primary,
        troughcolor="#dfe2e8",
        highlightthickness=0,
        borderwidth=0,
        relief="flat",
    )
    brush_scale.pack(side="left", padx=(7, 4))
    tk.Label(toolbar, textvariable=brush_size_var, width=3, anchor="w", font=(font_family, 9), background=panel_bg, foreground=text_primary).pack(side="left")
    toolbar_clear_host = tk.Frame(toolbar, background=panel_bg)
    toolbar_clear_host.pack(side="right", padx=8, pady=7)

    canvas = tk.Canvas(preview_frame, background=canvas_bg, highlightthickness=0, cursor="crosshair")
    canvas.grid(row=1, column=0, sticky="nsew")
    transport = tk.Frame(preview_frame, background=canvas_bg, height=48)
    transport.grid(row=2, column=0, sticky="ew")
    transport.grid_propagate(False)
    transport.columnconfigure(4, weight=1)
    note_bar = tk.Frame(preview_frame, background=panel_bg, height=34)
    note_bar.grid(row=3, column=0, sticky="ew")
    note_bar.grid_propagate(False)
    tk.Label(note_bar, textvariable=subtitle_note, anchor="w", font=(font_family, 9), background=panel_bg, foreground=text_secondary).pack(fill="both", padx=12, pady=7)

    side_panel = tk.Frame(workspace, width=260, background=panel_bg, highlightbackground=border_color, highlightthickness=1)
    side_panel.grid(row=0, column=1, sticky="nsew")
    side_panel.grid_propagate(False)

    # Keep the compact right rail usable at the minimum window size.  The
    # workbench content can grow vertically as output settings are shown,
    # while the rail itself remains fixed beside the preview canvas.
    side_view = side_panel
    side_canvas = tk.Canvas(side_view, background=panel_bg, highlightthickness=0, borderwidth=0)
    side_scrollbar = ttk.Scrollbar(side_view, orient="vertical", command=side_canvas.yview)
    side_canvas.configure(yscrollcommand=side_scrollbar.set)
    side_canvas.grid(row=0, column=0, sticky="nsew")
    side_scrollbar.grid(row=0, column=1, sticky="ns")
    side_view.rowconfigure(0, weight=1)
    side_view.columnconfigure(0, weight=1)
    side_content = tk.Frame(side_canvas, background=panel_bg)
    side_window = side_canvas.create_window((0, 0), window=side_content, anchor="nw")

    def update_side_scroll_region(_event: object = None) -> None:
        side_canvas.configure(scrollregion=side_canvas.bbox("all"))

    def resize_side_content(event: object) -> None:
        side_canvas.itemconfigure(side_window, width=max(1, int(event.width)))

    side_content.bind("<Configure>", update_side_scroll_region)
    side_canvas.bind("<Configure>", resize_side_content)

    def scroll_side(event: object) -> str:
        delta = int(getattr(event, "delta", 0))
        if delta:
            side_canvas.yview_scroll(-1 if delta > 0 else 1, "units")
        return "break"

    side_view.bind("<Enter>", lambda _event: side_view.bind_all("<MouseWheel>", scroll_side))
    side_view.bind("<Leave>", lambda _event: side_view.unbind_all("<MouseWheel>"))
    side_canvas.bind("<Enter>", lambda _event: side_view.bind_all("<MouseWheel>", scroll_side))
    side_canvas.bind("<Leave>", lambda _event: side_view.unbind_all("<MouseWheel>"))
    side_panel = side_content

    batch_host = tk.Frame(side_panel, background=panel_bg)
    if not image_mode:
        batch_host.pack(fill="x", padx=16, pady=(8, 0))
    batch_header = tk.Frame(batch_host, background=panel_bg)
    batch_header.pack(fill="x")
    tk.Label(batch_header, text="批量队列", background=panel_bg, foreground=text_secondary, font=(font_family, 8)).pack(side="left")
    tk.Label(batch_header, textvariable=batch_count_var, background=panel_bg, foreground=text_secondary, font=(font_family, 8)).pack(side="right")
    tk.Label(batch_host, text="点击视频可单独设置选区", background=panel_bg, foreground=text_secondary, font=(font_family, 8)).pack(anchor="w")
    batch_list_host = tk.Frame(batch_host, background=panel_bg)
    batch_list_host.pack(fill="x", pady=(3, 0))
    batch_list = tk.Listbox(batch_list_host, height=8, exportselection=False, font=(font_family, 9), activestyle="none")
    batch_scrollbar = ttk.Scrollbar(batch_list_host, orient="vertical", command=batch_list.yview)
    batch_list.configure(yscrollcommand=batch_scrollbar.set)
    batch_list.pack(side="left", fill="both", expand=True)
    batch_scrollbar.pack(side="right", fill="y")
    batch_xscrollbar = ttk.Scrollbar(batch_host, orient="horizontal", command=batch_list.xview)
    batch_list.configure(xscrollcommand=batch_xscrollbar.set)
    batch_xscrollbar.pack(fill="x")

    def scroll_batch(event: object) -> str:
        delta = int(getattr(event, "delta", 0))
        if delta:
            batch_list.yview_scroll(-1 if delta > 0 else 1, "units")
        return "break"

    # Handle the wheel before the side panel's canvas binding so the queue
    # itself remains easy to browse when it contains many videos.
    batch_list.bind("<MouseWheel>", scroll_batch)
    batch_scrollbar.bind("<MouseWheel>", scroll_batch)
    batch_list.bind("<<ListboxSelect>>", select_batch_file)
    action_buttons["batch_clear"] = flat_button(batch_host, "清空队列", clear_batch)
    action_buttons["batch_clear"].pack(anchor="e")

    tk.Label(side_panel, text="1  标记水印", font=(font_family, 11, "bold"), background=panel_bg, foreground=text_primary).pack(anchor="w", padx=16, pady=(10, 2))
    selection_status_label = tk.Label(side_panel, textvariable=selection_status_var, font=(font_family, 9), background=panel_bg, foreground=text_secondary)
    selection_status_label.pack(anchor="w", padx=16, pady=(0, 5))
    region_time_host = tk.Frame(side_panel, background=panel_bg)
    if not image_mode:
        region_add_row = tk.Frame(region_time_host, background=panel_bg)
        region_add_row.pack(fill="x", pady=(0, 4))
        action_buttons["region_add_ai"] = flat_button(region_add_row, "画修复区域", lambda: add_region("AI 修复"))
        action_buttons["region_add_ai"].pack(side="left")
        action_buttons["region_add_black"] = flat_button(region_add_row, "画黑色遮罩", lambda: add_region("纯黑遮罩"), kind="dark")
        action_buttons["region_add_black"].pack(side="right")
        tk.Label(region_time_host, textvariable=drawing_hint_var, background=panel_bg,
                 foreground=primary, font=(font_family, 9, "bold")).pack(anchor="w")
        tk.Label(region_time_host, text="上方切换绘制类型；下方选择已有矩形进行修改", background=panel_bg,
                 foreground=text_secondary, font=(font_family, 8)).pack(anchor="w")
    region_list = tk.Listbox(region_time_host, height=4, exportselection=False, font=(font_family, 9))
    region_list.pack(fill="x", pady=(0, 4))
    region_edit_widgets = []
    region_kind_selector = None
    if not image_mode:
        tk.Label(region_time_host, textvariable=region_editor_label, background=panel_bg, foreground=text_secondary, font=(font_family, 8)).pack(anchor="w")
        region_kind_selector = ttk.Combobox(region_time_host, textvariable=region_kind_var,
            values=("AI 修复", "纯黑遮罩"), state="readonly")
        region_kind_selector.pack(fill="x", pady=(0, 4))
        tk.Label(region_time_host, text="遮罩编辑时半透明；预览 / 导出为纯黑", background=panel_bg, foreground=text_secondary, font=(font_family, 8)).pack(anchor="w")
        tk.Label(region_time_host, text="当前矩形时间（秒）", background=panel_bg, foreground=text_secondary, font=(font_family, 8)).pack(anchor="w")
        region_time_row = tk.Frame(region_time_host, background=panel_bg)
        region_time_row.pack(fill="x")
        tk.Label(region_time_row, text="开始", background=panel_bg, foreground=text_secondary).pack(side="left")
        start_entry = ttk.Entry(region_time_row, textvariable=region_start_var, width=7)
        start_entry.pack(side="left", padx=(3, 8))
        tk.Label(region_time_row, text="结束", background=panel_bg, foreground=text_secondary).pack(side="left")
        end_entry = ttk.Entry(region_time_row, textvariable=region_end_var, width=7)
        end_entry.pack(side="left", padx=(3, 0))
        region_edit_widgets.extend((start_entry, end_entry))
        tk.Label(region_time_host, text="结束留空 = 到片尾；范围包含开始、不含结束", background=panel_bg, foreground=text_secondary, font=(font_family, 8)).pack(anchor="w")
    region_time_host.pack(fill="x", padx=16, pady=(0, 5))

    def refresh_region_list(selected=None) -> None:
        region_list.delete(0, "end")
        for index, (_rect, start, end, *kind) in enumerate(canvas_image["regions"]):
            note = "" if image_mode else f"  {start:g}–{end if end is not None else '片尾'} 秒"
            label = "遮罩" if kind == ["black"] else "修复"
            region_list.insert("end", f"{label} {index + 1}{note}")
        if selected is not None and selected < region_list.size():
            region_list.selection_set(selected)
            region_list.see(selected)
        region_editor_label.set(f"已选矩形 {selected + 1}：仅修改此框" if region_list.curselection() else "下一个矩形的设置")

    def read_region_times():
        if image_mode:
            return 0.0, None
        start = float(region_start_var.get().strip() or 0)
        end = float(region_end_var.get()) if region_end_var.get().strip() else None
        if not math.isfinite(start) or start < 0 or (end is not None and (not math.isfinite(end) or end <= start)):
            raise ValueError("开始时间须为非负秒数，结束须大于开始，或留空到片尾。")
        return start, end

    def select_region(_event=None) -> None:
        if region_list.curselection():
            index = region_list.curselection()[0]
            _rect, start, end, *kind = canvas_image["regions"][index]
            region_editor_label.set(f"已选矩形 {index + 1}：仅修改此框")
            region_start_var.set(f"{start:g}")
            region_end_var.set("" if end is None else f"{end:g}")
            region_kind_var.set("纯黑遮罩" if kind == ["black"] else "AI 修复")
            redraw_selection_overlays()

    def region_row(rectangle, start, end, kind=None):
        kind = region_kind_var.get() if kind is None else kind
        return (rectangle, start, end, "black") if not image_mode and kind == "纯黑遮罩" else (rectangle, start, end)

    def selection_requires_model() -> bool:
        regions = canvas_image.get("regions", [])
        return image_mode or not regions or bool(_split_selection_regions(regions)[0])

    def update_region_time() -> bool:
        if busy["value"]:
            return False
        try:
            start, end = read_region_times()
            if region_list.curselection():
                index = region_list.curselection()[0]
                old_row = canvas_image["regions"][index]
                new_row = region_row(old_row[0], start, end)
                if new_row != old_row:
                    canvas_image["regions"][index] = new_row
                    invalidate_selection()
                refresh_region_list(index)
                redraw_selection_overlays()
            else:
                drawing_kind_var.set(region_kind_var.get())
                drawing_hint_var.set(f"当前绘制：{drawing_kind_var.get()}（可连续画框）")
                update_action_state()
            return True
        except ValueError as exc:
            messagebox.showerror("时间无效", str(exc), parent=window)
            return False

    def delete_region() -> None:
        if busy["value"] or not region_list.curselection():
            return
        index = region_list.curselection()[0]
        del canvas_image["regions"][index]
        refresh_region_list(min(index, len(canvas_image["regions"]) - 1) if canvas_image["regions"] else None)
        select_region()
        invalidate_selection()
        redraw_selection_overlays()

    def add_region(kind: str) -> None:
        if busy["value"] or mode_var.get() != "矩形":
            return
        # Commit edits to the selected rectangle before choosing the NEW type.
        # Otherwise starting the next drag changes the previous rectangle too.
        if region_list.curselection() and not update_region_time():
            return
        region_list.selection_clear(0, "end")
        region_editor_label.set("下一个矩形的设置")
        drawing_kind_var.set(kind)
        drawing_hint_var.set(f"当前绘制：{kind}（可连续画框）")
        region_kind_var.set(kind)
        region_start_var.set("0")
        region_end_var.set("")
        canvas_image["rectangle"] = None
        canvas_image["drag_start"] = None
        stop_playback()
        invalidate_selection(f"已切换为连续绘制{kind}；请在画面上拖动，可连续画多个框")
        redraw_selection_overlays()

    region_list.bind("<<ListboxSelect>>", select_region)
    if region_kind_selector is not None:
        region_kind_selector.bind("<<ComboboxSelected>>", lambda _event: update_region_time())
    region_actions = tk.Frame(region_time_host, background=panel_bg)
    region_actions.pack(fill="x", pady=(4, 0))
    if not image_mode:
        action_buttons["region_time"] = flat_button(region_actions, "应用设置", update_region_time)
        action_buttons["region_time"].pack(side="left")
    action_buttons["region_delete"] = flat_button(region_actions, "删除矩形", delete_region)
    action_buttons["region_delete"].pack(side="right")
    confirm_button_host = tk.Frame(side_panel, background=panel_bg)
    confirm_button_host.pack(fill="x", padx=16)
    reuse_mask_checkbutton = tk.Checkbutton(
        side_panel,
        text="同画幅复用选区",
        variable=reuse_fixed_mask_var,
        background=panel_bg,
        activebackground=panel_bg,
        foreground=text_secondary,
        selectcolor=panel_bg,
        font=(font_family, 8),
        anchor="w",
    )
    reuse_mask_checkbutton.pack(fill="x", padx=13, pady=(2, 0))

    tk.Frame(side_panel, background=border_color, height=1).pack(fill="x", padx=16, pady=7)
    tk.Label(side_panel, text="2  预览", font=(font_family, 11, "bold"), background=panel_bg, foreground=text_primary).pack(anchor="w", padx=16, pady=(0, 6))
    engine_row = tk.Frame(side_panel, background=panel_bg)
    engine_row.pack(fill="x", padx=16, pady=(0, 8))
    tk.Label(engine_row, text="AI 引擎", font=(font_family, 9), background=panel_bg, foreground=text_secondary).pack(side="left")
    compute_selector = ttk.Combobox(engine_row, textvariable=compute_var, values=tuple(ENGINE_CHOICES), state="readonly", width=10)
    compute_selector.pack(side="right")
    preview_button_host = tk.Frame(side_panel, background=panel_bg)
    preview_button_host.pack(fill="x", padx=16)

    tk.Frame(side_panel, background=border_color, height=1).pack(fill="x", padx=16, pady=7)
    tk.Label(side_panel, text="3  保存", font=(font_family, 11, "bold"), background=panel_bg, foreground=text_primary).pack(anchor="w", padx=16, pady=(0, 6))
    codec_selector = None
    if not image_mode:
        codec_row = tk.Frame(side_panel, background=panel_bg)
        codec_row.pack(fill="x", padx=16, pady=(0, 6))
        tk.Label(codec_row, text="视频编码", font=(font_family, 9), background=panel_bg, foreground=text_secondary).pack(side="left")
        codec_selector = ttk.Combobox(codec_row, textvariable=codec_var, values=("H.264", "H.265"), state="readonly", width=10)
        codec_selector.pack(side="right")
    output_check = tk.Checkbutton(side_panel, text="保存到原文件夹", variable=output_to_source_var, background=panel_bg, font=(font_family, 9))
    output_check.pack(anchor="w", padx=13, pady=(0, 4))
    output_path_label = tk.Label(side_panel, textvariable=output_display_var, font=(font_family, 8), background="#f7f8fa", foreground="#656c79", anchor="w", justify="left", wraplength=240, padx=7)
    output_actions = tk.Frame(side_panel, background=panel_bg)
    output_actions.pack(fill="x", padx=16)
    output_widgets.update(path=output_path_label, actions=output_actions)
    action_buttons["output"] = flat_button(output_actions, "选择目录", choose_output)
    action_buttons["output"].pack(side="left")  # type: ignore[attr-defined]
    action_buttons["settings"] = flat_button(output_actions, "高级设置", show_advanced_settings)
    action_buttons["settings"].pack(side="right")  # type: ignore[attr-defined]
    export_button_host = tk.Frame(side_panel, background=panel_bg)
    export_button_host.pack(fill="x", padx=16, pady=(6, 0))
    status = tk.StringVar(value="等待选择水印")
    tk.Label(side_panel, textvariable=status, font=(font_family, 8), background=panel_bg, foreground=text_secondary, anchor="w", wraplength=224).pack(side="bottom", fill="x", padx=16, pady=(2, 5))
    progress = ttk.Progressbar(side_panel, maximum=100, style="Watermark.Horizontal.TProgressbar")
    progress.pack(side="bottom", fill="x", padx=16, pady=(0, 2))

    timeline_var = tk.DoubleVar(value=0.0)
    playback_time_var = tk.StringVar(value="00:00 / 00:00")
    playback_events: Queue[Tuple[str, object]] = Queue(maxsize=3)
    playback = {
        "closed": False,
        "current_frame": 0,
        "generation": 0,
        "info": None,
        "playing": False,
        "process": None,
        "source": None,
        "stop_event": None,
        "total_frames": 1,
    }

    refresh_model_status()
    model_var.trace_add("write", refresh_model_status)
    compute_var.trace_add("write", refresh_model_status)

    def selection_is_valid() -> bool:
        if not canvas_image["source_size"]:
            return False
        if mode_var.get() == "矩形":
            rectangle = canvas_image.get("rectangle")
            return bool(canvas_image.get("regions") or (rectangle and rectangle[2] > rectangle[0] and rectangle[3] > rectangle[1]))
        painted = canvas_image.get("paint_mask")
        if painted is None:
            return False
        return bool(np.any(np.asarray(painted, dtype=np.uint8) >= 16)) if np is not None else False

    def update_action_state() -> None:
        confirmed = canvas_image.get("confirmed_mask") is not None
        valid = selection_is_valid()
        selected_path = Path(model_var.get()).expanduser() if model_var.get().strip() else None
        model_ready = not selection_requires_model() or bool(selected_path and selected_path.is_file())
        confirm_button = action_buttons.get("confirm")
        preview_button = action_buttons.get("preview")
        start_button = action_buttons.get("start")
        if confirm_button is not None:
            confirm_button.configure(state="disabled" if busy["value"] or not valid else "normal")  # type: ignore[attr-defined]
        if preview_button is not None:
            preview_button.configure(state="normal" if confirmed and model_ready and not busy["value"] else "disabled")  # type: ignore[attr-defined]
        if start_button is not None:
            running = bool(busy["value"])
            stopping = running and cancel_event.is_set()
            start_button.configure(
                text="正在停止…" if stopping else "停止处理" if running else "开始处理",
                state="disabled" if stopping or (not running and not (confirmed and model_ready)) else "normal",
                background="#fff1f1" if running else primary,
                foreground="#c43d3d" if running else "#ffffff",
                activebackground="#ffe4e4" if running else primary_hover,
                activeforeground="#c43d3d" if running else "#ffffff",
            )  # type: ignore[attr-defined]
        for button in mode_buttons:
            button.configure(state="disabled" if confirmed else "normal")  # type: ignore[attr-defined]
        reuse_mask_checkbutton.configure(state="disabled" if busy["value"] else "normal")
        compute_selector.configure(state="disabled" if busy["value"] else "readonly", values=("自动", "CPU") if selected_model_kind() == INPAINT_MODEL_LAMA else tuple(ENGINE_CHOICES))
        if codec_selector is not None:
            codec_selector.configure(state="disabled" if busy["value"] else "readonly")
        output_check.configure(state="disabled" if busy["value"] else "normal")
        for key in ("open", "batch_add", "batch_clear", "region_time", "region_delete", "output", "settings", "load", "clear"):
            if key in action_buttons:
                action_buttons[key].configure(state="disabled" if busy["value"] else "normal")
        for key in ("region_add_ai", "region_add_black"):
            if key in action_buttons:
                active_kind = "纯黑遮罩" if key == "region_add_black" else "AI 修复"
                action_buttons[key].configure(state="disabled" if busy["value"] or mode_var.get() != "矩形" else "normal",
                    relief="sunken" if drawing_kind_var.get() == active_kind else "flat")
        for widget in region_edit_widgets:
            widget.configure(state="disabled" if busy["value"] else "normal")
        if region_kind_selector is not None:
            region_kind_selector.configure(state="disabled" if busy["value"] else "readonly")
        batch_list.configure(state="disabled" if busy["value"] else "normal")
        region_list.configure(state="disabled" if busy["value"] else "normal")
        selection_note = "已确认，可预览修复" if confirmed else ("已标记，请确认选区" if valid else "尚未选择")
        if not image_mode and canvas_image["regions"]:
            ai_regions, black_regions = _split_selection_regions(canvas_image["regions"])
            selection_note = f"{'已确认' if confirmed else '待确认'}：修复 {len(ai_regions)} 个 / 遮罩 {len(black_regions)} 个"
        selection_status_var.set(selection_note)
        selection_status_label.configure(foreground="#17804b" if confirmed else text_secondary)
        transport_state = "normal" if not image_mode and playback.get("info") is not None and not busy["value"] else "disabled"
        for key in ("previous", "play", "next", "timeline"):
            button = action_buttons.get(key)
            if button is not None:
                button.configure(state=transport_state)  # type: ignore[attr-defined]

    def invalidate_selection(message: str = "选区已变更，请点击“确认选区”") -> None:
        canvas_image["show_overlay"] = True
        canvas_image["confirmed_mask"] = None
        canvas_image["selection_source"] = None
        source_selections.pop(str(Path(source_var.get()).expanduser().resolve()), None)
        subtitle_note.set(message)
        update_action_state()

    def source_point(event: object) -> Tuple[int, int]:
        scale = max(float(canvas_image["display_scale"]), 1e-6)
        width, height = canvas_image["source_size"]
        offset_x, offset_y = canvas_image.get("display_offset", (0, 0))
        x = max(0, min(width - 1, int((event.x - offset_x) / scale)))
        y = max(0, min(height - 1, int((event.y - offset_y) / scale)))
        return x, y

    def point_is_on_video(event: object) -> bool:
        offset_x, offset_y = canvas_image.get("display_offset", (0, 0))
        display_width, display_height = canvas_image.get("display_size", (0, 0))
        return offset_x <= event.x < offset_x + display_width and offset_y <= event.y < offset_y + display_height

    def set_rectangle_from_canvas(event: object) -> None:
        if not canvas_image["source_size"]:
            return
        start = canvas_image.get("drag_start")
        if start is None:
            canvas_image["drag_start"] = source_point(event)
            return
        x0, y0 = start
        x1, y1 = source_point(event)
        x_start, x_end = sorted((x0, x1))
        y_start, y_end = sorted((y0, y1))
        if x_end <= x_start or y_end <= y_start:
            return
        canvas_image["rectangle"] = (x_start, y_start, x_end + 1, y_end + 1)
        redraw_selection_overlays()
        invalidate_selection()

    def begin_canvas_action(event: object) -> None:
        if busy["value"] or not all(canvas_image["source_size"]) or not point_is_on_video(event):
            return
        if mode_var.get() == "矩形" and not update_region_time():
            return
        canvas_image["show_overlay"] = True
        stop_playback()
        if canvas_image.get("confirmed_mask") is not None:
            if mode_var.get() != "矩形":
                return
            invalidate_selection()
        if mode_var.get() == "矩形":
            canvas_image["drag_start"] = source_point(event)
            canvas_image["rectangle"] = None
            redraw_selection_overlays()
            return
        if ImageDraw is None:
            return
        try:
            brush = max(1, int(brush_size_var.get()))
        except ValueError:
            brush = 32
        if canvas_image.get("paint_mask") is None:
            canvas_image["paint_mask"] = Image.new("L", canvas_image["source_size"], 0)
        canvas_image["rectangle"] = None
        canvas.delete("selection")
        point = source_point(event)
        canvas_image["paint_last"] = point
        ImageDraw.Draw(canvas_image["paint_mask"]).ellipse((point[0] - brush // 2, point[1] - brush // 2, point[0] + brush // 2, point[1] + brush // 2), fill=255)
        redraw_selection_overlays()
        invalidate_selection()

    def draw_canvas_action(event: object) -> None:
        if busy["value"] or not all(canvas_image["source_size"]) or canvas_image.get("confirmed_mask") is not None:
            return
        if mode_var.get() == "矩形":
            set_rectangle_from_canvas(event)
            return
        if ImageDraw is None or canvas_image.get("paint_mask") is None or canvas_image.get("paint_last") is None:
            return
        try:
            brush = max(1, int(brush_size_var.get()))
        except ValueError:
            brush = 32
        point = source_point(event)
        previous = canvas_image.get("paint_last", point)
        ImageDraw.Draw(canvas_image["paint_mask"]).line((previous, point), fill=255, width=brush, joint="curve")
        ImageDraw.Draw(canvas_image["paint_mask"]).ellipse((point[0] - brush // 2, point[1] - brush // 2, point[0] + brush // 2, point[1] + brush // 2), fill=255)
        canvas_image["paint_last"] = point
        redraw_selection_overlays()

    def finish_drag(event: object) -> None:
        if busy["value"]:
            return
        painted = canvas_image.get("paint_last") is not None
        if mode_var.get() == "矩形" and canvas_image.get("rectangle") is not None:
            rectangle = canvas_image["rectangle"]
            try:
                start, end = read_region_times()
                canvas_image["regions"].append(region_row(rectangle, start, end, drawing_kind_var.get()))
                refresh_region_list(len(canvas_image["regions"]) - 1)
                canvas_image["rectangle"] = None
                select_region()
                redraw_selection_overlays()
                invalidate_selection()
            except ValueError:
                subtitle_note.set("矩形时间无效：开始必须≥0，结束须大于开始")
        canvas_image["drag_start"] = None
        canvas_image["paint_last"] = None
        if mode_var.get() == "画笔" and painted:
            invalidate_selection()

    canvas.bind("<ButtonPress-1>", begin_canvas_action)
    canvas.bind("<B1-Motion>", draw_canvas_action)
    canvas.bind("<ButtonRelease-1>", finish_drag)

    def clear_mask(preserve_template: bool = False) -> None:
        stop_playback()
        canvas_image["show_overlay"] = True
        canvas_image["paint_mask"] = None
        canvas_image["rectangle"] = None
        canvas_image["regions"] = []
        region_start_var.set("0")
        region_end_var.set("")
        region_kind_var.set(drawing_kind_var.get())
        canvas_image["confirmed_mask"] = None
        if not preserve_template:
            canvas_image["mask_template"] = None
            canvas_image["mask_template_size"] = None
            canvas_image["region_template"] = []
            source_selections.pop(str(Path(source_var.get()).expanduser().resolve()), None)
        canvas_image["selection_source"] = None
        canvas_image["drag_start"] = None
        canvas.delete("paint")
        canvas.delete("selection")
        refresh_region_list()
        subtitle_note.set("选区已清除；请重新涂抹水印或框选区域")
        update_action_state()

    def apply_fixed_mask_template(source: Path, info: VideoInfo) -> bool:
        template = canvas_image.get("mask_template")
        template_size = canvas_image.get("mask_template_size")
        saved = source_selections.get(str(source.resolve()))
        template_regions = tuple(canvas_image.get("region_template", []))
        clear_mask(preserve_template=True)
        if saved is not None:
            template, template_regions = saved
            template_size = template.size
        if (
            (not reuse_fixed_mask_var.get() and saved is None)
            or template is None
            or not template_size
        ):
            return False
        source_aspect = info.width / max(info.height, 1)
        template_aspect = template_size[0] / max(template_size[1], 1)
        if abs(source_aspect - template_aspect) > 0.01:
            return False
        reused, regions = _scale_watermark_selection(template.convert("L"), template_regions, (info.width, info.height))
        # Set the mode before restoring the selection; the mode trace clears drafts.
        mode_var.set("矩形" if regions else "画笔")
        canvas_image["regions"] = list(regions or ())
        canvas_image["paint_mask"] = None if regions else reused.copy()
        canvas_image["confirmed_mask"] = reused.copy()
        canvas_image["selection_source"] = str(source.resolve())
        canvas_image["overlay_needs_redraw"] = True
        refresh_region_list(0 if regions else None)
        select_region()
        update_action_state()
        return True

    action_buttons["clear"] = flat_button(toolbar_clear_host, "清除", clear_mask)
    action_buttons["clear"].pack(side="left", padx=3)  # type: ignore[attr-defined]

    def format_clock(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def total_frames_for(info: VideoInfo) -> int:
        return _total_video_frames(info)

    def set_playback_position(frame_index: int) -> None:
        info = playback.get("info")
        total_frames = max(1, int(playback.get("total_frames") or 1))
        frame_index = max(0, min(total_frames - 1, int(frame_index)))
        playback["current_frame"] = frame_index
        frame_var.set(str(frame_index))
        timeline_var.set(float(frame_index))
        if isinstance(info, VideoInfo):
            current_seconds = frame_index / max(info.fps, 1.0)
            duration = info.duration if info.duration else total_frames / max(info.fps, 1.0)
            playback_time_var.set(f"{format_clock(current_seconds)} / {format_clock(duration)}")

    def render_canvas_frame(image: "Image.Image", source_size: Tuple[int, int], clear_overlays: bool = False) -> None:
        canvas.update_idletasks()
        source_width, source_height = source_size
        available_width = max(100, canvas.winfo_width())
        available_height = max(100, canvas.winfo_height())
        scale = min(available_width / source_width, available_height / source_height, 1.0)
        display_size = (max(1, int(source_width * scale)), max(1, int(source_height * scale)))
        offset_x = max(0, int((available_width - display_size[0]) / 2))
        offset_y = max(0, int((available_height - display_size[1]) / 2))
        shown = image if image.size == display_size else image.resize(display_size, Image.Resampling.BILINEAR)
        canvas_image["source_size"] = source_size
        canvas_image["display_scale"] = scale
        canvas_image["display_offset"] = (offset_x, offset_y)
        canvas_image["display_size"] = display_size
        canvas_image["current_image"] = image.copy()
        canvas_image["value"] = ImageTk.PhotoImage(shown, master=canvas)
        if clear_overlays:
            canvas.delete("paint")
            canvas.delete("selection")
        canvas.delete("frame")
        frame_item = canvas.create_image(offset_x, offset_y, image=canvas_image["value"], anchor="nw", tags="frame")
        canvas.tag_lower(frame_item)

    def redraw_selection_overlays() -> None:
        """Show the actual mask with constant translucency, including while drawing."""
        canvas.delete("paint")
        canvas.delete("selection")
        canvas_image["black_overlay_value"] = None
        if not canvas_image.get("show_overlay", True):
            return
        scale = float(canvas_image.get("display_scale") or 1.0)
        offset_x, offset_y = canvas_image.get("display_offset", (0, 0))
        display_width, display_height = canvas_image.get("display_size", (0, 0))
        painted = canvas_image.get("paint_mask")
        if painted is not None and display_width > 0 and display_height > 0:
            shown_mask = painted.resize((display_width, display_height), Image.Resampling.BILINEAR)
            overlay = Image.new("RGBA", (display_width, display_height), (98, 84, 231, 0))
            alpha = shown_mask.point(lambda value: int(value * 0.35))
            overlay.putalpha(alpha)
            canvas_image["overlay_value"] = ImageTk.PhotoImage(overlay, master=canvas)
            canvas.create_image(offset_x, offset_y, image=canvas_image["overlay_value"], anchor="nw", tags="paint")
        rows = canvas_image.get("regions", [])
        rectangles = [item[0] for item in rows]
        black_flags = [len(item) == 4 and item[3] == "black" for item in rows]
        rectangle = canvas_image.get("rectangle")
        if rectangle:
            rectangles.append(rectangle)
            black_flags.append(drawing_kind_var.get() == "纯黑遮罩")
        if any(black_flags) and display_width > 0 and display_height > 0:
            # This translucent overlay is an editing aid only. Export uses
            # the original source-coordinate regions with opaque black fill.
            overlay = Image.new("RGBA", (display_width, display_height))
            overlay_draw = ImageDraw.Draw(overlay)
            for rect, is_black in zip(rectangles, black_flags):
                if is_black:
                    left, top, right, bottom = (round(value * scale) for value in rect)
                    overlay_draw.rectangle((left, top, max(left, right - 1), max(top, bottom - 1)), fill=(0, 0, 0, 100))
            canvas_image["black_overlay_value"] = ImageTk.PhotoImage(overlay, master=canvas)
            canvas.create_image(offset_x, offset_y, image=canvas_image["black_overlay_value"], anchor="nw", tags="paint")
        for index, (x_start, y_start, x_end, y_end) in enumerate(rectangles):
            is_black = black_flags[index]
            selected = region_list.curselection() == (index,) or index == len(rows)
            color = "#ffca52" if selected else "#39e5ff" if is_black else "#b8ffcf"
            left, top = offset_x + x_start * scale, offset_y + y_start * scale
            right, bottom = offset_x + x_end * scale, offset_y + y_end * scale
            if is_black:
                canvas.create_rectangle(left, top, right, bottom, outline="#17242b", width=5, tags="selection")
            canvas.create_rectangle(
                left, top, right, bottom,
                outline=color,
                fill="",
                width=2,
                tags="selection",
            )
            if is_black:
                for x, y in ((left, top), (right, top), (left, bottom), (right, bottom)):
                    canvas.create_rectangle(x-3, y-3, x+3, y+3, fill=color, outline="#17242b", tags="selection")
            label = f"遮罩 {index + 1}" if is_black else str(index + 1)
            if is_black and selected:
                label += f" · {x_end - x_start}×{y_end - y_start} 像素"
            canvas.create_text(left + 6, top + 6, text=label, anchor="nw", fill=color, tags="selection")
        canvas.tag_raise("paint")
        canvas.tag_raise("selection")

    canvas_resize_job = {"value": None}

    def schedule_canvas_resize(_event: object = None) -> None:
        if canvas_image.get("current_image") is None:
            return
        pending = canvas_resize_job.get("value")
        if pending is not None:
            try:
                canvas.after_cancel(pending)
            except tk.TclError:
                pass
        canvas_resize_job["value"] = canvas.after_idle(resize_canvas)

    def resize_canvas() -> None:
        canvas_resize_job["value"] = None
        image = canvas_image.get("current_image")
        source_size = canvas_image.get("source_size")
        if image is None or not source_size or canvas.winfo_width() < 2 or canvas.winfo_height() < 2:
            return
        old_display_size = canvas_image.get("display_size")
        available_width = max(100, canvas.winfo_width())
        available_height = max(100, canvas.winfo_height())
        scale = min(available_width / source_size[0], available_height / source_size[1], 1.0)
        new_display_size = (max(1, int(source_size[0] * scale)), max(1, int(source_size[1] * scale)))
        if new_display_size == old_display_size:
            return
        render_canvas_frame(image, source_size, clear_overlays=True)
        redraw_selection_overlays()

    canvas.bind("<Configure>", schedule_canvas_resize, add="+")

    def stop_playback() -> None:
        playback["generation"] = int(playback["generation"]) + 1
        playback["playing"] = False
        stop_event = playback.get("stop_event")
        if isinstance(stop_event, threading.Event):
            stop_event.set()
        process = playback.get("process")
        if isinstance(process, subprocess.Popen) and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
        playback["process"] = None
        playback["stop_event"] = None
        play_button = action_buttons.get("play")
        if play_button is not None:
            play_button.configure(text="播放")  # type: ignore[attr-defined]

    def ensure_video_info(source: Path) -> VideoInfo:
        resolved = str(source.resolve())
        info = playback.get("info")
        if playback.get("source") == resolved and isinstance(info, VideoInfo):
            return info
        if image_mode:
            image = load_still_image(source)
            info = VideoInfo(image.width, image.height, 1, "1", 1, 0, image.mode, ())
        else:
            info = probe_video(ffprobe, source)
        if not info:
            raise TranscodeError("无法读取视频信息。")
        playback["source"] = resolved
        playback["info"] = info
        playback["total_frames"] = total_frames_for(info)
        timeline = action_buttons.get("timeline")
        if timeline is not None:
            timeline.configure(from_=0, to=max(0, int(playback["total_frames"]) - 1))  # type: ignore[attr-defined]
        update_action_state()
        return info

    def show_source_frame(frame_index: int, reset_selection: bool) -> None:
        source = Path(source_var.get()).expanduser()
        if not source.is_file():
            raise TranscodeError(f"请选择有效的{media_name}文件。")
        stop_playback()
        previous_source = canvas_image.get("loaded_source")
        info = ensure_video_info(source)
        total_frames = max(1, int(playback["total_frames"]))
        frame_index = max(0, min(total_frames - 1, int(frame_index)))
        if previous_source != str(source.resolve()):
            reset_selection = True
        image = load_still_image(source) if image_mode else extract_video_frame(source, ffmpeg, info, frame_index)
        reused_template = False
        if reset_selection:
            canvas_image["show_overlay"] = True
            reused_template = apply_fixed_mask_template(source, info)
        canvas_image["loaded_source"] = str(source.resolve())
        render_canvas_frame(image, image.size, clear_overlays=reset_selection)
        canvas_image["overlay_needs_redraw"] = False
        redraw_selection_overlays()
        set_playback_position(frame_index)
        source_meta_var.set(f"{image.width}×{image.height}" + ("" if image_mode else f" · {format_clock(info.duration or 0)}"))
        model_path = Path(model_var.get()).expanduser() if model_var.get().strip() else None
        model_hint = engine_labels[selected_model_kind()] if model_path and model_path.is_file() else "所选模型不可用"
        if reused_template:
            subtitle_note.set("已沿用固定水印选区；可直接预览或开始处理")
        elif reset_selection:
            subtitle_note.set(f"原始尺寸 {image.width}×{image.height}；{model_hint}；请涂抹水印或框选区域")
        elif canvas_image.get("confirmed_mask") is not None:
            subtitle_note.set(f"已暂停在第 {frame_index} 帧；已确认的固定蒙版保持不变")
        else:
            subtitle_note.set(f"已暂停在第 {frame_index} 帧；可以继续调整选区")
        update_action_state()

    def load_preview() -> None:
        try:
            requested_frame = max(0, int(frame_var.get()))
            # Many music videos begin with a black lead-in. Show a useful frame
            # immediately while keeping the timeline available for frame 0.
            source = Path(source_var.get()).expanduser()
            info = ensure_video_info(source)
            if requested_frame == 0 and info.duration and info.duration > 2:
                try:
                    clean_seconds = max(0.0, float(known_clean_var.get()))
                except ValueError:
                    clean_seconds = DEFAULT_CLEAN_PREFIX_SECONDS
                useful_seconds = min(
                    max(0.0, (info.duration or 0.0) - 1.0),
                    max(1.0, clean_seconds + 1.0),
                )
                requested_frame = min(
                    max(0, int(playback["total_frames"]) - 1),
                    int(round(info.fps * useful_seconds)),
                )
            source_changed = canvas_image.get("loaded_source") != str(source.resolve())
            # The toolbar button is also used to restore the original frame
            # after an AI preview.  Keep a confirmed mask when the source did
            # not change; selecting a new source still clears the old mask.
            show_source_frame(requested_frame, reset_selection=source_changed)
            if not source_changed:
                canvas_image["show_overlay"] = True
                redraw_selection_overlays()
                subtitle_note.set("已恢复原始帧；已确认的固定蒙版保持不变")
        except (ValueError, TranscodeError, OSError) as exc:
            messagebox.showerror("预览失败", str(exc), parent=window)

    def enqueue_playback_event(kind: str, payload: object) -> None:
        try:
            playback_events.put_nowait((kind, payload))
        except Full:
            try:
                playback_events.get_nowait()
            except Empty:
                pass
            try:
                playback_events.put_nowait((kind, payload))
            except Full:
                pass

    def playback_worker(source: Path, info: VideoInfo, start_frame: int, display_size: Tuple[int, int], generation: int, stop_event: threading.Event) -> None:
        display_width, display_height = display_size
        command = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-ss",
            str(start_frame / max(info.fps, 1.0)),
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-vf",
            f"scale={display_width}:{display_height}:flags=fast_bilinear",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
        process: Optional[subprocess.Popen[bytes]] = None
        try:
            if stop_event.is_set():
                return
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **_hidden_process_options())
            if stop_event.is_set() or generation != playback.get("generation"):
                process.terminate()
                return
            playback["process"] = process
            assert process.stdout is not None
            frame_bytes = display_width * display_height * 3
            frame_index = start_frame
            frame_period = 1.0 / max(1.0, min(info.fps, 60.0))
            next_deadline = time.monotonic()
            while not stop_event.is_set():
                data = process.stdout.read(frame_bytes)
                if len(data) != frame_bytes:
                    break
                wait_seconds = next_deadline - time.monotonic()
                if wait_seconds > 0 and stop_event.wait(wait_seconds):
                    break
                image = Image.frombytes("RGB", display_size, data)
                enqueue_playback_event("frame", (generation, frame_index, image))
                frame_index += 1
                next_deadline = max(next_deadline + frame_period, time.monotonic())
            if not stop_event.is_set():
                enqueue_playback_event("end", (generation, None))
        except Exception as exc:
            if not stop_event.is_set():
                enqueue_playback_event("end", (generation, str(exc)))
        finally:
            if process is not None:
                if process.poll() is None:
                    try:
                        process.terminate()
                        process.wait(timeout=2)
                    except (OSError, subprocess.TimeoutExpired):
                        try:
                            process.kill()
                        except OSError:
                            pass
                        try:
                            process.wait(timeout=2)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
                if playback.get("process") is process:
                    playback["process"] = None

    def start_playback() -> None:
        if busy["value"]:
            return
        source = Path(source_var.get()).expanduser()
        if not source.is_file():
            messagebox.showerror("播放失败", f"请选择有效的{media_name}文件。", parent=window)
            return
        try:
            source_changed = canvas_image.get("loaded_source") != str(source.resolve())
            info = ensure_video_info(source)
            if source_changed:
                apply_fixed_mask_template(
                    source,
                    info,
                )
                canvas.delete("all")
                canvas_image["loaded_source"] = str(source.resolve())
                canvas_image["source_size"] = (info.width, info.height)
            total_frames = max(1, int(playback["total_frames"]))
            start_frame = max(0, min(total_frames - 1, int(frame_var.get())))
            if start_frame >= total_frames - 1:
                start_frame = 0
            canvas.update_idletasks()
            available_width = max(160, canvas.winfo_width() - 12)
            available_height = max(90, canvas.winfo_height() - 12)
            scale = min(available_width / info.width, available_height / info.height, 1.0)
            display_size = (max(2, int(info.width * scale)), max(2, int(info.height * scale)))
        except (ValueError, TranscodeError, OSError) as exc:
            messagebox.showerror("播放失败", str(exc), parent=window)
            return
        stop_playback()
        playback["generation"] = int(playback["generation"]) + 1
        generation = int(playback["generation"])
        stop_event = threading.Event()
        playback["stop_event"] = stop_event
        playback["playing"] = True
        action_buttons["play"].configure(text="暂停")  # type: ignore[attr-defined]
        subtitle_note.set("正在播放原始视频预览；固定水印蒙版保持不变")
        threading.Thread(
            target=playback_worker,
            args=(source, info, start_frame, display_size, generation, stop_event),
            daemon=True,
        ).start()

    def toggle_playback() -> None:
        if playback["playing"]:
            stop_playback()
            subtitle_note.set(f"已暂停在第 {playback['current_frame']} 帧")
        else:
            start_playback()

    def handle_space_playback(_event=None):
        """Use Space as a playback shortcut without hijacking text fields."""
        focused = window.focus_get()
        if focused is not None and focused.winfo_class() in {
            "Entry", "TEntry", "Text", "Spinbox", "TSpinbox", "TCombobox",
            "Button", "TButton",
        }:
            return None
        if not image_mode and playback.get("info") is not None and not busy["value"]:
            toggle_playback()
            return "break"
        return None

    window.bind_all("<space>", handle_space_playback, add="+")

    def step_frame(offset: int) -> None:
        try:
            source = Path(source_var.get()).expanduser()
            source_changed = canvas_image.get("loaded_source") != str(source.resolve()) if source.is_file() else True
            info = ensure_video_info(source)
            current = int(playback.get("current_frame") or 0)
            target = max(0, min(total_frames_for(info) - 1, current + offset))
            show_source_frame(target, reset_selection=source_changed)
        except (ValueError, TranscodeError, OSError) as exc:
            messagebox.showerror("逐帧预览失败", str(exc), parent=window)

    def seek_from_timeline(_event: object = None) -> None:
        try:
            source = Path(source_var.get()).expanduser()
            source_changed = canvas_image.get("loaded_source") != str(source.resolve()) if source.is_file() else True
            show_source_frame(int(round(timeline_var.get())), reset_selection=source_changed)
        except (ValueError, TranscodeError, OSError) as exc:
            messagebox.showerror("定位失败", str(exc), parent=window)

    def begin_timeline_seek(_event: object = None) -> None:
        if playback["playing"]:
            stop_playback()
            subtitle_note.set(f"已暂停在第 {playback['current_frame']} 帧；松开时间轴后定位")

    def poll_playback_events() -> None:
        latest_frame: Optional[Tuple[int, int, "Image.Image"]] = None
        end_event: Optional[Tuple[int, Optional[str]]] = None
        try:
            while True:
                kind, payload = playback_events.get_nowait()
                if kind == "frame":
                    latest_frame = payload  # type: ignore[assignment]
                elif kind == "end":
                    end_event = payload  # type: ignore[assignment]
        except Empty:
            pass
        generation = int(playback["generation"])
        if latest_frame and latest_frame[0] == generation:
            _, frame_index, image = latest_frame
            info = playback.get("info")
            if isinstance(info, VideoInfo):
                render_canvas_frame(image, (info.width, info.height))
                if canvas_image.get("overlay_needs_redraw"):
                    canvas_image["overlay_needs_redraw"] = False
                    redraw_selection_overlays()
                set_playback_position(frame_index)
        if end_event and end_event[0] == generation:
            playback["playing"] = False
            playback["process"] = None
            playback["stop_event"] = None
            action_buttons["play"].configure(text="播放")  # type: ignore[attr-defined]
            if end_event[1]:
                subtitle_note.set(f"播放失败：{end_event[1]}")
            else:
                subtitle_note.set("预览播放结束")
        if not playback["closed"]:
            window.after(20, poll_playback_events)

    action_buttons["load"] = flat_button(toolbar_clear_host, "原图" if image_mode else "原始帧", load_preview)
    action_buttons["load"].pack(side="left", padx=3)  # type: ignore[attr-defined]
    action_buttons["previous"] = flat_button(transport, "‹", lambda: step_frame(-1), kind="dark", width=3)
    action_buttons["previous"].grid(row=0, column=0, padx=(10, 3), pady=7)  # type: ignore[attr-defined]
    action_buttons["play"] = flat_button(transport, "播放", toggle_playback, kind="dark", width=7)
    action_buttons["play"].grid(row=0, column=1, padx=3, pady=7)  # type: ignore[attr-defined]
    action_buttons["next"] = flat_button(transport, "›", lambda: step_frame(1), kind="dark", width=3)
    action_buttons["next"].grid(row=0, column=2, padx=(3, 10), pady=7)  # type: ignore[attr-defined]
    tk.Label(transport, text="预览", font=(font_family, 8), background=canvas_bg, foreground="#a9adb7").grid(row=0, column=3, padx=(0, 8))
    action_buttons["timeline"] = ttk.Scale(transport, variable=timeline_var, from_=0, to=1, orient="horizontal", state="disabled")
    action_buttons["timeline"].grid(row=0, column=4, sticky="ew")  # type: ignore[attr-defined]
    action_buttons["timeline"].bind("<ButtonPress-1>", begin_timeline_seek)  # type: ignore[attr-defined]
    action_buttons["timeline"].bind("<ButtonRelease-1>", seek_from_timeline)  # type: ignore[attr-defined]
    tk.Label(transport, textvariable=playback_time_var, width=15, anchor="e", font=(font_family, 8), background=canvas_bg, foreground="#d4d6dc").grid(row=0, column=5, padx=(8, 10))
    if image_mode:
        transport.grid_remove()
    else:
        window.after(20, poll_playback_events)

    def known_clean_seconds() -> float:
        try:
            value = float(known_clean_var.get())
        except ValueError as exc:
            raise ValueError("已知无水印开头必须是有效秒数。") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError("已知无水印开头必须大于或等于 0 秒。")
        return value

    def _selected_intervals(info: VideoInfo) -> Optional[Tuple[FrameInterval, ...]]:
        if image_mode:
            return None
        clean_start = min(
            _total_video_frames(info),
            int(math.ceil(known_clean_seconds() * max(info.fps, 1.0))),
        )
        if clean_start <= 0:
            return None
        if clean_start >= _total_video_frames(info):
            return ()
        return ((clean_start, _total_video_frames(info) - 1),)

    def confirm_selection() -> None:
        stop_playback()
        if mode_var.get() == "矩形" and not update_region_time():
            return
        if not selection_is_valid():
            messagebox.showwarning("缺少选区", "请先在预览帧上涂抹水印，或切换到矩形模式框选区域。", parent=window)
            return
        if mode_var.get() == "矩形":
            selected = region_list.curselection()
            regions = list(canvas_image.get("regions", []))
            rectangle = canvas_image.get("rectangle")
            if rectangle:
                regions.append(region_row(rectangle, *read_region_times(), kind=drawing_kind_var.get()))
            if not regions:
                return
            mask = Image.new("L", canvas_image["source_size"], 0)
            for current, _start, _end, *_kind in regions:
                mask.paste(255, current)
            canvas_image["regions"] = regions
            canvas_image["rectangle"] = None
            refresh_region_list(selected[0] if selected else len(regions) - 1)
            select_region()
        else:
            painted = canvas_image.get("paint_mask")
            if painted is None:
                return
            mask = painted.convert("L").copy()
        canvas_image["confirmed_mask"] = mask
        if reuse_fixed_mask_var.get():
            canvas_image["mask_template"] = mask.copy()
            canvas_image["mask_template_size"] = mask.size
            canvas_image["region_template"] = list(canvas_image.get("regions", []))
        canvas_image["selection_source"] = str(Path(source_var.get()).expanduser().resolve())
        save_source_selection()
        subtitle_note.set("选区已确认；可直接预览修复或开始处理")
        update_action_state()

    action_buttons["confirm"] = flat_button(confirm_button_host, "确认选区", confirm_selection, kind="primary")
    action_buttons["confirm"].pack(fill="x")  # type: ignore[attr-defined]

    def report_engine(label: str) -> None:
        processing_events.put(("engine", label))

    def processing_stopped() -> None:
        busy["value"] = False
        progress.configure(value=0)
        status.set("已停止")
        update_action_state()

    def show_processed_preview() -> None:
        if busy["value"]:
            return
        if mode_var.get() == "矩形" and not update_region_time():
            return
        stop_playback()
        source = Path(source_var.get()).expanduser()
        if not source.is_file():
            messagebox.showerror("错误", f"请选择有效的{media_name}文件。", parent=window)
            return
        try:
            painted_mask = canvas_image.get("confirmed_mask")
            if painted_mask is None:
                raise ValueError("请先完成选区并点击“确认选区”。")
            if canvas_image.get("selection_source") != str(source.resolve()):
                raise ValueError(f"输入{media_name}已改变，请重新载入并确认选区。")
            model_path = Path(model_var.get()).expanduser() if model_var.get().strip() else None
            if selection_requires_model() and (model_path is None or not model_path.is_file()):
                raise ValueError("本地模型文件不存在。")
            info = ensure_video_info(source)
            intervals = _selected_intervals(info)
            preview_index = max(0, int(frame_var.get()))
            feather = max(0, int(feather_var.get()))
            radius = max(1, int(radius_var.get()))
        except Exception as exc:
            messagebox.showerror("修复预览失败", str(exc), parent=window)
            return
        model_kind = selected_model_kind()
        compute_engine = ENGINE_CHOICES[compute_var.get()]
        worker_mask = painted_mask.copy()
        worker_regions = (tuple(canvas_image.get("regions", [])) or None) if mode_var.get() == "矩形" else None
        repair_regions, black_regions = _split_selection_regions(worker_regions or ())
        busy["value"] = True
        cancel_event.clear()
        status.set("正在修复图片..." if image_mode else "正在修复预览...")
        update_action_state()

        def preview_worker() -> None:
            try:
                if image_mode:
                    image = image_watermark_preview(source, painted_mask=worker_mask, model_path=model_path,
                                                    feather=feather, compute_engine=compute_engine, model_kind=model_kind, engine_callback=report_engine)
                else:
                    image = watermark_preview_frame(
                        source,
                        ffmpeg,
                        ffprobe,
                        None,
                        frame_index=preview_index,
                        feather=feather,
                        radius=radius,
                        model_path=model_path,
                        model_kind=model_kind,
                        painted_mask=None if worker_regions else worker_mask,
                        watermark_intervals=intervals,
                        watermark_regions=repair_regions if worker_regions is not None else None,
                        black_mask_regions=black_regions or None,
                        compute_engine=compute_engine,
                        engine_callback=report_engine,
                    )

                def preview_ready() -> None:
                    if cancel_event.is_set():
                        processing_stopped()
                        return
                    busy["value"] = False
                    canvas_image["show_overlay"] = False
                    render_canvas_frame(image, image.size, clear_overlays=True)
                    if black_regions:
                        subtitle_note.set("修复 / 纯黑遮罩预览已显示（按各矩形时间生效）")
                    elif intervals is not None and not any(start <= preview_index <= end for start, end in intervals):
                        subtitle_note.set("当前帧位于设置的无水印开头，已跳过修复")
                    else:
                        subtitle_note.set(f"{engine_labels[model_kind]} 修复预览已显示")
                    status.set("预览完成")
                    update_action_state()

                processing_events.put(("preview", preview_ready))
            except Exception as exc:
                error_message = str(exc)

                def preview_failed() -> None:
                    if cancel_event.is_set():
                        processing_stopped()
                        return
                    busy["value"] = False
                    status.set("预览失败")
                    update_action_state()
                    messagebox.showerror("修复预览失败", error_message, parent=window)

                processing_events.put(("preview", preview_failed))

        threading.Thread(target=preview_worker, daemon=True).start()

    action_buttons["preview"] = flat_button(preview_button_host, "预览修复", show_processed_preview, kind="plain")
    action_buttons["preview"].pack(fill="x")  # type: ignore[attr-defined]

    def start_processing() -> None:
        if busy["value"]:
            return
        if mode_var.get() == "矩形" and not update_region_time():
            return
        stop_playback()
        source = Path(source_var.get()).expanduser()
        try:
            painted_mask = canvas_image.get("confirmed_mask")
            if painted_mask is None:
                raise ValueError("请先完成选区并点击“确认选区”。")
            if canvas_image.get("selection_source") != str(source.resolve()):
                raise ValueError(f"输入{media_name}已改变，请重新载入并确认选区。")
            if not source.is_file():
                raise ValueError(f"请选择有效的{media_name}文件。")
            crf = int(crf_var.get())
            if not 0 <= crf <= 51:
                raise ValueError("CRF 必须在 0-51")
            ensure_video_info(source)
            clean_seconds = 0 if image_mode else known_clean_seconds()
            feather, radius = max(0, int(feather_var.get())), max(1, int(radius_var.get()))
            model_path = Path(model_var.get()).expanduser() if model_var.get().strip() else None
            if selection_requires_model() and (model_path is None or not model_path.is_file()):
                raise ValueError("本地模型文件不存在。")
            if not output_to_source_var.get() and not output_var.get().strip():
                raise ValueError("请选择输出目录，或勾选与输入文件同文件夹。")
            output_directory = None if output_to_source_var.get() else Path(output_var.get()).expanduser()
            sources = list(batch_sources) if not image_mode and batch_sources else [source.resolve()]
            outputs = _watermark_output_paths(sources, output_directory)
            if image_mode:
                outputs = [(output_directory or source.resolve().parent) / f"{source.stem}_watermark_removed{source.suffix}"]
            existing = [str(path) for path in outputs if path.exists()]
            if existing and not messagebox.askyesno("覆盖确认", "以下输出已存在，是否覆盖？\n" + "\n".join(existing), parent=window):
                return
            save_source_selection()
            selections = {key: (mask.copy(), tuple(regions) or None) for key, (mask, regions) in source_selections.items()}
            worker_mask = painted_mask.copy()
            worker_regions = tuple(canvas_image.get("regions", [])) or None
            allow_reuse = reuse_fixed_mask_var.get()
            model_kind, compute_engine, preset = selected_model_kind(), ENGINE_CHOICES[compute_var.get()], preset_var.get()
            video_codec = {"H.264": "h264", "H.265": "hevc"}[codec_var.get()]
        except (ValueError, TranscodeError, OSError) as exc:
            messagebox.showerror("参数错误", str(exc), parent=window)
            return
        busy["value"] = True
        cancel_event.clear()
        progress.configure(value=0)
        status.set(f"正在处理 {len(sources)} 个文件…")
        update_action_state()
        results = []

        def report_progress(fraction: float, note: str) -> None:
            if not cancel_event.is_set():
                progress.configure(value=fraction * 100)
                status.set(f"{note} {fraction:.0%}")

        def processing_finished(error_message: Optional[str] = None) -> None:
            if cancel_event.is_set():
                processing_stopped()
                return
            busy["value"] = False
            update_action_state()
            progress.configure(value=100)
            failures = [entry for entry in results if entry[2]]
            successes = len(results) - len(failures)
            status.set(f"完成：成功 {successes}，失败 {len(failures)}")
            detail = "\n".join(f"{path.name}：{error or str(output)}" for path, output, error in results)
            if error_message or failures:
                messagebox.showerror("处理结果", error_message or detail, parent=window)
            else:
                messagebox.showinfo("完成", detail, parent=window)

        def worker() -> None:
            try:
                for index, (batch_source, output) in enumerate(zip(sources, outputs)):
                    if cancel_event.is_set():
                        break
                    processing_events.put(("batch", (index, "处理中")))
                    try:
                        current_mask, current_regions = selections.get(str(batch_source.resolve()), (None, None))
                        if current_mask is None:
                            if not allow_reuse:
                                raise TranscodeError("请在队列中选择此视频并单独确认选区，或开启同画幅复用选区。")
                            current_mask, current_regions = worker_mask, worker_regions
                        if image_mode:
                            remove_watermark_image(batch_source, output, painted_mask=current_mask, model_path=model_path,
                                feather=feather, compute_engine=compute_engine, model_kind=model_kind, overwrite=True,
                                cancel_event=cancel_event, engine_callback=report_engine)
                        else:
                            info = probe_video(ffprobe, batch_source)
                            if info is None:
                                raise TranscodeError("无法读取视频信息。")
                            current_mask, current_regions = _scale_watermark_selection(current_mask, current_regions, (info.width, info.height))
                            repair_regions, black_regions = _split_selection_regions(current_regions or ())
                            if (repair_regions or current_regions is None) and (model_path is None or not model_path.is_file()):
                                raise TranscodeError("AI 修复区域需要有效的本地模型。")
                            total = _total_video_frames(info)
                            clean_start = int(math.ceil(clean_seconds * max(info.fps, 1.0)))
                            intervals = None if clean_start == 0 else (() if clean_start >= total else ((clean_start, total - 1),))
                            remove_watermark_video(batch_source, output, ffmpeg=ffmpeg, ffprobe=ffprobe, rectangle=None,
                                feather=feather, radius=radius, model_path=model_path, model_kind=model_kind, crf=crf,
                                preset=preset, video_codec=video_codec, copy_subtitles=False, overwrite=True, cancel_event=cancel_event,
                                painted_mask=None if current_regions else current_mask,
                                watermark_regions=repair_regions if current_regions is not None else None,
                                black_mask_regions=black_regions or None,
                                watermark_intervals=intervals, compute_engine=compute_engine, engine_callback=report_engine,
                                progress_callback=lambda fraction, note, i=index: processing_events.put(("progress",
                                    (report_progress, (i + fraction) / len(sources), f"[{i+1}/{len(sources)}] {note}"))))
                        results.append((batch_source, output, None))
                        processing_events.put(("batch", (index, "完成")))
                    except Exception as exc:
                        if cancel_event.is_set():
                            processing_events.put(("batch", (index, "已停止")))
                            break
                        results.append((batch_source, output, str(exc)))
                        processing_events.put(("batch", (index, "失败：" + str(exc))))
                processing_events.put(("finished", (processing_finished, None)))
            except Exception as exc:
                processing_events.put(("finished", (processing_finished, str(exc))))

        threading.Thread(target=worker, daemon=True).start()

    def stop_processing() -> None:
        if busy["value"] and not cancel_event.is_set():
            cancel_event.set()
            status.set("正在停止，请等待当前操作结束…")
            update_action_state()

    def toggle_processing() -> None:
        if busy["value"]:
            stop_processing()
        else:
            start_processing()

    def suspend() -> None:
        stop_playback()
        side_view.unbind_all("<MouseWheel>")
        window.unbind_all("<space>")

    def shutdown() -> None:
        playback["closed"] = True
        suspend()

    # Tk's cross-thread after() waits for the UI message loop. The inference
    # thread should only publish data; the UI owns all progress rendering.
    def poll_processing_events() -> None:
        if playback["closed"]:
            return
        while True:
            try:
                event, data = processing_events.get_nowait()
            except Empty:
                break
            if event == "engine":
                model_status_var.set(f"{data} · 已启用")
            elif event == "preview":
                data()
            elif event == "batch":
                index, label = data
                if 0 <= index < batch_list.size():
                    batch_list.configure(state="normal")
                    batch_list.delete(index)
                    batch_list.insert(index, f"{batch_sources[index].name} · {label}")
                    batch_list.configure(state="disabled" if busy["value"] else "normal")
            elif event == "progress":
                callback, fraction, note = data
                callback(fraction, note)
            elif event == "finished":
                callback, error = data
                callback(error)
        window.after(50, poll_processing_events)

    action_buttons["start"] = flat_button(export_button_host, "开始处理", toggle_processing, kind="primary")
    action_buttons["start"].pack(fill="x")  # type: ignore[attr-defined]

    def mode_changed(*_args: object) -> None:
        if canvas_image.get("confirmed_mask") is not None:
            return
        canvas_image["paint_mask"] = None
        canvas_image["show_overlay"] = True
        canvas_image["rectangle"] = None
        canvas_image["regions"] = []
        canvas_image["drag_start"] = None
        canvas_image["paint_last"] = None
        canvas.delete("paint")
        canvas.delete("selection")
        refresh_region_list()
        subtitle_note.set("已切换操作模式；请在预览帧上重新选择水印")
        update_action_state()

    mode_var.trace_add("write", mode_changed)
    processing_events = Queue()
    window.after(50, poll_processing_events)
    update_action_state()
    if initial_source:
        source_meta_var.set(f"正在读取{media_name}...")
        window.after(50, load_preview)
    return WatermarkPanel(window, lambda: bool(busy["value"]), suspend, shutdown)


def _needs_even_scale(info: Optional[MediaInfo]) -> bool:
    return bool(info and ((info.width or 0) % 2 or (info.height or 0) % 2))


def _output_muxer(output_suffix: str) -> str:
    extension = output_suffix.lower()
    if extension not in HEVC_OUTPUT_MUXERS:
        raise TranscodeError(f"无法在 {extension} 封装中输出 H.265，已跳过该文件；不会自动改成其他格式。")
    return HEVC_OUTPUT_MUXERS[extension]


def _copy_audio_codec(codec: str, output_suffix: str) -> bool:
    return output_suffix.lower() not in MOV_CONTAINER_EXTENSIONS or codec.lower() in COPYABLE_MP4_AUDIO


def build_ffmpeg_command(
    ffmpeg: str,
    source: Path,
    temporary_output: Path,
    *,
    crf: int = 20,
    preset: str = "medium",
    audio_mode: str = "copy",
    audio_bitrate: str = "192k",
    copy_subtitles: bool = False,
    source_info: Optional[MediaInfo] = None,
    threads: Optional[int] = None,
    show_progress: bool = False,
    video_encoder: str = "libx265",
    preserve_10bit: bool = False,
    overwrite: bool = False,
) -> List[str]:
    """Build one deterministic FFmpeg command for a single input."""
    output_suffix = temporary_output.suffix.lower()
    muxer = _output_muxer(output_suffix)
    command = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "warning"]
    command += ["-y" if overwrite else "-n", "-i", str(source)]
    command += ["-map", "0:v:0", "-map", "0:a?"]
    if copy_subtitles:
        command += ["-map", "0:s?"]
    command += ["-map_metadata", "0", "-map_chapters", "0"]
    use_10bit = preserve_10bit and bool(source_info and "10" in source_info.pixel_format)
    pixel_format = "yuv420p10le" if use_10bit else "yuv420p"
    profile = "main10" if use_10bit else "main"
    command += ["-c:v", video_encoder]
    if video_encoder == "libx265":
        command += [
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-profile:v",
            profile,
            "-pix_fmt",
            pixel_format,
            # Repeat parameter sets at keyframes and include access unit delimiters
            # for hardware decoders that join a stream at a random access point.
            "-x265-params",
            "repeat-headers=1:aud=1" + (f":pools={threads}" if threads else ""),
        ]
        if threads:
            command += ["-threads", str(threads)]
    else:
        command += _hardware_quality_args(video_encoder, crf)
        command += ["-profile:v", profile, "-pix_fmt", pixel_format]
    if output_suffix in MOV_CONTAINER_EXTENSIONS:
        command += ["-tag:v", "hvc1"]
    elif output_suffix == ".avi":
        command += ["-tag:v", "HEVC"]
    if _needs_even_scale(source_info):
        command += ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=lanczos"]
    if audio_mode == "copy":
        for index, stream in enumerate(source_info.audio_streams if source_info else ()):
            if _copy_audio_codec(stream.codec_name, output_suffix):
                command += [f"-c:a:{index}", "copy"]
            else:
                command += [f"-c:a:{index}", "aac", f"-b:a:{index}", audio_bitrate]
    elif audio_mode == "aac":
        command += ["-c:a", "aac", "-b:a", audio_bitrate]
    else:  # Defensive: argparse also constrains this value.
        raise ValueError(f"unsupported audio mode: {audio_mode}")
    if copy_subtitles:
        command += ["-c:s", "copy"]
    if show_progress:
        command += ["-progress", "pipe:1", "-nostats"]
    if output_suffix in MOV_CONTAINER_EXTENSIONS:
        command += ["-movflags", "+faststart"]
    if output_suffix == ".m2ts":
        command += ["-mpegts_m2ts_mode", "1"]
    command += ["-f", muxer, str(temporary_output)]
    return command


def _audio_compatible(expected: AudioStream, actual: AudioStream, mode: str, output_suffix: str) -> bool:
    # A codec conversion is allowed only when the stream shape remains
    # identical.  This catches accidental resampling or channel loss while
    # still allowing AAC encoders to choose their normal profile/layout name.
    if expected.sample_rate and expected.sample_rate != actual.sample_rate:
        return False
    if expected.channels is not None and expected.channels != actual.channels:
        return False
    if mode == "aac":
        return actual.codec_name.lower() == "aac"
    if not _copy_audio_codec(expected.codec_name, output_suffix):
        return actual.codec_name.lower() == "aac"
    return (
        expected.codec_name.lower() == actual.codec_name.lower()
    )


def verify_output(source_info: Optional[MediaInfo], output_info: Optional[MediaInfo], audio_mode: str, *, output_suffix: str = ".mp4", video_codec: str = "hevc") -> None:
    """Fail closed if a successful FFmpeg run did not preserve required streams."""
    if not source_info or not output_info:
        return
    output_suffix = output_suffix.lower()
    expected_format = _output_muxer(output_suffix)
    if expected_format not in output_info.format_name.split(","):
        raise TranscodeError(f"输出封装校验失败：应为 {expected_format}，实际为 {output_info.format_name or '未知'}。")
    if len(source_info.audio_streams) != len(output_info.audio_streams):
        raise TranscodeError(
            f"音轨数量校验失败：源文件 {len(source_info.audio_streams)} 条，输出 {len(output_info.audio_streams)} 条。"
        )
    for expected, actual in zip(
        source_info.audio_streams,
        output_info.audio_streams,
        strict=True,
    ):
        if not _audio_compatible(expected, actual, audio_mode, output_suffix):
            raise TranscodeError("音轨校验失败：输出音轨的编码/采样率/声道与要求不符。")
    if video_codec not in ("hevc", "h264"):
        raise TranscodeError(f"不支持的视频编码：{video_codec}")
    accepted_codecs = {"hevc", "h265"} if video_codec == "hevc" else {"h264"}
    if output_info.video_codec and output_info.video_codec.lower() not in accepted_codecs:
        raise TranscodeError(f"输出视频编码不是 {video_codec}：{output_info.video_codec}")
    if output_info.pixel_format and output_info.pixel_format not in {"yuv420p", "yuvj420p", "yuv420p10le"}:
        raise TranscodeError(f"输出像素格式不是 4:2:0：{output_info.pixel_format}")
    normalized_profile = output_info.video_profile.lower().replace(" ", "")
    expected_profile = "main10" if video_codec == "hevc" and output_info.pixel_format == "yuv420p10le" else "main"
    if normalized_profile != expected_profile:
        raise TranscodeError(f"输出 {video_codec} Profile 不兼容：{output_info.video_profile or '未知'}")
    expected_tag = "hvc1" if video_codec == "hevc" else "avc1"
    if output_suffix in MOV_CONTAINER_EXTENSIONS and output_info.video_tag.lower() != expected_tag:
        raise TranscodeError(f"输出 {output_suffix} 标记不是 {expected_tag}：{output_info.video_tag or '未知'}")
    if source_info.width and source_info.height and output_info.width and output_info.height:
        expected_size = (source_info.width - source_info.width % 2, source_info.height - source_info.height % 2)
        if (output_info.width, output_info.height) != expected_size:
            raise TranscodeError(
                f"输出尺寸校验失败：应为 {expected_size[0]}x{expected_size[1]}，"
                f"实际为 {output_info.width}x{output_info.height}。"
            )


def _temporary_path(target: Path) -> Path:
    return target.with_name(f".{target.stem}.{os.getpid()}.part{target.suffix}")


def transcode_one(
    source: Path,
    target: Path,
    *,
    ffmpeg: str,
    ffprobe: Optional[str],
    crf: int,
    preset: str,
    audio_mode: str,
    audio_bitrate: str,
    copy_subtitles: bool,
    overwrite: bool,
    dry_run: bool,
    threads: Optional[int],
    progress_callback: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    video_encoder: str = "libx265",
    preserve_10bit: bool = False,
) -> None:
    if not dry_run:
        require_registration()
    if source.resolve() == target.resolve():
        raise TranscodeError("输出路径不能覆盖输入文件，请使用单独的输出目录。")
    if target.exists() and not overwrite:
        raise TranscodeError(f"输出已存在（使用 --overwrite 覆盖）：{target}")

    source_info = probe_media(ffprobe, source) if ffprobe else None
    if not dry_run and source_info is None:
        raise TranscodeError("无法读取源文件的音视频信息；为保证音轨和输出规格，已停止处理。")
    temporary_output = _temporary_path(target)
    command = build_ffmpeg_command(
        ffmpeg,
        source,
        temporary_output,
        crf=crf,
        preset=preset,
        audio_mode=audio_mode,
        audio_bitrate=audio_bitrate,
        copy_subtitles=copy_subtitles,
        source_info=source_info,
        threads=threads,
        show_progress=progress_callback is not None,
        video_encoder=video_encoder,
        preserve_10bit=preserve_10bit,
        overwrite=True,
    )
    _safe_print(f"\n[{source.name}]\n  " + shlex.join(command))
    if dry_run:
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if progress_callback is None:
            completed = subprocess.run(command, check=False, **_hidden_process_options())
            return_code = completed.returncode
        else:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **_hidden_process_options(),
            )
            last_update = 0.0
            assert process.stdout is not None
            for line in process.stdout:
                if cancel_event and cancel_event.is_set():
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise TranscodeError("用户已停止当前任务。")
                if "=" not in line:
                    continue
                key, value = line.strip().split("=", 1)
                if key not in {"out_time_ms", "progress"}:
                    continue
                now = time.monotonic()
                if key == "out_time_ms" and source_info and source_info.duration:
                    try:
                        out_time_ms = float(value)
                    except ValueError:
                        continue
                    fraction = min(1.0, max(0.0, (out_time_ms / 1_000_000) / source_info.duration))
                    if now - last_update >= 0.15:
                        progress_callback(fraction, source.name)
                        last_update = now
                elif key == "progress" and value == "end":
                    progress_callback(1.0, source.name)
            return_code = process.wait()
        if return_code != 0:
            raise TranscodeError(f"FFmpeg 返回错误码 {return_code}。")
        if not temporary_output.exists() or temporary_output.stat().st_size == 0:
            raise TranscodeError("FFmpeg 未生成有效输出文件。")
        output_info = probe_media(ffprobe, temporary_output) if ffprobe else None
        verify_output(source_info, output_info, audio_mode, output_suffix=target.suffix)
        temporary_output.replace(target)
    except Exception:
        if temporary_output.exists():
            temporary_output.unlink()
        raise


def _target_for(source: Path, output_dir: Optional[Path], suffix: str, used: set[Path]) -> Path:
    output_dir = source.resolve().parent if output_dir is None else output_dir
    base = output_dir / f"{source.stem}{suffix}{source.suffix}"
    candidate = base
    index = 2
    while candidate.resolve() in used:
        candidate = output_dir / f"{source.stem}{suffix}_{index}{source.suffix}"
        index += 1
    used.add(candidate.resolve())
    return candidate


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="将单个文件或目录中的视频转为 H.265/HEVC，保留原封装格式（MKV→MKV、MP4→MP4）。",
        epilog="默认复制原音轨；MP4/MOV/M4V 中不兼容的音轨转为 AAC。无法容纳 H.265 的格式会报告失败，不会更换扩展名。",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {APP_VERSION}")
    parser.add_argument("inputs", nargs="+", help="输入文件或目录，可同时指定多个")
    parser.add_argument("-o", "--output-dir", default=None, help="输出目录（默认：每个输入视频所在文件夹）")
    parser.add_argument("-r", "--recursive", action="store_true", help="递归扫描输入目录")
    parser.add_argument("--suffix", default="_rk3566", help="输出文件名后缀（默认：_rk3566）")
    parser.add_argument("--crf", type=int, default=20, help="视频质量参数 0-51，数值越小越清晰（默认：20）")
    parser.add_argument("--preset", choices=("fast", "medium", "slow", "slower"), default="medium", help="编码速度/压缩率取舍")
    parser.add_argument("--encoder", choices=("auto", "cpu", "gpu", "nvenc", "qsv", "amf"), default="auto", help="视频编码器：默认自动优先硬件编码，失败回退 CPU")
    parser.add_argument("--preserve-10bit", action="store_true", help="源视频为 10-bit 时保留 10-bit；RK3566 兼容性不如默认 8-bit")
    parser.add_argument("--audio-mode", choices=("copy", "aac"), default="copy", help="音频模式：复制原音轨；MP4/MOV/M4V 中不兼容的音轨自动转 AAC")
    parser.add_argument("--audio-bitrate", default="192k", help="--audio-mode aac 时的码率（默认：192k）")
    parser.add_argument("--copy-subtitles", action="store_true", help="复制字幕流；不指定时只输出视频和音频")
    parser.add_argument(
        "--workers",
        default="auto",
        help="同时转码的文件数：auto 会按 CPU 自动分配（默认），也可指定 1、2、4…",
    )
    parser.add_argument("--ffmpeg", help="ffmpeg.exe 的完整路径")
    parser.add_argument("--ffprobe", help="ffprobe.exe 的完整路径")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有输出文件")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不实际转码")
    return parser


def choose_parallelism(value: str, file_count: int) -> Tuple[int, int]:
    """Return (worker processes, x265 threads per process).

    One file gets all logical CPUs.  For a batch, a small number of processes
    avoids oversubscription while keeping all cores busy.  Users can override
    the worker count when sharing a workstation with other workloads.
    """
    cpu_count = max(1, os.cpu_count() or 1)
    if value.lower() == "auto":
        workers = 1 if file_count <= 1 else min(file_count, max(1, cpu_count // 4))
    else:
        try:
            workers = int(value)
        except ValueError as exc:
            raise TranscodeError("--workers 必须是 auto 或正整数。") from exc
        if workers < 1:
            raise TranscodeError("--workers 必须是 auto 或正整数。")
        workers = min(workers, file_count)
    # x265 rejects frame-thread counts above 16 on common Windows builds.
    # Keep the remaining cores available for lookahead/filter work instead of
    # producing a command that fails at encoder initialization.
    threads = min(16, max(1, cpu_count // workers))
    return workers, threads


def launch_gui() -> int:
    """Launch the desktop interface used when the exe is opened without args."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    class TranscoderGui:
        def __init__(self, root: "tk.Tk") -> None:
            self.root = root
            self.root.title(f"视频处理工具 v{APP_VERSION} · 视频 / 图片")
            self.root.geometry("1100x760")
            self.root.minsize(820, 660)
            self.media_panels: dict[str, WatermarkPanel] = {}
            self.active_mode = "convert"
            self.input_paths: List[str] = []
            self.rows: dict[str, str] = {}
            self.events: Queue[Tuple[str, object]] = Queue()
            self.cancel_event = threading.Event()
            self.running = False
            self.total = 0
            self.completed = 0
            self.progress_values: dict[str, float] = {}
            self._build_widgets(tk, ttk)
            self.root.protocol("WM_DELETE_WINDOW", self._close)
            self.root.after(100, self._poll_events)

        def _build_widgets(self, tk: object, ttk: object) -> None:
            self.root.columnconfigure(0, weight=1)
            self.root.rowconfigure(1, weight=1)
            modes = ttk.LabelFrame(self.root, text=f"处理功能 · v{APP_VERSION}")
            modes.grid(row=0, column=0, padx=12, pady=(10, 4), sticky="ew")
            self.mode_var = tk.StringVar(value="convert")
            for index, (label, value) in enumerate((
                ("格式转换", "convert"), ("视频去水印", "watermark"),
                ("图片去水印", "image"), ("视频画质修复", "restore"),
                ("伴奏生成", "accompaniment"), ("歌词 MKV", "lyrics"),
                ("移除字幕轨道", "subtitle_removal"), ("全自动替换", "pipeline"),
            )):
                ttk.Radiobutton(modes, text=label, variable=self.mode_var, value=value, command=self._switch_mode).grid(row=index // 4, column=index % 4, sticky="w", padx=12, pady=6)
            for column in range(4):
                modes.columnconfigure(column, weight=1)
            self.output_format_var = tk.StringVar(value="保留原格式 · H.265")
            ttk.Label(modes, textvariable=self.output_format_var).grid(row=1, column=3, sticky="e", padx=12)
            registration_bar = ttk.Frame(self.root)
            registration_bar.grid(row=2, column=0, sticky="ew", padx=12, pady=6)
            add_registration_controls(self.root, registration_bar, registration())
            self.workspace = ttk.Frame(self.root)
            self.workspace.grid(row=1, column=0, sticky="nsew")
            self.workspace.columnconfigure(0, weight=1)
            self.workspace.rowconfigure(0, weight=1)
            self.convert_panel = ttk.Frame(self.workspace)
            self.convert_panel.grid(row=0, column=0, sticky="nsew")
            root = self.convert_panel
            root.columnconfigure(0, weight=1)
            root.rowconfigure(2, weight=1)

            inputs = ttk.LabelFrame(root, text="输入文件或目录")
            inputs.grid(row=0, column=0, padx=12, pady=(12, 6), sticky="nsew")
            inputs.columnconfigure(0, weight=1)
            inputs.rowconfigure(0, weight=1)
            self.input_list = tk.Listbox(inputs, height=6, selectmode=tk.EXTENDED)
            self.input_list.grid(row=0, column=0, rowspan=2, padx=8, pady=8, sticky="nsew")
            input_scroll = ttk.Scrollbar(inputs, orient="vertical", command=self.input_list.yview)
            input_scroll.grid(row=0, column=1, rowspan=2, pady=8, sticky="ns")
            self.input_list.configure(yscrollcommand=input_scroll.set)
            ttk.Button(inputs, text="添加文件", command=self._add_files).grid(row=0, column=2, padx=8, pady=(8, 3), sticky="ew")
            ttk.Button(inputs, text="添加目录", command=self._add_folder).grid(row=1, column=2, padx=8, pady=(3, 8), sticky="ew")
            ttk.Button(inputs, text="清空列表", command=self._clear_inputs).grid(row=0, column=3, rowspan=2, padx=(0, 8), pady=8, sticky="ew")

            options = ttk.LabelFrame(root, text="转码设置")
            options.grid(row=1, column=0, padx=12, pady=6, sticky="ew")
            options.columnconfigure(1, weight=1)
            options.columnconfigure(4, weight=1)
            self.output_var = tk.StringVar(value="")
            self.output_to_source_var = tk.BooleanVar(value=True)
            ttk.Checkbutton(options, text="与输入文件同文件夹", variable=self.output_to_source_var).grid(row=0, column=0, padx=(8, 4), pady=8, sticky="w")
            self.output_entry = ttk.Entry(options, textvariable=self.output_var, state="disabled")
            self.output_entry.grid(row=0, column=1, columnspan=4, padx=4, pady=8, sticky="ew")
            self.output_to_source_var.trace_add("write", lambda *_: self.output_entry.configure(state="disabled" if self.output_to_source_var.get() else "normal"))
            ttk.Button(options, text="浏览...", command=self._choose_output).grid(row=0, column=5, padx=(4, 8), pady=8)
            ttk.Label(options, text="画质 CRF").grid(row=1, column=0, padx=(8, 4), pady=(0, 8), sticky="w")
            self.crf_var = tk.StringVar(value="20")
            ttk.Spinbox(options, from_=0, to=51, textvariable=self.crf_var, width=7).grid(row=1, column=1, padx=4, pady=(0, 8), sticky="w")
            ttk.Label(options, text="编码速度").grid(row=1, column=2, padx=(18, 4), pady=(0, 8), sticky="e")
            self.preset_var = tk.StringVar(value="medium")
            ttk.Combobox(options, textvariable=self.preset_var, values=("fast", "medium", "slow", "slower"), state="readonly", width=10).grid(row=1, column=3, padx=4, pady=(0, 8), sticky="w")
            ttk.Label(options, text="音频").grid(row=1, column=4, padx=(18, 4), pady=(0, 8), sticky="e")
            self.audio_var = tk.StringVar(value="copy")
            ttk.Combobox(options, textvariable=self.audio_var, values=("copy", "aac"), state="readonly", width=10).grid(row=1, column=5, padx=(4, 8), pady=(0, 8), sticky="w")
            ttk.Label(options, text="转换引擎").grid(row=3, column=2, padx=(18, 4), pady=(0, 8), sticky="e")
            self.encoder_var = tk.StringVar(value="自动")
            ttk.Combobox(options, textvariable=self.encoder_var, values=tuple(ENGINE_CHOICES), state="readonly", width=10).grid(row=3, column=3, padx=4, pady=(0, 8), sticky="w")
            self.preserve_10bit_var = tk.BooleanVar(value=False)
            ttk.Checkbutton(options, text="保留 10-bit（兼容性降低）", variable=self.preserve_10bit_var).grid(row=3, column=4, columnspan=2, padx=8, pady=(0, 8), sticky="w")
            self.recursive_var = tk.BooleanVar(value=True)
            self.subtitle_var = tk.BooleanVar(value=False)
            self.overwrite_var = tk.BooleanVar(value=False)
            self.workers_var = tk.StringVar(value="auto")
            ttk.Checkbutton(options, text="扫描子目录", variable=self.recursive_var).grid(row=2, column=0, columnspan=2, padx=8, pady=(0, 8), sticky="w")
            ttk.Checkbutton(options, text="复制字幕", variable=self.subtitle_var).grid(row=2, column=2, columnspan=2, padx=8, pady=(0, 8), sticky="w")
            ttk.Label(options, text="并行任务").grid(row=2, column=4, padx=(18, 4), pady=(0, 8), sticky="e")
            ttk.Entry(options, textvariable=self.workers_var, width=12).grid(row=2, column=5, padx=(4, 8), pady=(0, 8), sticky="w")
            ttk.Checkbutton(options, text="覆盖已有输出", variable=self.overwrite_var).grid(row=3, column=0, columnspan=2, padx=8, pady=(0, 8), sticky="w")

            queue_frame = ttk.LabelFrame(root, text="转换队列")
            queue_frame.grid(row=2, column=0, padx=12, pady=6, sticky="nsew")
            queue_frame.columnconfigure(0, weight=1)
            queue_frame.rowconfigure(0, weight=1)
            self.tree = ttk.Treeview(queue_frame, columns=("source", "output", "status"), show="headings", height=8)
            self.tree.heading("source", text="源文件")
            self.tree.heading("output", text="输出文件")
            self.tree.heading("status", text="状态")
            self.tree.column("source", width=330, anchor="w")
            self.tree.column("output", width=330, anchor="w")
            self.tree.column("status", width=150, anchor="center")
            self.tree.grid(row=0, column=0, padx=(8, 0), pady=8, sticky="nsew")
            tree_scroll = ttk.Scrollbar(queue_frame, orient="vertical", command=self.tree.yview)
            tree_scroll.grid(row=0, column=1, padx=(0, 8), pady=8, sticky="ns")
            self.tree.configure(yscrollcommand=tree_scroll.set)

            actions = ttk.Frame(root)
            actions.grid(row=3, column=0, padx=12, pady=6, sticky="ew")
            actions.columnconfigure(1, weight=1)
            self.start_button = ttk.Button(actions, text="开始转码", command=self._toggle)
            self.start_button.grid(row=0, column=0, padx=(0, 10), sticky="w")
            self.progress = ttk.Progressbar(actions, mode="determinate", maximum=100)
            self.progress.grid(row=0, column=3, padx=(24, 0), sticky="ew")
            actions.columnconfigure(3, weight=1)
            self.status_var = tk.StringVar(value="请选择要转换的视频文件或目录")
            ttk.Label(root, textvariable=self.status_var).grid(row=4, column=0, padx=12, pady=(0, 4), sticky="sw")

            log_frame = ttk.LabelFrame(root, text="运行日志")
            log_frame.grid(row=5, column=0, padx=12, pady=(4, 12), sticky="nsew")
            log_frame.columnconfigure(0, weight=1)
            log_frame.rowconfigure(0, weight=1)
            self.log = tk.Text(log_frame, height=5, state="disabled", wrap="word")
            self.log.grid(row=0, column=0, padx=8, pady=8, sticky="nsew")

        def _switch_mode(self) -> None:
            requested = self.mode_var.get()
            if requested == self.active_mode:
                return
            if self.running or any(panel.is_busy() for panel in self.media_panels.values()):
                self.mode_var.set(self.active_mode)
                messagebox.showwarning("处理中", "请先停止当前任务，完成后再切换处理功能。", parent=self.root)
                return
            try:
                if requested != "convert" and requested not in self.media_panels:
                    initial = None
                    if requested in ("watermark", "restore", "accompaniment", "lyrics", "subtitle_removal", "pipeline"):
                        selected = self.input_list.curselection()
                        initial = self.input_paths[selected[0]] if selected else (self.input_paths[0] if len(self.input_paths) == 1 else None)
                        if initial and not Path(initial).is_file():
                            initial = None
                    if requested == "accompaniment":
                        from accompaniment_panel import build_accompaniment_panel
                        self.media_panels[requested] = build_accompaniment_panel(self.workspace, sys.modules[__name__], initial)
                    elif requested == "lyrics":
                        from lyrics_panel import build_lyrics_panel
                        self.media_panels[requested] = build_lyrics_panel(self.workspace, sys.modules[__name__], initial)
                    elif requested == "subtitle_removal":
                        from subtitle_removal_panel import build_subtitle_removal_panel
                        self.media_panels[requested] = build_subtitle_removal_panel(self.workspace, sys.modules[__name__], initial)
                    elif requested == "pipeline":
                        from auto_pipeline_panel import build_auto_pipeline_panel
                        self.media_panels[requested] = build_auto_pipeline_panel(self.workspace, sys.modules[__name__], initial)
                    elif requested == "restore":
                        from restoration_panel import build_restoration_panel
                        self.media_panels[requested] = build_restoration_panel(self.workspace, sys.modules[__name__], initial)
                    else:
                        self.media_panels[requested] = build_watermark_panel(self.workspace, initial, image_mode=requested == "image")
                self.convert_panel.grid_remove()
                for panel in self.media_panels.values():
                    panel.suspend()
                    panel.widget.grid_remove()
                active_widget = self.convert_panel if requested == "convert" else self.media_panels[requested].widget
                active_widget.grid(row=0, column=0, sticky="nsew")
                self.active_mode = requested
                self.output_format_var.set({"convert": "保留原格式 · H.265", "watermark": "MP4 · H.264 / H.265 · 保留音轨", "image": "保留原格式与尺寸", "restore": "MP4 · H.265", "accompaniment": "MP4 · 原唱 / 伴奏", "lyrics": "MKV · 原唱 / 伴奏 / ASS", "subtitle_removal": "复制视频 / 音频 · 移除软字幕", "pipeline": "MKV · 新 MV / 原双音轨 / ASS"}[requested])
            except (TranscodeError, RuntimeError) as exc:
                self.mode_var.set(self.active_mode)
                messagebox.showerror("无法启用处理功能", str(exc), parent=self.root)

        def _close(self) -> None:
            if self.running or any(panel.is_busy() for panel in self.media_panels.values()):
                messagebox.showwarning("处理中", "请先停止当前任务，完成后再退出。", parent=self.root)
                return
            for panel in self.media_panels.values():
                panel.shutdown()
            self.root.destroy()

        def _add_files(self) -> None:
            paths = filedialog.askopenfilenames(
                title="选择视频文件",
                filetypes=(("视频文件", "*.mp4 *.mkv *.mov *.avi *.ts *.m2ts *.m4v *.mpg *.mpeg *.wmv *.flv *.webm"), ("所有文件", "*.*")),
            )
            self._append_inputs(paths)

        def _add_folder(self) -> None:
            path = filedialog.askdirectory(title="选择视频目录")
            if path:
                self._append_inputs((path,))

        def _append_inputs(self, paths: Iterable[str]) -> None:
            for path in paths:
                if path not in self.input_paths:
                    self.input_paths.append(path)
                    self.input_list.insert(tk.END, path)

        def _clear_inputs(self) -> None:
            if self.running:
                return
            self.input_paths.clear()
            self.input_list.delete(0, tk.END)
            for item in self.tree.get_children():
                self.tree.delete(item)
            self.rows.clear()

        def _choose_output(self) -> None:
            path = filedialog.askdirectory(title="选择输出目录")
            if path:
                self.output_var.set(path)
                self.output_to_source_var.set(False)

        def _append_log(self, text: str) -> None:
            self.log.configure(state="normal")
            self.log.insert(tk.END, text.rstrip() + "\n")
            self.log.see(tk.END)
            self.log.configure(state="disabled")

        def _set_running(self, running: bool) -> None:
            self.running = running
            self.start_button.configure(
                text="停止转码" if running else "开始转码",
                state="normal",
            )

        def _toggle(self) -> None:
            if self.running:
                self._stop()
            else:
                self._start()

        def _start(self) -> None:
            if self.running:
                return
            if not self.input_paths:
                messagebox.showwarning("缺少输入", "请先添加视频文件或目录。")
                return
            try:
                crf = int(self.crf_var.get())
                if not 0 <= crf <= 51:
                    raise ValueError
                workers = self.workers_var.get().strip() or "auto"
                if workers.lower() != "auto" and int(workers) < 1:
                    raise ValueError
            except ValueError:
                messagebox.showerror("参数错误", "CRF 必须为 0-51；并行任务必须为 auto 或正整数。")
                return
            if not self.output_to_source_var.get() and not self.output_var.get().strip():
                messagebox.showerror("参数错误", "请选择输出目录，或勾选与输入文件同文件夹。")
                return
            self._set_running(True)
            self.cancel_event.clear()
            self.progress.configure(value=0)
            self.status_var.set("正在扫描输入文件...")
            self._append_log("开始准备任务")
            output_dir = None if self.output_to_source_var.get() else Path(self.output_var.get()).expanduser()
            args = (list(self.input_paths), output_dir, self.recursive_var.get(), crf, self.preset_var.get(), self.audio_var.get(), self.subtitle_var.get(), self.overwrite_var.get(), workers, ENGINE_CHOICES[self.encoder_var.get()], self.preserve_10bit_var.get())
            threading.Thread(target=self._worker, args=args, daemon=True).start()

        def _stop(self) -> None:
            if self.running and not self.cancel_event.is_set():
                self.cancel_event.set()
                self.start_button.configure(text="正在停止…", state="disabled")
                self.status_var.set("正在停止当前任务，请稍候...")

        def _worker(self, raw_inputs: List[str], output_dir: Optional[Path], recursive: bool, crf: int, preset: str, audio_mode: str, copy_subtitles: bool, overwrite: bool, workers_value: str, encoder_mode: str, preserve_10bit: bool) -> None:
            try:
                ffmpeg = find_binary("ffmpeg")
                ffprobe = find_binary("ffprobe")
                video_encoder, can_fallback = choose_video_encoder(ffmpeg, encoder_mode)
                sources = expand_inputs(raw_inputs, recursive)
                workers, threads = choose_parallelism(workers_value, len(sources))
                used: set[Path] = set(sources)
                jobs = [(source, _target_for(source, output_dir, "_rk3566", used)) for source in sources]
                self.events.put(("prepared", (jobs, workers, threads, video_encoder)))

                def run_job(job: Tuple[Path, Path]) -> Tuple[Path, Path, Optional[Exception]]:
                    source, target = job
                    if self.cancel_event.is_set():
                        return source, target, TranscodeError("用户已停止任务。")

                    def on_progress(fraction: float, name: str) -> None:
                        self.events.put(("progress", (source, fraction, name)))

                    try:
                        try:
                            transcode_one(
                                source,
                                target,
                                ffmpeg=ffmpeg,
                                ffprobe=ffprobe,
                                crf=crf,
                                preset=preset,
                                audio_mode=audio_mode,
                                audio_bitrate="192k",
                                copy_subtitles=copy_subtitles,
                                overwrite=overwrite,
                                dry_run=False,
                                threads=threads,
                                progress_callback=on_progress,
                                cancel_event=self.cancel_event,
                                video_encoder=video_encoder,
                                preserve_10bit=preserve_10bit,
                            )
                        except TranscodeError:
                            if not can_fallback or video_encoder == "libx265":
                                raise
                            transcode_one(
                                source,
                                target,
                                ffmpeg=ffmpeg,
                                ffprobe=ffprobe,
                                crf=crf,
                                preset=preset,
                                audio_mode=audio_mode,
                                audio_bitrate="192k",
                                copy_subtitles=copy_subtitles,
                                overwrite=overwrite,
                                dry_run=False,
                                threads=threads,
                                progress_callback=on_progress,
                                cancel_event=self.cancel_event,
                                video_encoder="libx265",
                                preserve_10bit=preserve_10bit,
                            )
                        return source, target, None
                    except Exception as exc:
                        return source, target, exc

                failures = 0
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [executor.submit(run_job, job) for job in jobs]
                    for future in as_completed(futures):
                        source, target, error = future.result()
                        if error:
                            failures += 1
                        self.events.put(("done", (source, target, error)))
                self.events.put(("finished", (len(sources), failures, self.cancel_event.is_set())))
            except Exception as exc:
                self.events.put(("fatal", str(exc)))

        def _poll_events(self) -> None:
            try:
                while True:
                    kind, payload = self.events.get_nowait()
                    if kind == "prepared":
                        jobs, workers, threads, video_encoder = payload  # type: ignore[misc]
                        self.total = len(jobs)
                        self.completed = 0
                        self.progress_values = {str(source): 0.0 for source, _ in jobs}
                        for source, target in jobs:
                            iid = self.tree.insert("", tk.END, values=(source.name, str(target), "等待"))
                            self.rows[str(source)] = iid
                        self.status_var.set(f"已加入 {self.total} 个文件，{workers} 个并行任务，每任务 {threads} 线程，编码器 {video_encoder}")
                        self._append_log(self.status_var.get())
                    elif kind == "progress":
                        source, fraction, name = payload  # type: ignore[misc]
                        iid = self.rows.get(str(source))
                        if iid:
                            self.tree.set(iid, "status", f"转码 {fraction:.0%}")
                        self.progress_values[str(source)] = fraction
                        overall = (sum(self.progress_values.values()) / self.total * 100) if self.total else 0
                        self.progress.configure(value=overall)
                        self.status_var.set(f"正在处理：{name}（{fraction:.0%}）")
                    elif kind == "done":
                        source, target, error = payload  # type: ignore[misc]
                        iid = self.rows.get(str(source))
                        self.completed += 1
                        self.progress_values[str(source)] = 1.0
                        if iid:
                            self.tree.set(iid, "status", "失败" if error else "完成")
                        if error:
                            self._append_log(f"失败：{source.name}：{error}")
                        else:
                            self._append_log(f"完成：{target}")
                        self.progress.configure(value=(sum(self.progress_values.values()) / self.total * 100) if self.total else 0)
                    elif kind == "finished":
                        total, failures, cancelled = payload  # type: ignore[misc]
                        self._set_running(False)
                        if cancelled:
                            self.status_var.set("已停止")
                        else:
                            self.status_var.set(f"处理结束：成功 {total - failures}，失败 {failures}")
                            messagebox.showinfo("转码完成", self.status_var.get())
                    elif kind == "fatal":
                        self._set_running(False)
                        self.status_var.set("启动失败")
                        messagebox.showerror("无法开始转码", str(payload))
            except Empty:
                pass
            self.root.after(100, self._poll_events)

    root = tk.Tk()
    TranscoderGui(root)
    root.mainloop()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    speed_args = list(sys.argv[1:] if argv is None else argv)
    if speed_args and speed_args[0] == "--watermark-speed-test":
        from watermark_benchmark import run
        destination = speed_args[1] if len(speed_args) > 1 else str(Path(sys.executable).parent / 'GPU-diagnostics' / 'sttn-backends.json')
        return run(sys.modules[__name__], destination)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        return launch_gui()
    if raw_argv[0] == "accompaniment":
        from accompaniment_cli import main as accompaniment_main
        return accompaniment_main(raw_argv[1:], sys.modules[__name__])
    if raw_argv[0] == "lyrics":
        from lyrics_cli import main as lyrics_main
        return lyrics_main(raw_argv[1:], sys.modules[__name__])
    if raw_argv[0] == "pipeline":
        from pipeline_cli import main as pipeline_main
        return pipeline_main(raw_argv[1:], sys.modules[__name__])
    if raw_argv[0] == "diagnose-overlays":
        from overlay_diagnostics_cli import main as diagnostics_main
        return diagnostics_main(raw_argv[1:], sys.modules[__name__])
    if raw_argv[0] == "remove-subtitles":
        from subtitle_removal_cli import main as remove_subtitles_main
        return remove_subtitles_main(raw_argv[1:], sys.modules[__name__])
    if raw_argv[0] == "rename-mv":
        from rename_mv_cli import main as rename_main
        return rename_main(raw_argv[1:], sys.modules[__name__])
    args = make_parser().parse_args(raw_argv)
    if not 0 <= args.crf <= 51:
        _safe_print("错误：--crf 必须在 0 到 51 之间。", file=sys.stderr)
        return 2
    try:
        ffmpeg = find_binary("ffmpeg", args.ffmpeg, required=not args.dry_run)
        # A dry run is useful before FFmpeg is installed; print the conventional
        # executable name in that case and do not attempt to launch it.
        if ffmpeg is None:
            ffmpeg = args.ffmpeg or "ffmpeg"
        ffprobe = find_binary("ffprobe", args.ffprobe, required=not args.dry_run)
        sources = expand_inputs(args.inputs, args.recursive)
        video_encoder, can_fallback = choose_video_encoder(ffmpeg, args.encoder)
        output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
        workers, threads = choose_parallelism(args.workers, len(sources))
        _safe_print(f"并行度：{workers} 个任务，每个任务约 {threads} 个逻辑线程（CPU {os.cpu_count() or 1}）。")
        used: set[Path] = set(sources)
        jobs = [(source, _target_for(source, output_dir, args.suffix, used)) for source in sources]
        failures = 0

        def run_job(job: Tuple[Path, Path]) -> Tuple[Path, Path, Optional[Exception]]:
            source, target = job
            try:
                try:
                    transcode_one(
                        source,
                        target,
                        ffmpeg=ffmpeg,
                        ffprobe=ffprobe,
                        crf=args.crf,
                        preset=args.preset,
                        audio_mode=args.audio_mode,
                        audio_bitrate=args.audio_bitrate,
                        copy_subtitles=args.copy_subtitles,
                        overwrite=args.overwrite,
                        dry_run=args.dry_run,
                        threads=threads,
                        video_encoder=video_encoder,
                        preserve_10bit=args.preserve_10bit,
                    )
                except TranscodeError:
                    if not can_fallback or video_encoder == "libx265":
                        raise
                    transcode_one(
                        source,
                        target,
                        ffmpeg=ffmpeg,
                        ffprobe=ffprobe,
                        crf=args.crf,
                        preset=args.preset,
                        audio_mode=args.audio_mode,
                        audio_bitrate=args.audio_bitrate,
                        copy_subtitles=args.copy_subtitles,
                        overwrite=args.overwrite,
                        dry_run=args.dry_run,
                        threads=threads,
                        video_encoder="libx265",
                        preserve_10bit=args.preserve_10bit,
                    )
                return source, target, None
            except (OSError, TranscodeError) as exc:
                return source, target, exc

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(run_job, job) for job in jobs]
            for future in as_completed(futures):
                source, target, error = future.result()
                if error:
                    failures += 1
                    _safe_print(f"失败：{source}\n  {error}", file=sys.stderr)
                else:
                    _safe_print(f"完成：{target}")
        if failures:
            _safe_print(f"\n处理结束：成功 {len(sources) - failures}，失败 {failures}。", file=sys.stderr)
            return 1
        _safe_print(f"\n处理结束：{len(sources)} 个文件。")
        return 0
    except TranscodeError as exc:
        _safe_print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


