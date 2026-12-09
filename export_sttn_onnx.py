#!/usr/bin/env python3
"""Export the mask-driven STTN generator to a CPU-friendly ONNX model.

This is a build-time utility. PyTorch is not required by the packaged app.
The network layout follows researchmm/STTN and the sttn-det integration from
YaoFANGUK/video-subtitle-remover. The released checkpoint is loaded with
``weights_only=True`` before export.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch


MODEL_WIDTH = 432
MODEL_HEIGHT = 240
EXPORT_TIME = 5
EXPECTED_CHECKPOINT_SHA256 = "25B0C2C30042D82EFD1893BD42EC726764262D94115393A1718F8D65D2A7817B"
SOURCE_COMMIT = "e109b9ddc1d0e8f153199dfa05c1d767546906d8"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


from sttn_network import InpaintGenerator


def export(checkpoint: Path, output: Path) -> None:
    actual_hash = sha256(checkpoint)
    if actual_hash != EXPECTED_CHECKPOINT_SHA256:
        raise SystemExit(f"Checkpoint checksum mismatch: {actual_hash}")
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if set(checkpoint_data) != {"netG"}:
        raise SystemExit(f"Unexpected checkpoint keys: {sorted(checkpoint_data)}")
    model = InpaintGenerator().eval()
    missing, unexpected = model.load_state_dict(checkpoint_data["netG"], strict=True)
    if missing or unexpected:
        raise SystemExit(f"State mismatch: missing={missing}, unexpected={unexpected}")

    torch.manual_seed(7)
    frames = torch.rand(1, EXPORT_TIME, 3, MODEL_HEIGHT, MODEL_WIDTH) * 2.0 - 1.0
    masks = torch.zeros(1, EXPORT_TIME, 1, MODEL_HEIGHT, MODEL_WIDTH)
    masks[:, :, :, 170:205, 120:310] = 1.0
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        expected = model(frames, masks).cpu().numpy()
        torch.onnx.export(
            model,
            (frames, masks),
            str(output),
            input_names=["frames", "masks"],
            output_names=["completed_frames"],
            dynamic_axes={
                "frames": {1: "time"},
                "masks": {1: "time"},
                "completed_frames": {1: "time"},
            },
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )

    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    metadata = {
        "model": "STTN mask-driven video inpainting",
        "source_repository": "https://github.com/YaoFANGUK/video-subtitle-remover",
        "source_commit": SOURCE_COMMIT,
        "source_checkpoint_sha256": actual_hash,
        "upstream_repository": "https://github.com/researchmm/STTN",
        "input_range": "frames=-1..1; masks=0..1",
        "input_layout": "N,T,C,H,W",
        "model_canvas": f"{MODEL_WIDTH}x{MODEL_HEIGHT}",
    }
    del graph.metadata_props[:]
    for key, value in metadata.items():
        prop = graph.metadata_props.add()
        prop.key = key
        prop.value = value
    onnx.save(graph, str(output))

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"frames": frames.numpy(), "masks": masks.numpy()})[0]
    max_error = float(np.max(np.abs(expected - actual)))
    if max_error > 2e-4:
        raise SystemExit(f"ONNX numeric check failed: max error {max_error:.8f}")
    for time_count in (3, 7):
        dynamic_frames = frames[:, :1].repeat(1, time_count, 1, 1, 1).numpy()
        dynamic_masks = masks[:, :1].repeat(1, time_count, 1, 1, 1).numpy()
        result = session.run(None, {"frames": dynamic_frames, "masks": dynamic_masks})[0]
        if result.shape != (1, time_count, 3, MODEL_HEIGHT, MODEL_WIDTH):
            raise SystemExit(f"Dynamic time check failed for T={time_count}: {result.shape}")
    print(f"Exported {output} ({output.stat().st_size:,} bytes)")
    print(f"SHA-256 {sha256(output)}")
    print(f"PyTorch/ONNX max error {max_error:.8f}; dynamic T=3/5/7 verified")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
