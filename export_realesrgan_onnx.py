"""Export verified Real-ESRGAN v0.2.5.0 general-x4v3 weights (build only).

SRVGG architecture adapted from xinntao/Real-ESRGAN (BSD-3-Clause).
Copyright (c) 2021, Xintao Wang. All rights reserved.
See licenses/Real-ESRGAN-BSD-3-Clause.txt and licenses/MODEL-SOURCES.txt.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

CHECKPOINT_SHA256 = "8DC7EDB9AC80CCDC30C3A5DCA6616509367F05FBC184AD95B731F05BECE96292"


class SRVGGNetCompact(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.ModuleList([nn.Conv2d(3, 64, 3, 1, 1), nn.PReLU(64)])
        for _ in range(32):
            self.body.extend([nn.Conv2d(64, 64, 3, 1, 1), nn.PReLU(64)])
        self.body.append(nn.Conv2d(64, 48, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(4)

    def forward(self, image):
        result = image
        for layer in self.body:
            result = layer(result)
        return self.upsampler(result) + F.interpolate(image, scale_factor=4, mode="nearest")


class ResidualDenseBlock(nn.Module):
    """BasicSR RRDB architecture, Apache-2.0; see bundled license."""
    def __init__(self):
        super().__init__()
        for index in range(1, 6):
            setattr(self, f"conv{index}", nn.Conv2d(64 + (index-1)*32, 64 if index == 5 else 32, 3, 1, 1))

    def forward(self, value):
        features = [value]
        for index in range(1, 5):
            features.append(F.leaky_relu(getattr(self, f"conv{index}")(torch.cat(features, 1)), 0.2))
        return value + self.conv5(torch.cat(features, 1)) * 0.2


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = ResidualDenseBlock(), ResidualDenseBlock(), ResidualDenseBlock()

    def forward(self, value):
        return value + self.rdb3(self.rdb2(self.rdb1(value))) * 0.2


class RRDBNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_first = nn.Conv2d(3, 64, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB() for _ in range(23)])
        self.conv_body = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(self, image):
        feature = self.conv_first(image)
        feature = feature + self.conv_body(self.body(feature))
        feature = F.leaky_relu(self.conv_up1(F.interpolate(feature, scale_factor=2, mode="nearest")), 0.2)
        feature = F.leaky_relu(self.conv_up2(F.interpolate(feature, scale_factor=2, mode="nearest")), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(feature), 0.2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=("general", "detail", "natural"), default="general")
    args = parser.parse_args()
    from restoration_models import MODELS
    spec = MODELS[args.model]
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest().upper() != spec.checkpoint_sha256:
        raise ValueError("Real-ESRGAN checkpoint checksum mismatch")
    torch.set_num_threads(4)
    model = (SRVGGNetCompact() if args.model == "general" else RRDBNet()).eval()
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights.get("params_ema", weights.get("params")), strict=True)
    torch.manual_seed(7)
    sample = torch.rand(1, 3, 24, 32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, sample, str(args.output), opset_version=17, dynamo=False,
                          input_names=["image"], output_names=["restored"],
                          dynamic_axes={"image": {2: "height", 3: "width"},
                                        "restored": {2: "height4", 3: "width4"}})
    graph = onnx.load(str(args.output))
    onnx.helper.set_model_props(graph, {"model": spec.name, "scale": "4",
                                      "checkpoint_sha256": spec.checkpoint_sha256})
    onnx.checker.check_model(graph)
    onnx.save(graph, str(args.output))
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    for size in [(24, 32), (31, 27)]:
        sample = torch.rand(1, 3, *size)
        with torch.no_grad():
            expected = model(sample).numpy()
        actual = session.run(["restored"], {"image": sample.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)
    print("Verified PyTorch/ONNX dynamic-size parity; SHA256=" + hashlib.sha256(args.output.read_bytes()).hexdigest().upper())


if __name__ == "__main__":
    main()
