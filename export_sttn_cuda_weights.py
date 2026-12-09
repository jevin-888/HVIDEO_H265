"""Extract the exact verified STTN ONNX initializers for native inference."""
import hashlib
from pathlib import Path

import numpy as np
import onnx


def export(model=Path('models/sttn_det_fp32.onnx'), target=Path('models/sttn_cuda_weights.npz')):
    if hashlib.sha256(model.read_bytes()).hexdigest() != '90a3e8d7858e62f4db7228cecfba7446ebce1fa74a516de2fe40a8d8b1ba2166':
        raise ValueError('Unexpected STTN model checksum')
    graph = onnx.load(str(model))
    weights = {item.name: onnx.numpy_helper.to_array(item) for item in graph.graph.initializer}
    if len(weights) != 112:
        raise ValueError('Unexpected STTN weight interface')
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **weights)
    print(hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    export()
