"""Persistent FP32 CUDA worker for the exact exported STTN weights."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
import shutil
import subprocess
import threading

import numpy as np

WEIGHTS_SHA256 = '7e0fdf2b9cfdb74752a20f728eb9ea17115c0b3b1115022d7fec02c98015038d'


class GpuTelemetry:
    """Optional driver samples, isolated from inference and binary transport."""

    def __init__(self, destination, gpu_index=0):
        self.destination = Path(destination)
        self.process = None
        self.thread = None
        self.count, self.total, self.peak = 0, 0.0, 0.0
        binary = shutil.which('nvidia-smi')
        if not binary:
            return
        try:
            self.process = subprocess.Popen([binary, '-i', str(gpu_index),
                '--query-gpu=utilization.gpu,clocks.sm,memory.used,pstate,power.draw',
                '--format=csv,noheader,nounits', '-l', '1'], stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        except OSError:
            self.close()

    def _run(self):
        try:
            for line in self.process.stdout:
                self.record(line)
        except (OSError, ValueError):
            pass

    def record(self, line):
        fields = [item.strip() for item in line.strip().split(',')]
        if len(fields) != 5:
            return
        try:
            utilization, clock, used = map(float, fields[:3])
            if not 0 <= utilization <= 100:
                return
            self.count += 1
            self.total += utilization
            self.peak = max(self.peak, utilization)
            data = {'gpu_samples': self.count, 'gpu_utilization_percent': utilization,
                    'gpu_utilization_mean_percent': self.total/self.count,
                    'gpu_utilization_peak_percent': self.peak, 'gpu_clock_mhz': clock,
                    'memory_used_mib': used, 'pstate': fields[3], 'sample_unix_time': time.time()}
            try:
                data['power_watts'] = float(fields[4])
            except ValueError:
                pass
            temporary = self.destination.with_suffix('.tmp')
            temporary.write_text(json.dumps(data), encoding='utf-8')
            temporary.replace(self.destination)
        except (OSError, ValueError):
            pass

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            if self.thread is not None:
                self.thread.join(timeout=3)
            if self.process.stdout is not None:
                self.process.stdout.close()


def read_exact(stream, size):
    chunks = []
    while size:
        chunk = stream.read(size)
        if not chunk:
            raise EOFError('Incomplete CUDA frame payload')
        chunks.append(chunk)
        size -= len(chunk)
    return b''.join(chunks)


def load_model(weights, device='cuda'):
    import torch
    # The worker runs Python 3.12 while the EXE bundles Python 3.14 DLLs.
    # Load only this source file; never add the bundle to the DLL/module path.
    import importlib.util
    network_path = Path(__file__).resolve().with_name('sttn_network.py')
    spec = importlib.util.spec_from_file_location('sttn_native_network', network_path)
    network = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(network)
    InpaintGenerator = network.InpaintGenerator
    weights = Path(weights)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError('STTN CUDA weights checksum mismatch')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = InpaintGenerator().eval()
    with np.load(weights, allow_pickle=False) as data:
        state = {key: torch.from_numpy(data[key].copy()) for key in data.files}
    model.load_state_dict(state, strict=True)
    return model.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('weights')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    output = sys.stdout.buffer
    try:
        import torch
        model = load_model(args.weights, args.device)
        device = torch.cuda.get_device_name(0) if args.device == 'cuda' else 'CPU test'
        # Also verify kernels on Pascal: availability alone is insufficient.
        frames = torch.zeros((1, 5, 3, 240, 432), device=args.device)
        masks = torch.zeros((1, 5, 1, 240, 432), device=args.device)
        with torch.inference_mode():
            result = model(frames, masks).cpu().numpy()
        if not np.isfinite(result).all():
            raise RuntimeError('STTN returned non-finite output')
        print(json.dumps({'ready': True, 'device': device, 'torch': torch.__version__}), flush=True)
        if args.benchmark:
            rng = np.random.default_rng(7)
            times = []
            with torch.inference_mode():
                for index in range(8):
                    values = rng.uniform(-1, 1, (1, 5, 3, 240, 432)).astype(np.float32)
                    start = time.perf_counter()
                    result = model(torch.from_numpy(values).to(args.device), masks).cpu().numpy()
                    duration = time.perf_counter() - start
                    times.append(duration)
                    print(json.dumps({'batch': index+1, 'seconds': duration, 'fps': 5/duration, 'finite': bool(np.isfinite(result).all())}), flush=True)
            print(json.dumps({'mean_seconds': sum(times)/len(times), 'mean_fps': 5/(sum(times)/len(times))}), flush=True)
            return
        while True:
            header = sys.stdin.buffer.read(4)
            if not header:
                break
            if len(header) != 4:
                raise EOFError('Incomplete CUDA request header')
            length = struct.unpack('<I', header)[0]
            if not 1 <= length <= 7:
                raise ValueError('Unsupported STTN sequence length')
            pixels = length * 240 * 432
            values = np.frombuffer(read_exact(sys.stdin.buffer, pixels * 3 * 4), np.float32).reshape(1, length, 3, 240, 432).copy()
            mask = np.frombuffer(read_exact(sys.stdin.buffer, pixels * 4), np.float32).reshape(1, length, 1, 240, 432).copy()
            with torch.inference_mode():
                result = model(torch.from_numpy(values).to(args.device), torch.from_numpy(mask).to(args.device)).cpu().numpy()
            if not np.isfinite(result).all():
                raise RuntimeError('STTN returned non-finite output')
            output.write(np.ascontiguousarray(result, dtype=np.float32).tobytes())
            output.flush()
    except Exception as exc:
        print(json.dumps({'ready': False, 'error': str(exc)}, ensure_ascii=True), flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
