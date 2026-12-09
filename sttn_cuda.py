"""An ONNX-compatible session interface for the existing CUDA Python runtime."""
from pathlib import Path
import json
import struct
import subprocess
import threading
import time
import tempfile
from types import SimpleNamespace

import numpy as np


class CudaSttnSession:
    def __init__(self, app, *, device='cuda'):
        self.process = None
        self.lock = threading.Lock()
        self.run_timing = threading.local()
        self.telemetry_directory = None
        self.telemetry = None
        roots = [Path(app.__file__).resolve().parent]
        if getattr(app.sys, 'frozen', False):
            roots.insert(0, Path(app.sys.executable).resolve().parent)
        python = next((root/'lyrics-runtime'/'python.exe' for root in roots if (root/'lyrics-runtime'/'python.exe').is_file()), None)
        worker = app.find_resource('sttn_cuda_worker.py')
        network = app.find_resource('sttn_network.py')
        weights = app.find_resource('models/sttn_cuda_weights.npz')
        if python is None or worker is None or network is None or weights is None:
            raise RuntimeError('缺少本地 CUDA 运行库或 STTN 权重')
        from lyrics import _sidecar_environment, _sidecar_dll_search
        self.telemetry_directory = tempfile.TemporaryDirectory(prefix='h265-cuda-metrics-')
        self.telemetry_path = Path(self.telemetry_directory.name)/'gpu.json'
        command = [str(python), '-B', str(worker), str(weights), '--device', device]
        with _sidecar_dll_search():
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                            env=_sidecar_environment(), cwd=str(python.parent), **app._hidden_process_options())
        ready = []
        def handshake():
            try:
                ready.append(json.loads(self.process.stdout.readline()))
            except Exception as exc:
                ready.append({'ready': False, 'error': str(exc)})
        thread = threading.Thread(target=handshake, daemon=True)
        thread.start()
        thread.join(45)
        if thread.is_alive() or not ready or not ready[0].get('ready'):
            self.close()
            detail = ready[0].get('error') if ready else 'CUDA 初始化超时'
            raise RuntimeError(detail)
        self.device = ready[0]['device']
        if device == 'cuda':
            from sttn_cuda_worker import GpuTelemetry
            self.telemetry = GpuTelemetry(self.telemetry_path)

    def gpu_metrics(self):
        try:
            return json.loads(self.telemetry_path.read_text(encoding='utf-8'))
        except (OSError, ValueError, AttributeError):
            return {}

    def get_inputs(self):
        return [SimpleNamespace(name='frames', shape=[1, 'time', 3, 240, 432]),
                SimpleNamespace(name='masks', shape=[1, 'time', 1, 240, 432])]

    def get_outputs(self):
        return [SimpleNamespace(name='completed_frames')]

    def run(self, names, feeds):
        from sttn_cuda_worker import read_exact
        frames = np.ascontiguousarray(feeds['frames'], dtype=np.float32)
        masks = np.ascontiguousarray(feeds['masks'], dtype=np.float32)
        length = frames.shape[1]
        if frames.shape != (1, length, 3, 240, 432) or masks.shape != (1, length, 1, 240, 432) or not 1 <= length <= 7:
            raise ValueError('STTN CUDA 输入接口不兼容')
        queued = time.perf_counter()
        with self.lock:
            self.run_timing.wait_seconds = time.perf_counter() - queued
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError('CUDA worker 已退出')
            try:
                self.process.stdin.write(struct.pack('<I', length))
                self.process.stdin.write(frames.tobytes())
                self.process.stdin.write(masks.tobytes())
                self.process.stdin.flush()
                result = np.frombuffer(read_exact(self.process.stdout, frames.nbytes), np.float32).reshape(frames.shape).copy()
            except (OSError, EOFError) as exc:
                raise RuntimeError('CUDA 修复进程异常退出') from exc
        if not np.isfinite(result).all():
            raise RuntimeError('CUDA 修复返回无效数据')
        return [result]

    def close(self):
        if getattr(self, 'telemetry', None) is not None:
            self.telemetry.close()
            self.telemetry = None
        process, self.process = getattr(self, 'process', None), None
        if process is None:
            if self.telemetry_directory is not None:
                self.telemetry_directory.cleanup()
                self.telemetry_directory = None
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                stream.close()
        if self.telemetry_directory is not None:
            self.telemetry_directory.cleanup()
            self.telemetry_directory = None

    def __del__(self):
        self.close()
