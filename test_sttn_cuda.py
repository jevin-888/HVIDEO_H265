"""Native STTN routing and the sidecar's binary transport contract."""
from io import BytesIO
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rk3566_h265_transcoder as app
from sttn_cuda import CudaSttnSession
from sttn_cuda_worker import read_exact, GpuTelemetry


class TransportTests(unittest.TestCase):
    def test_driver_sampling_reports_actual_average_and_ignores_invalid_data(self):
        import json
        with tempfile.TemporaryDirectory(prefix='h265-gpu-test-') as directory:
            path = Path(directory)/'gpu.json'
            with patch('sttn_cuda_worker.shutil.which', return_value=None):
                telemetry = GpuTelemetry(path)
            telemetry.record('10, 1700, 2100, P0, 85.5')
            telemetry.record('90, 1720, 2110, P0, 130.0')
            telemetry.record('N/A, N/A, N/A, P8, N/A')
            telemetry.record('101, 1, 1, P8, 0')
            metrics = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(metrics['gpu_samples'], 2)
            self.assertEqual(metrics['gpu_utilization_mean_percent'], 50)
            self.assertEqual(metrics['gpu_utilization_peak_percent'], 90)
            self.assertEqual(metrics['gpu_clock_mhz'], 1720)
            self.assertEqual(metrics['pstate'], 'P0')
            telemetry.close()

    def test_partial_reads_and_truncated_payload(self):
        class Partial(BytesIO):
            def read(self, count):
                return super().read(min(count, 3))
        self.assertEqual(read_exact(Partial(b'123456789'), 9), b'123456789')
        with self.assertRaises(EOFError):
            read_exact(Partial(b'123'), 4)

    def test_custom_onnx_never_uses_bundled_cuda_weights(self):
        with patch('sttn_cuda.CudaSttnSession') as cuda, patch.object(app, 'create_session', side_effect=RuntimeError('onnx selected')):
            with self.assertRaisesRegex(RuntimeError, 'onnx selected'):
                app.SttnVideoModel(Path(__file__), compute_engine='gpu')
            cuda.assert_not_called()


@unittest.skipUnless(os.environ.get('H265_CUDA_INTEGRATION') == '1', 'opt-in exact weight/sidecar parity')
class NativeParityTests(unittest.TestCase):
    def test_worker_matches_onnx_across_three_temporal_lengths(self):
        import onnxruntime as ort
        session = CudaSttnSession(app, device='cpu')
        reference = ort.InferenceSession('models/sttn_det_fp32.onnx', providers=['CPUExecutionProvider'])
        rng = np.random.default_rng(11)
        process = session.process
        try:
            for length in (3, 5, 7):
                frames = rng.uniform(-1, 1, (1, length, 3, 240, 432)).astype(np.float32)
                masks = np.zeros((1, length, 1, 240, 432), np.float32)
                masks[:, :, :, 70:100, 140:210] = 1
                feeds = {'frames': frames, 'masks': masks}
                actual = session.run(None, feeds)[0]
                expected = reference.run(None, feeds)[0]
                self.assertLess(float(np.max(np.abs(actual-expected))), 0.001)
        finally:
            session.close()
        self.assertIsNotNone(process.poll())

    def test_concurrent_worker_requests_keep_their_own_outputs(self):
        from concurrent.futures import ThreadPoolExecutor
        session = CudaSttnSession(app, device='cpu')
        rng = np.random.default_rng(23)
        feeds = [{'frames': rng.uniform(-1, 1, (1, 3, 3, 240, 432)).astype(np.float32),
                  'masks': np.zeros((1, 3, 1, 240, 432), np.float32)} for _ in range(2)]
        try:
            expected = [session.run(None, values)[0] for values in feeds]
            with ThreadPoolExecutor(max_workers=2) as executor:
                actual = list(executor.map(lambda values: session.run(None, values)[0], feeds))
            for old, new in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(old, new)
            self.assertGreater(float(np.max(np.abs(actual[0]-actual[1]))), 0.001)
            directory = session.telemetry_directory.name
        finally:
            session.close()
        self.assertFalse(Path(directory).exists())


if __name__ == '__main__':
    unittest.main()
