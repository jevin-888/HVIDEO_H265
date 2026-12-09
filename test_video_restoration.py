"""Regression coverage; set H265_RESTORE_INTEGRATION=1 for bundled-model/FFmpeg tests."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import rk3566_h265_transcoder as app
from video_restoration import (RealESRGAN, RestorationService, RestoreOptions, RestorationCancelled,
                               ProcessGroup, output_size)
from restoration_models import MODELS
MODEL_FILE = MODELS["general"].file


class RestorationTests(unittest.TestCase):
    def test_sizes_and_validation(self):
        self.assertEqual(output_size(640, 480, "1080p"), (1440, 1080))
        self.assertEqual(output_size(480, 640, "1080p"), (1080, 1440))
        self.assertEqual(output_size(640, 360, "2x"), (1280, 720))
        with self.assertRaises(ValueError):
            output_size(1920, 1080, "4x")
        for settings in (RestoreOptions(strength=float("nan")), RestoreOptions(strength=1.1), RestoreOptions(engine="cuda"), RestoreOptions(model="invalid")):
            with self.assertRaises(ValueError):
                settings.validate()

    def test_registration_and_source_protection(self):
        service = RestorationService(app)
        with patch.object(app, "require_registration", side_effect=app.TranscodeError("unregistered")):
            for action in (lambda: service.preview(Path("x"), RestoreOptions()),
                           lambda: service.export(Path("x"), Path("y.mp4"), RestoreOptions())):
                with self.assertRaisesRegex(app.TranscodeError, "unregistered"):
                    action()
        with patch.object(app, "require_registration"):
            with self.assertRaisesRegex(ValueError, "源视频"):
                service.export(Path("x.mp4"), Path("x.mp4"), RestoreOptions(), overwrite=True)

    def test_cancellation_kills_blocked_pipe(self):
        import sys
        cancel = threading.Event()
        with ProcessGroup(cancel, app._hidden_process_options()) as group:
            proc = group.start([sys.executable, "-c", "import time; time.sleep(30)"], stdout=subprocess.PIPE)
            cancel.set()
            proc.wait(timeout=3)
            self.assertIsNotNone(proc.returncode)

    def test_missing_model_rejected(self):
        with self.assertRaisesRegex(ValueError, "模型"):
            RealESRGAN("missing-restore-model.onnx")


@unittest.skipUnless(os.environ.get("H265_RESTORE_INTEGRATION") == "1", "opt-in real ONNX/FFmpeg integration")
class RealIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = RealESRGAN(MODEL_FILE, "cpu", tile=48, model="general")

    def test_tiling_rgb_and_gpu_parity(self):
        rng = np.random.default_rng(19)
        image = Image.fromarray(rng.integers(0, 256, (55, 71, 3), dtype=np.uint8))
        tiled = np.asarray(self.model.restore(image, (284, 220), 1))
        self.model.tile = 192
        full = np.asarray(self.model.restore(image, (284, 220), 1))
        self.model.tile = 48
        self.assertLess(np.abs(tiled.astype(float)-full).max(), 2)
        self.assertGreater(np.abs(full.astype(float)-np.asarray(image.resize((284, 220)))).mean(), 1)
        gpu = RealESRGAN(MODEL_FILE, "gpu", model="general")
        gpu_result = np.asarray(gpu.restore(image, (284, 220), 1))
        self.assertIn("GPU", gpu.engine_label)
        self.assertLess(np.abs(gpu_result.astype(float)-full).mean(), 0.2)
        print("CPU/GPU mean pixel difference:", np.abs(gpu_result.astype(float)-full).mean())

    def test_heavy_models_routing_gpu_and_tiles(self):
        import gc
        rng = np.random.default_rng(32)
        image = Image.fromarray(rng.integers(0, 256, (35, 39, 3), dtype=np.uint8))
        results = []
        for key in ("detail", "natural"):
            with self.subTest(model=key):
                model = RealESRGAN(MODELS[key].file, "cpu", tile=32, model=key)
                tiled = np.asarray(model.restore(image, (78, 70)))
                model.tile = 192
                full = np.asarray(model.restore(image, (78, 70)))
                self.assertLess(np.abs(tiled.astype(float)-full).mean(), 0.5)
                del model
                gc.collect()
                gpu = RealESRGAN(MODELS[key].file, "gpu", model=key)
                accelerated = np.asarray(gpu.restore(image, (78, 70)))
                self.assertLess(np.abs(accelerated.astype(float)-full).mean(), 0.3)
                results.append(full)
                del gpu
                gc.collect()
                with self.assertRaisesRegex(ValueError, "校验失败"):
                    RealESRGAN(MODELS["general"].file, "cpu", model=key)
        self.assertGreater(np.abs(results[0].astype(float)-results[1]).mean(), 1)

    def test_selected_models_real_preview_export(self):
        service = RestorationService(app)
        with tempfile.TemporaryDirectory(prefix="h265-model-route-") as directory, patch.object(app, "require_registration"):
            source = Path(directory)/"source.mp4"
            subprocess.run([service.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=32x24:rate=2:duration=0.5",
                            "-c:v", "libx264", str(source)], check=True, capture_output=True)
            for key in MODELS:
                labels=[]
                settings=RestoreOptions(model=key, engine="cpu")
                _, result=service.preview(source, settings, engine_callback=labels.append)
                self.assertEqual(result.size, (64,48))
                service.export(source, Path(directory)/(key+".mp4"), settings, engine_callback=labels.append)
                self.assertEqual(len(labels), 2)
                self.assertTrue(all(MODELS[key].name in label for label in labels))

    def test_preview_export_audio_cancel_failure_cleanup(self):
        service = RestorationService(app)
        with tempfile.TemporaryDirectory(prefix="h265-restoration-test-") as directory, patch.object(app, "require_registration"):
            folder = Path(directory)
            source, target = folder / "source.mkv", folder / "output.mp4"
            command = [service.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=4:duration=0.75",
                       "-f", "lavfi", "-i", "sine=frequency=440:duration=0.75", "-f", "lavfi", "-i", "sine=frequency=880:duration=0.75",
                       "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "libx264", "-c:a:0", "aac", "-c:a:1", "pcm_s16le", str(source)]
            subprocess.run(command, check=True, capture_output=True, **app._hidden_process_options())
            before = hashlib.sha256(source.read_bytes()).digest()
            settings = RestoreOptions(engine="cpu", deinterlace=True)
            original, repaired = service.preview(source, settings, seconds=0.25)
            self.assertEqual(repaired.size, (128, 96))
            self.assertEqual(original.size, repaired.size)
            service.export(source, target, settings)
            info = app.probe_media(service.ffprobe, target)
            self.assertEqual((info.width, info.height), (128, 96))
            self.assertEqual(len(info.audio_streams), 2)
            self.assertTrue(all(a.codec_name == "aac" for a in info.audio_streams))
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)
            preserved = target.read_bytes()
            cancel = threading.Event()
            with self.assertRaises(RestorationCancelled):
                service.export(source, target, settings, overwrite=True, cancel_event=cancel,
                               progress_callback=lambda *_: cancel.set())
            self.assertEqual(target.read_bytes(), preserved)
            with patch.object(RealESRGAN, "restore", side_effect=RuntimeError("inference failed")):
                with self.assertRaisesRegex(RuntimeError, "inference failed"):
                    service.export(source, target, settings, overwrite=True)
            self.assertEqual(target.read_bytes(), preserved)
            self.assertFalse(list(folder.glob(".h265-restore-*")))
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)
            print("Real export: 128x96 HEVC, 2 audio tracks; preview/cancel/failure/source preservation PASS")

    def test_silent_sar_rotation_and_variable_framerate(self):
        service = RestorationService(app)
        with tempfile.TemporaryDirectory(prefix="h265-restoration-formats-") as directory, patch.object(app, "require_registration"):
            folder = Path(directory)
            base = folder / "base.mp4"
            subprocess.run([service.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=8:duration=1",
                            "-vf", "setsar=4/3", "-c:v", "libx264", str(base)], check=True, capture_output=True)
            rotated = folder / "rotated.mp4"
            subprocess.run([service.ffmpeg, "-v", "error", "-y", "-i", str(base), "-c", "copy", "-metadata:s:v:0", "rotate=90", str(rotated)], check=True, capture_output=True)
            vfr = folder / "vfr.mp4"
            subprocess.run([service.ffmpeg, "-v", "error", "-y", "-i", str(base), "-vf", "select='not(eq(n,2)+eq(n,5))'",
                            "-fps_mode", "vfr", "-c:v", "libx264", str(vfr)], check=True, capture_output=True)
            for source in (rotated, vfr):
                with self.subTest(source=source.name):
                    info = service.inspect(source)
                    target = folder / (source.stem + "_out.mp4")
                    service.export(source, target, RestoreOptions(size="1x", engine="cpu", denoise="off"))
                    actual = service.inspect(target)
                    self.assertEqual((actual['width'], actual['height']), output_size(info['width'], info['height'], '1x'))
                    self.assertFalse(app.probe_media(service.ffprobe, target).audio_streams)
                    self.assertAlmostEqual(info['duration'], actual['duration'], delta=0.25)


if __name__ == "__main__":
    unittest.main()
