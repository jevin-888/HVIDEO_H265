"""Image preservation and explicit engine selection regression tests."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock
from PIL import Image
import rk3566_h265_transcoder as app
import inference_engine as engine


class ImageTests(unittest.TestCase):
    def test_formats_alpha_orientation_and_source_protection(self):
        with tempfile.TemporaryDirectory(prefix="h265-image-test-") as folder, patch.object(app, 'require_registration'), patch.object(app, 'SttnVideoModel') as factory:
            factory.return_value.repair_frames.side_effect = lambda frames, mask: frames
            folder = Path(folder)
            for suffix in app.IMAGE_FORMATS:
                image = Image.new('RGB', (80, 60), (40, 80, 120))
                if suffix in ('.png', '.webp', '.tif', '.tiff'):
                    image.putalpha(Image.new('L', image.size, 123))
                source = folder / ('source' + suffix)
                image.save(source)
                before = hashlib.sha256(source.read_bytes()).digest()
                target = folder / ('output' + suffix)
                mask = Image.new('L', image.size, 255)
                app.remove_watermark_image(source, target, painted_mask=mask, model_path=Path('unused'))
                with Image.open(target) as output:
                    self.assertEqual(output.size, image.size)
                    self.assertEqual(output.format, app.IMAGE_FORMATS[suffix])
                    if image.mode == 'RGBA':
                        self.assertEqual(output.getchannel('A').getextrema(), (123, 123))
                    output.close()
                self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)
                with self.assertRaises(app.TranscodeError):
                    app.remove_watermark_image(source, source, painted_mask=mask, model_path=Path('unused'), overwrite=True)
                with self.assertRaises(app.TranscodeError):
                    app.remove_watermark_image(source, target, painted_mask=mask, model_path=Path('unused'))
            source = folder / 'rotated.jpg'
            exif = Image.Exif(); exif[274] = 6
            Image.new('RGB', (80, 60)).save(source, exif=exif)
            oriented = app.load_still_image(source)
            self.assertEqual(oriented.size, (60, 80))
            self.assertNotIn(274, oriented.getexif())

    def test_animated_input_and_empty_mask_rejected(self):
        with tempfile.TemporaryDirectory(prefix="h265-image-test-") as folder, patch.object(app, 'require_registration'):
            source = Path(folder) / 'animated.webp'
            Image.new('RGB', (32, 32), 'red').save(source, save_all=True, append_images=[Image.new('RGB', (32, 32), 'blue')], duration=100)
            with self.assertRaises(app.TranscodeError):
                app.load_still_image(source)
            source = Path(folder) / 'still.png'; Image.new('RGB', (32, 32)).save(source)
            with self.assertRaises(app.TranscodeError):
                app.image_watermark_preview(source, painted_mask=Image.new('L', (32, 32)), model_path=Path('unused'))

    def test_registration_required_for_images(self):
        with patch.object(app, 'registration') as registration:
            registration.return_value.require.side_effect = RuntimeError('unregistered')
            for method, args in [(app.image_watermark_preview, (Path('x.png'),)), (app.remove_watermark_image, (Path('x.png'), Path('y.png')))]:
                with self.assertRaisesRegex(app.TranscodeError, 'unregistered'):
                    method(*args, painted_mask=None, model_path=Path('unused'))


class EngineTests(unittest.TestCase):
    def test_gpu_does_not_silently_become_cpu(self):
        with patch.object(engine.ort, 'get_available_providers', return_value=['CPUExecutionProvider']):
            with self.assertRaisesRegex(RuntimeError, 'GPU'):
                engine.create_session('unused', 'gpu')
        cpu = MagicMock(); cpu.get_providers.return_value = ['CPUExecutionProvider']
        with patch.object(engine.ort, 'get_available_providers', return_value=['DmlExecutionProvider', 'CPUExecutionProvider']), patch.object(engine.ort, 'InferenceSession', return_value=cpu):
            with self.assertRaisesRegex(RuntimeError, 'GPU'):
                engine.create_session('unused', 'gpu')
            session, label = engine.create_session('unused', 'auto')
            self.assertEqual(label, 'CPU')

    def test_gpu_video_encoder_requires_hardware(self):
        with patch.object(app, '_encoder_can_start', return_value=False):
            self.assertEqual(app.choose_video_encoder('ffmpeg', 'auto'), ('libx265', False))
            with self.assertRaisesRegex(app.TranscodeError, 'GPU'):
                app.choose_video_encoder('ffmpeg', 'gpu')


if __name__ == '__main__':
    unittest.main()
