"""Video watermark transport and explicit hardware routing regressions."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageFilter

import rk3566_h265_transcoder as app


class WriterTests(unittest.TestCase):
    def test_partial_writes_keep_every_byte_in_order(self):
        class ShortStream:
            def __init__(self):
                self.data = bytearray()
                self.closed = False

            def write(self, view):
                count = min(7, len(view))
                self.data.extend(view[:count])
                return count

            def close(self):
                self.closed = True

        stream = ShortStream()
        writer = app._VideoFrameWriter(stream)
        frames = [bytes([index]) * 61 for index in range(12)]
        for frame in frames:
            writer.submit(frame)
        writer.finish()
        writer.thread.join(1)
        self.assertEqual(stream.data, b''.join(frames))
        self.assertTrue(stream.closed)
        self.assertFalse(writer.thread.is_alive())

    def test_failed_pipe_is_reported(self):
        class BrokenStream:
            def write(self, view):
                raise BrokenPipeError('encoder failed')

            def close(self):
                pass

        writer = app._VideoFrameWriter(BrokenStream())
        writer.submit(b'frame')
        self.assertTrue(writer.done.wait(2))
        with self.assertRaisesRegex(app.TranscodeError, '编码器提前退出'):
            writer.finish()

    def test_cancel_unblocks_a_full_queue(self):
        entered, release, cancel = threading.Event(), threading.Event(), threading.Event()

        class SlowStream:
            def write(self, view):
                entered.set()
                release.wait(3)
                return len(view)

            def close(self):
                pass

        writer = app._VideoFrameWriter(SlowStream(), cancel)
        try:
            writer.submit(b'one')
            self.assertTrue(entered.wait(2))
            writer.submit(b'two')
            writer.submit(b'three')
            cancel.set()
            with self.assertRaisesRegex(app.TranscodeError, '停止'):
                writer.submit(b'four')
        finally:
            writer.stopped.set()
            release.set()
            writer.thread.join(2)
        self.assertFalse(writer.thread.is_alive())


class RoutingTests(unittest.TestCase):
    def test_old_nvidia_driver_uses_compatible_nvenc_before_qsv(self):
        compat = Path('compatible.exe')
        def can_start(binary, encoder):
            return (binary == str(compat) and encoder == 'hevc_nvenc') or encoder == 'hevc_qsv'
        with patch.object(app, 'find_resource', return_value=compat), patch.object(app, '_encoder_can_start', side_effect=can_start):
            self.assertEqual(app._choose_watermark_encoder('main.exe', 'gpu'), (str(compat), 'hevc_nvenc'))

    def test_explicit_gpu_never_uses_cpu_encoder(self):
        with patch.object(app, '_encoder_can_start', return_value=False), patch.object(app, 'find_resource', return_value=None):
            with self.assertRaisesRegex(app.TranscodeError, 'GPU'):
                app._choose_watermark_encoder('ffmpeg', 'gpu')
            self.assertEqual(app._choose_watermark_encoder('ffmpeg', 'auto'), ('ffmpeg', 'libx265'))
            self.assertEqual(app._choose_watermark_encoder('ffmpeg', 'cpu'), ('ffmpeg', 'libx265'))

    def test_h264_routing_stays_in_requested_codec(self):
        with patch.object(app, 'find_resource', return_value=None):
            for backend in ('nvenc', 'qsv', 'amf'):
                with self.subTest(backend=backend), patch.object(app, '_encoder_can_start',
                        side_effect=lambda binary, encoder: encoder == f'h264_{backend}') as probe:
                    self.assertEqual(app._choose_watermark_encoder('ffmpeg', 'gpu', 'h264'),
                                     ('ffmpeg', f'h264_{backend}'))
                    self.assertTrue(all(call.args[1].startswith('h264_') for call in probe.call_args_list))
            with patch.object(app, '_encoder_can_start', return_value=False):
                self.assertEqual(app._choose_watermark_encoder('ffmpeg', 'auto', 'h264'), ('ffmpeg', 'libx264'))
                self.assertEqual(app._choose_watermark_encoder('ffmpeg', 'cpu', 'h264'), ('ffmpeg', 'libx264'))
                with self.assertRaisesRegex(app.TranscodeError, 'GPU H.264'):
                    app._choose_watermark_encoder('ffmpeg', 'gpu', 'h264')
        with self.assertRaises(app.TranscodeError):
            app._choose_watermark_encoder('ffmpeg', 'cpu', 'invalid')
        with patch.object(app, 'find_resource', return_value=Path('compat.exe')), patch.object(
                app, '_encoder_can_start', side_effect=lambda binary, encoder: binary == 'compat.exe'):
            self.assertEqual(app._choose_watermark_encoder('ffmpeg', 'gpu', 'h264'), ('compat.exe', 'h264_nvenc'))

    def test_h264_hardware_quality_uses_backend_specific_parameters(self):
        self.assertEqual(app._hardware_quality_args('h264_nvenc', 18), ['-rc', 'constqp', '-qp', '20'])
        self.assertEqual(app._hardware_quality_args('h264_qsv', 18), ['-global_quality', '20'])
        self.assertEqual(app._hardware_quality_args('h264_amf', 18), ['-rc', 'cqp', '-qp_i', '20', '-qp_p', '20'])

    def test_short_batches_keep_original_temporal_length(self):
        class Input:
            def __init__(self, name, channels):
                self.name = name
                self.shape = [1, 5, channels, 240, 432]

        class Session:
            def __init__(self):
                self.lengths = []

            def get_inputs(self):
                return [Input('frames', 3), Input('masks', 1)]

            def get_outputs(self):
                return [Input('completed_frames', 3)]

            def run(self, outputs, feeds):
                self.lengths.append(feeds['frames'].shape[1])
                return [np.zeros_like(feeds['frames'])]

        fixed, dynamic = Session(), Session()
        with patch.object(app, 'create_session', side_effect=[(fixed, 'GPU · DirectML'), (dynamic, 'GPU · DirectML')]) as factory:
            model = app.SttnVideoModel(Path(__file__), compute_engine='gpu', fixed_time=5)
            frames = [Image.new('RGB', (80, 60), (40, 80, 120)) for _ in range(5)]
            mask = Image.new('L', (80, 60)); mask.paste(255, (30, 20, 40, 30))
            self.assertEqual(len(model.repair_frames(frames, mask)), 5)
            self.assertEqual(len(model.repair_frames(frames[:2], mask)), 2)
            self.assertEqual(len(model.repair_frames(frames[:1], mask)), 1)
            self.assertEqual(fixed.lengths, [5])
            self.assertEqual(dynamic.lengths, [3, 3])
            self.assertEqual(factory.call_count, 2)
            self.assertEqual(factory.call_args_list[0].kwargs['free_dimensions'], {'time': 5})


class RgbCropTests(unittest.TestCase):
    def test_timed_references_cannot_reintroduce_same_watermark(self):
        from types import SimpleNamespace
        class Session:
            def get_inputs(self):
                return [SimpleNamespace(name='frames', shape=[1, 'time', 3, 240, 432]),
                        SimpleNamespace(name='masks', shape=[1, 'time', 1, 240, 432])]
            def get_outputs(self):
                return [SimpleNamespace(name='completed_frames')]
            def run(self, outputs, feeds):
                self.feeds = feeds
                # Simulate attention copying visible reference pixels.
                visible = feeds['frames'] * (1 - feeds['masks']) - feeds['masks']
                return [np.repeat(visible[:, :1], feeds['frames'].shape[1], axis=1)]
        session = Session()
        with patch.object(app, 'create_session', return_value=(session, 'CPU')):
            model = app.SttnVideoModel(Path(__file__), compute_engine='cpu')
        frame = Image.new('RGB', (432, 240), 'black')
        frame.paste('white', (180, 90, 220, 110))
        mask = Image.new('L', frame.size)
        mask.paste(255, (175, 85, 225, 115))
        original = frame.tobytes()
        repaired = model.repair_frames([frame]*5, mask, reference_frames=(frame, frame))
        self.assertEqual(len(repaired), 5)
        self.assertEqual(session.feeds['frames'].shape[1], 7)
        np.testing.assert_array_equal(session.feeds['masks'][0, 0], session.feeds['masks'][0, 1])
        np.testing.assert_array_equal(session.feeds['masks'][0, -1], session.feeds['masks'][0, -2])
        self.assertEqual(repaired[2].getpixel((200, 100)), (0, 0, 0))
        self.assertEqual(frame.tobytes(), original)

    def test_raw_crop_matches_full_images_at_edges_cuts_and_references(self):
        class Session:
            def __init__(self):
                self.feeds = []

            def get_inputs(self):
                from types import SimpleNamespace
                return [SimpleNamespace(name='frames', shape=[1, 'time', 3, 240, 432]),
                        SimpleNamespace(name='masks', shape=[1, 'time', 1, 240, 432])]

            def get_outputs(self):
                from types import SimpleNamespace
                return [SimpleNamespace(name='completed_frames')]

            def run(self, outputs, feeds):
                self.feeds.append({key: value.copy() for key, value in feeds.items()})
                values = feeds['frames']
                return [values * 0.3 + feeds['masks'] * 0.4 + values.mean(axis=1, keepdims=True) * 0.2]

        rng = np.random.default_rng(42)
        for size, rectangle in (((1280, 720), (610, 360, 650, 390)),
                                ((640, 360), (0, 0, 45, 25)),
                                ((640, 360), (590, 330, 640, 360)),
                                ((80, 60), (0, 0, 80, 60))):
            for length in (1, 5):
                with self.subTest(size=size, rectangle=rectangle, length=length):
                    frames = []
                    for index in range(length):
                        # Force a scene cut while retaining changing pixel detail.
                        values = rng.integers(0, 20, (size[1], size[0], 3), dtype=np.uint8)
                        values += 30 if index < 2 else 210
                        frames.append(Image.fromarray(values))
                    mask = Image.new('L', size)
                    mask.paste(255, rectangle)
                    mask = mask.filter(ImageFilter.GaussianBlur(3))
                    references = (frames[0].copy(), frames[-1].copy())
                    original_bytes = [frame.tobytes() for frame in frames]
                    session = Session()
                    with patch.object(app, 'create_session', return_value=(session, 'CPU')):
                        model = app.SttnVideoModel(Path(__file__), compute_engine='cpu')
                    expected = [frame.tobytes() for frame in model.repair_frames(frames, mask, reference_frames=references)]
                    reference_feeds = session.feeds
                    session.feeds = []
                    actual = model.repair_rgb_frames(original_bytes, size, mask, reference_frames=references)
                    self.assertEqual([bytes(frame) for frame in actual], expected)
                    self.assertEqual(len(session.feeds), len(reference_feeds))
                    for old, new in zip(reference_feeds, session.feeds, strict=True):
                        np.testing.assert_array_equal(old['frames'], new['frames'])
                        np.testing.assert_array_equal(old['masks'], new['masks'])
                    self.assertEqual([frame.tobytes() for frame in frames], original_bytes)

    def test_incomplete_rgb_frame_is_rejected(self):
        model = object.__new__(app.SttnVideoModel)
        with self.assertRaisesRegex(app.TranscodeError, '数据不完整'):
            model.repair_rgb_frames([b'incomplete'], (80, 60), Image.new('L', (80, 60), 255))


class OrderedPipelineTests(unittest.TestCase):
    def test_concurrent_batches_publish_in_order_and_propagate_error(self):
        first_entered, second_finished, release_first = threading.Event(), threading.Event(), threading.Event()

        class Model:
            def repair_rgb_frames(self, frames, size, mask, reference_frames):
                if frames[0] == b'first':
                    first_entered.set()
                    release_first.wait(2)
                elif frames[0] == b'error':
                    raise app.TranscodeError('inference failed')
                else:
                    second_finished.set()
                return list(frames)

        pipeline = app._OrderedFramePipeline(Model(), (1, 1), None)
        try:
            pipeline.submit([b'first'], (None, None))
            self.assertTrue(first_entered.wait(1))
            pipeline.submit([b'second'], (None, None))
            self.assertTrue(second_finished.wait(1), 'Next batch did not run concurrently')
            with self.assertRaisesRegex(app.TranscodeError, '队列已满'):
                pipeline.submit([b'third'], (None, None))
            release_first.set()
            self.assertEqual(pipeline.take(), [b'first'])
            self.assertEqual(pipeline.take(), [b'second'])
            pipeline.submit([b'error'], (None, None))
            with self.assertRaisesRegex(app.TranscodeError, 'inference failed'):
                pipeline.take()
        finally:
            release_first.set()
            pipeline.close()
        self.assertFalse(any(thread.name.startswith('watermark-prepare') for thread in threading.enumerate()))

    def test_cancel_retains_no_pending_batches(self):
        cancel = threading.Event()
        class Model:
            def repair_rgb_frames(self, frames, size, mask, reference_frames):
                return list(frames)
        pipeline = app._OrderedFramePipeline(Model(), (1, 1), None, cancel)
        try:
            pipeline.submit([b'first'], (None, None))
            cancel.set()
            with self.assertRaisesRegex(app.TranscodeError, '停止'):
                pipeline.take()
            with self.assertRaisesRegex(app.TranscodeError, '停止'):
                pipeline.submit([b'second'], (None, None))
        finally:
            pipeline.close()
        self.assertFalse(pipeline.pending)


@unittest.skipUnless(os.environ.get('H265_WATERMARK_INTEGRATION') == '1', 'opt-in real STTN/FFmpeg integration')
class RealVideoTests(unittest.TestCase):
    def test_gpu_export_preserves_frames_audio_and_source_and_cleans_cancel(self):
        ffmpeg, ffprobe = app.find_binary('ffmpeg'), app.find_binary('ffprobe')
        with tempfile.TemporaryDirectory(prefix='h265-watermark-test-') as folder, patch.object(app, 'require_registration'):
            folder = Path(folder)
            source = folder / 'source.mp4'
            subprocess.run([ffmpeg, '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=s=320x180:r=12:d=1',
                            '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1', '-f', 'lavfi', '-i', 'sine=frequency=660:duration=1',
                            '-map', '0:v', '-map', '1:a', '-map', '2:a', '-c:v', 'libx264', '-c:a', 'aac', str(source)], check=True,
                           **app._hidden_process_options())
            before = hashlib.sha256(source.read_bytes()).digest()
            target = folder / 'output.mp4'
            options = dict(ffmpeg=ffmpeg, ffprobe=ffprobe, rectangle=(170, 90, 220, 115),
                           model_path=app.find_resource('models/sttn_det_fp32.onnx'), model_kind='sttn', compute_engine='gpu')
            labels = []
            app.remove_watermark_video(source, target, engine_callback=labels.append, **options)
            self.assertIn('GPU', labels[-1])
            self.assertNotIn('CPU H.265', labels[-1])
            metadata = app.probe_media(ffprobe, target)
            self.assertEqual((metadata.width, metadata.height), (320, 180))
            self.assertEqual(metadata.video_codec, 'hevc')
            self.assertEqual(len(metadata.audio_streams), 2)
            frames = subprocess.run([ffprobe, '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
                                     'stream=nb_read_frames', '-of', 'default=nw=1:nk=1', str(target)], capture_output=True, text=True, check=True,
                                    **app._hidden_process_options())
            self.assertEqual(int(frames.stdout.strip()), 12)
            for media in (source, target):
                audio = subprocess.run([ffmpeg, '-v', 'error', '-i', str(media), '-map', '0:a', '-c', 'copy', '-f', 'streamhash', '-'],
                                       capture_output=True, check=True, **app._hidden_process_options()).stdout
                if media == source:
                    original_audio = audio
                else:
                    self.assertEqual(audio, original_audio)
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)
            self.assertFalse(list(folder.glob('.*')))
            import json
            metrics = json.loads(target.with_suffix('.performance.json').read_text(encoding='utf-8'))
            self.assertEqual(metrics['state'], 'complete')
            self.assertEqual(metrics['frames_written'], 12)
            self.assertGreater(metrics['fps'], 0)
            self.assertGreater(metrics['model_seconds']['inference'], 0)
            # Exercise the production two-stage path with real ONNX inference
            # serialized like the CUDA sidecar; this host has no NVIDIA GPU.
            original_model = app.SttnVideoModel
            def pipelined_model(*args, **kwargs):
                kwargs['fixed_time'] = None
                model = original_model(*args, **kwargs)
                original_session = model.session
                class SerializedSession:
                    def __init__(self):
                        self.lock = threading.Lock()
                    def run(self, outputs, feeds):
                        with self.lock:
                            return original_session.run(outputs, feeds)
                model.session = SerializedSession()
                model.engine_label = 'GPU · CUDA'
                return model
            pipeline_output = folder / 'pipeline.mp4'
            with patch.object(app, 'SttnVideoModel', side_effect=pipelined_model):
                app.remove_watermark_video(source, pipeline_output, **options)
            pipeline_metrics = json.loads(pipeline_output.with_suffix('.performance.json').read_text(encoding='utf-8'))
            self.assertEqual(pipeline_metrics['cuda_pipeline_depth'], 2)
            self.assertEqual(pipeline_metrics['frames_written'], 12)
            def decoded_hash(path):
                return subprocess.run([ffmpeg, '-v', 'error', '-i', str(path), '-map', '0:v', '-f', 'hash', '-hash', 'sha256', '-'],
                                      capture_output=True, check=True, **app._hidden_process_options()).stdout
            self.assertEqual(decoded_hash(target), decoded_hash(pipeline_output))
            with patch.object(app, 'SttnVideoModel', side_effect=pipelined_model):
                # Drain repaired batches before passing clean interval frames.
                intervals = ((0, 3), (7, 10))
                ordered = folder / 'interval-pipeline.mp4'
                app.remove_watermark_video(source, ordered, watermark_intervals=intervals, **options)
            sequential = folder / 'interval-sequential.mp4'
            app.remove_watermark_video(source, sequential, watermark_intervals=intervals, **options)
            self.assertEqual(decoded_hash(ordered), decoded_hash(sequential))
            cancel = threading.Event()
            with self.assertRaisesRegex(app.TranscodeError, '停止'):
                app.remove_watermark_video(source, target, overwrite=True, cancel_event=cancel,
                                           progress_callback=lambda *_: cancel.set(), **options)
            self.assertFalse(list(folder.glob('.*')))
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)
            self.assertTrue(target.is_file())
            target_hash = hashlib.sha256(target.read_bytes()).digest()
            # A failed encoder must retain the previous successful result.
            with patch.object(app, '_choose_watermark_encoder', return_value=(ffmpeg, 'hevc_qsv')), \
                 patch.object(app, '_hardware_quality_args', return_value=['-invalid-watermark-encoding-option', '1']):
                with self.assertRaises(app.TranscodeError):
                    app.remove_watermark_video(source, target, overwrite=True, watermark_intervals=(), **options)
            self.assertEqual(hashlib.sha256(target.read_bytes()).digest(), target_hash)
            self.assertFalse(list(folder.glob('.*')))


if __name__ == '__main__':
    unittest.main()
