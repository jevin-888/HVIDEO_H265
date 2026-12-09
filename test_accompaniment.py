"""Accompaniment contracts, timeline, atomic export, CPU/DirectML real inference."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import rk3566_h265_transcoder as app
from accompaniment import (AccompanimentOptions, AccompanimentService, MDXInstrumental,
                           CHUNK, FFT_SIZE, MODEL_FILE, SAMPLE_RATE, plan_jobs,
                           stable_audio_filter)
from video_restoration import RestorationCancelled


class ContractTests(unittest.TestCase):
    def test_options_and_collisions(self):
        for option in (AccompanimentOptions('cuda'), AccompanimentOptions(audio_track=0), AccompanimentOptions(audio_track=100)):
            with self.assertRaises(ValueError):
                option.validate()
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d)/'a.mp4', Path(d)/'a.mkv', Path(d)/'a_karaoke.mp4']
            jobs = plan_jobs(paths, d)
            self.assertEqual(len({t for _, t in jobs}), 3)
            self.assertFalse(set(paths) & {t for _, t in jobs})

    def test_stable_audio_filter_does_not_correct_the_clock(self):
        value = stable_audio_filter(44100, 12.5)
        self.assertIn('async=0', value)
        self.assertNotIn('async=1', value)
        self.assertIn('atrim=duration=12.500000', value)

    def test_stft_layout_and_sample_alignment(self):
        model = MDXInstrumental.__new__(MDXInstrumental)
        model.window = (0.5-0.5*np.cos(2*np.pi*np.arange(FFT_SIZE)/FFT_SIZE)).astype(np.float32)
        time = np.arange(CHUNK)/SAMPLE_RATE
        wave = np.stack((0.3*np.sin(2*np.pi*440*time), 0.2*np.sin(2*np.pi*1000*time))).astype(np.float32)
        spectrum = model.stft(wave)
        output = model.istft(spectrum)
        self.assertEqual(spectrum.shape, (1, 4, 2560, 256))
        self.assertEqual(output.shape, wave.shape)
        self.assertLess(float(np.abs(output[:, 10000:-10000]-wave[:, 10000:-10000]).max()), 1e-4)

    def test_registered_entry_and_source_protection(self):
        service = AccompanimentService(app)
        with patch.object(app, 'require_registration', side_effect=app.TranscodeError('unregistered')):
            with self.assertRaisesRegex(app.TranscodeError, 'unregistered'):
                service.export('x.mp4', 'y.mp4')
        with patch.object(app, 'require_registration'):
            with self.assertRaisesRegex(ValueError, '源视频'):
                service.export('x.mp4', 'x.mp4', overwrite=True)


@unittest.skipUnless(os.environ.get('H265_ACCOMPANIMENT_INTEGRATION') == '1', 'opt-in real model tests')
class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = MDXInstrumental(app.find_resource(MODEL_FILE), 'cpu')
        cls.service = AccompanimentService(app)
        cls.service.model = cls.model
        cls.service.model_settings = ('cpu', False)

    def make_source(self, folder, silent=False):
        source = folder/'source.mkv'
        command = [self.service.ffmpeg, '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=64x48:rate=4:duration=0.8']
        if not silent:
            command += ['-f', 'lavfi', '-i', 'sine=frequency=440:duration=0.8', '-f', 'lavfi', '-i', 'sine=frequency=880:duration=0.8', '-map', '0:v', '-map', '1:a', '-map', '2:a']
        command += ['-c:v', 'libx264', '-c:a', 'pcm_s16le', str(source)]
        subprocess.run(command, check=True, capture_output=True, **app._hidden_process_options())
        return source

    def test_actual_cpu_gpu_parity(self):
        time = np.arange(CHUNK)/SAMPLE_RATE
        wave = np.stack((0.2*np.sin(2*np.pi*440*time), 0.2*np.sin(2*np.pi*880*time))).astype(np.float32)
        cpu = self.model.infer(wave)
        gpu_model = MDXInstrumental(app.find_resource(MODEL_FILE), 'gpu')
        gpu = gpu_model.infer(wave)
        self.assertIn('GPU', gpu_model.engine_label)
        self.assertLess(float(np.abs(cpu-gpu).mean()), 0.001)
        self.assertGreater(float(np.abs(cpu-wave).mean()), 0.0001)
        print('Real CPU/GPU mean difference:', float(np.abs(cpu-gpu).mean()))

    def test_dual_track_and_no_reencoding(self):
        with tempfile.TemporaryDirectory(prefix='h265-accomp-') as directory, patch.object(app, 'require_registration'):
            folder = Path(directory)
            source = self.make_source(folder)
            target = folder/'output.mp4'
            original = hashlib.sha256(source.read_bytes()).hexdigest()
            self.service.export(source, target, AccompanimentOptions('cpu', 2))
            metadata = self.service.probe(target)
            tracks = [s for s in metadata['streams'] if s['codec_type'] == 'audio']
            self.assertEqual(len(tracks), 2)
            self.assertEqual([s['tags']['handler_name'] for s in tracks], ['Original', 'Instrumental'])
            self.assertTrue(all(s['codec_name'] == 'aac' for s in tracks))
            def video_hash(path):
                return subprocess.run([self.service.ffmpeg, '-v', 'error', '-i', str(path), '-map', '0:v:0', '-c', 'copy', '-f', 'hash', '-hash', 'sha256', '-'], capture_output=True, check=True).stdout
            self.assertEqual(video_hash(source), video_hash(target))
            self.assertEqual(original, hashlib.sha256(source.read_bytes()).hexdigest())
            subprocess.run([self.service.ffmpeg, '-v', 'error', '-i', str(target), '-map', '0:v:0', '-map', '0:a', '-f', 'null', '-'], check=True, capture_output=True)

    def test_cancel_failure_and_no_audio_leave_old_result(self):
        with tempfile.TemporaryDirectory(prefix='h265-accomp-') as directory, patch.object(app, 'require_registration'):
            folder = Path(directory)
            source = self.make_source(folder)
            target = folder/'old.mp4'
            target.write_bytes(b'old-result')
            cancel = threading.Event()
            with self.assertRaises(RestorationCancelled):
                self.service.export(source, target, AccompanimentOptions('cpu'), overwrite=True, cancel_event=cancel,
                                    progress_callback=lambda f, _: cancel.set() if f > .05 else None)
            self.assertEqual(target.read_bytes(), b'old-result')
            with patch.object(self.model, 'infer', side_effect=RuntimeError('inference failed')):
                with self.assertRaisesRegex(RuntimeError, 'inference failed'):
                    self.service.export(source, target, AccompanimentOptions('cpu'), overwrite=True)
            self.assertEqual(target.read_bytes(), b'old-result')
            self.assertFalse(list(folder.glob('.h265-accompaniment-*')))
            silent = self.make_source(folder, silent=True)
            with self.assertRaisesRegex(ValueError, '音轨'):
                self.service.export(silent, folder/'silent.mp4', AccompanimentOptions('cpu'))


if __name__ == '__main__':
    unittest.main()
