import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from lyrics import LyricsOptions, LyricsService


class LyricsPreprocessTests(unittest.TestCase):
    def test_vocal_residual_preserves_samples_and_original_track_mapping(self):
        app = SimpleNamespace(find_binary=lambda name: name,
                              find_resource=lambda name: Path('test-model'))
        service = LyricsService(app)
        mixed = np.full((100, 2), .3, dtype='<f4')
        class Separator:
            def __init__(self, *args): pass
            def separate(self, source, target, *args):
                np.full((100, 2), .1, dtype='<f4').tofile(target)
        commands = []
        def run(command, directory, cancel_event):
            commands.append(command)
            if command[-1].endswith('.f32'): mixed.tofile(command[-1])
            else: Path(command[-1]).write_bytes(b'wave')
        with tempfile.TemporaryDirectory() as folder, patch('accompaniment.MDXInstrumental', Separator):
            service.run = run
            work = Path(folder)
            wave, mode = service._prepare_lyric_audio('source.mp4', {'index': 3}, .01,
                LyricsOptions(vocal_separation='on'), work)
            residual = np.fromfile(work / 'lyrics-vocal.f32', dtype='<f4').reshape(-1, 2)
            np.testing.assert_allclose(residual, .2, atol=1e-6)
            self.assertEqual(len(residual), 100)
            self.assertEqual(mode, 'MDX vocal residual')
            self.assertIn('0:3', commands[0])
            self.assertTrue(wave.is_file())
            self.assertIn('16000', commands[-1])
            self.assertTrue(any('async=0' in str(arg) for arg in commands[0]))
            self.assertFalse(any('async=1' in str(arg) for arg in commands[0]))
            self.assertTrue(any('async=0' in str(arg) for arg in commands[-1]))

    def test_missing_model_does_not_silently_fall_back_to_music_mix(self):
        app = SimpleNamespace(find_binary=lambda name: name, find_resource=lambda name: None)
        service = LyricsService(app)
        service.run = lambda *args: None
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, '伴奏模型缺失'):
            service._prepare_lyric_audio('source.mp4', {'index': 1}, 1, LyricsOptions(), Path(folder))


if __name__ == '__main__':
    unittest.main()
