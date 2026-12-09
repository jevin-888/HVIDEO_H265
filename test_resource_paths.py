"""External models must resolve beside the frozen executable, regardless of cwd."""
from contextlib import ExitStack
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import rk3566_h265_transcoder as app
from accompaniment import AccompanimentService, BS_ROFORMER_MODEL_FILE, resolve_bs_roformer_model


class ResourcePathTests(unittest.TestCase):
    def test_nested_runtime_and_standard_layout_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            nested = root / 'lyrics-runtime/lyrics-runtime/python.exe'
            nested.parent.mkdir(parents=True)
            nested.write_bytes(b'python')
            service = AccompanimentService.__new__(AccompanimentService)
            with patch.object(app.sys, 'executable', str(root / 'app.exe')):
                self.assertEqual(service._bs_roformer_python(), nested)
                standard = root / 'lyrics-runtime/python.exe'
                standard.write_bytes(b'python')
                self.assertEqual(service._bs_roformer_python(), standard)

    def test_lyrics_paths_accepts_nested_runtime_layout(self):
        import lyrics
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            nested = root / 'lyrics-runtime/lyrics-runtime/python.exe'
            nested.parent.mkdir(parents=True)
            nested.write_bytes(b'python')
            with patch.object(lyrics.sys, 'frozen', True, create=True), \
                    patch.object(lyrics.sys, 'executable', str(root / 'app.exe')):
                runtime, models = lyrics.lyrics_paths()
            self.assertEqual(runtime, nested.parent)
            self.assertEqual(models, root / 'models/lyrics')

    def test_frozen_sidecar_model_and_bundle_precedence(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            base = Path(directory).resolve()
            release, bundle, cwd = (base / name for name in ('发布 程序', '_MEItest', 'other'))
            for folder in (release, bundle, cwd):
                folder.mkdir()
            external = release / BS_ROFORMER_MODEL_FILE
            external.parent.mkdir()
            external.write_bytes(b'model')
            stack.enter_context(patch.object(app.sys, 'frozen', True, create=True))
            stack.enter_context(patch.object(app.sys, '_MEIPASS', str(bundle), create=True))
            stack.enter_context(patch.object(app.sys, 'executable', str(release / 'app.exe')))
            stack.enter_context(patch.object(app, '__file__', str(bundle / 'app.py')))
            previous = Path.cwd()
            stack.callback(os.chdir, previous)
            os.chdir(cwd)
            self.assertEqual(resolve_bs_roformer_model(app), external)
            bundled = bundle / BS_ROFORMER_MODEL_FILE
            bundled.parent.mkdir()
            bundled.write_bytes(b'bundled')
            self.assertEqual(app.find_resource(BS_ROFORMER_MODEL_FILE), bundled)
            bundled.unlink()
            external.unlink()
            with self.assertRaises(ValueError) as error:
                resolve_bs_roformer_model(app)
            self.assertIn(str(external), str(error.exception))
            # A model in the working directory must not hide an incomplete deployment.
            stray = cwd / BS_ROFORMER_MODEL_FILE
            stray.parent.mkdir()
            stray.write_bytes(b'stray')
            self.assertIsNone(app.find_resource(BS_ROFORMER_MODEL_FILE))

    def test_source_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = root / BS_ROFORMER_MODEL_FILE
            model.parent.mkdir()
            model.write_bytes(b'model')
            with patch.object(app, '__file__', str(root / 'app.py')), \
                 patch.object(app.sys, 'frozen', False, create=True), \
                 patch.object(app.sys, '_MEIPASS', None, create=True):
                self.assertEqual(app.find_resource(BS_ROFORMER_MODEL_FILE), model)


if __name__ == '__main__':
    unittest.main()
