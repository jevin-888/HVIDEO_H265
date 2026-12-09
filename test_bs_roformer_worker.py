"""Exercise the worker entrypoint with the separator return contract from the failure log."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import bs_roformer_worker as worker


class OutputPathTests(unittest.TestCase):
    def run_worker(self, absolute=False, missing=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / 'output/bs-instrumental.wav'
            output.parent.mkdir()
            other = root / 'runtime'
            other.mkdir()
            report = root / 'engine.txt'
            generated = output.parent / 'source_(Instrumental)_model_bs_roformer_ep_317_sdr_12.wav'
            content = b'RIFF' + b'0' * 100
            class Separator:
                def __init__(self, **kwargs):
                    assert kwargs['output_dir'] == str(output.parent)
                    self.torch_device = 'cpu'
                def load_model(self, **kwargs):
                    pass
                def separate(self, source):
                    if not missing:
                        generated.write_bytes(content)
                    return [str(generated) if absolute else generated.name]
            torch = types.SimpleNamespace(__version__='test', version=types.SimpleNamespace(cuda=None),
                                          cuda=types.SimpleNamespace(is_available=lambda: False))
            separator = types.ModuleType('audio_separator.separator')
            separator.Separator = Separator
            package = types.ModuleType('audio_separator')
            package.separator = separator
            previous = Path.cwd()
            try:
                os.chdir(other)
                with patch.dict(sys.modules, {'torch': torch, 'audio_separator': package,
                                              'audio_separator.separator': separator}), \
                     patch.object(sys, 'argv', ['worker', '--input', str(root/'source.wav'),
                         '--output', str(output), '--model', str(root/'model.ckpt'),
                         '--report', str(report)]), contextlib.redirect_stdout(io.StringIO()):
                    if missing:
                        with self.assertRaisesRegex(RuntimeError, '未找到伴奏输出'):
                            worker.main()
                        self.assertFalse(report.exists())
                        self.assertFalse(output.exists())
                    else:
                        worker.main()
                        self.assertEqual(output.read_bytes(), content)
                        self.assertEqual(report.read_text(encoding='utf-8'), 'CPU')
                        self.assertFalse(generated.exists())
            finally:
                os.chdir(previous)

    def test_relative_return_from_different_working_directory(self):
        self.run_worker()

    def test_absolute_return(self):
        self.run_worker(absolute=True)

    def test_missing_output_does_not_report_success(self):
        self.run_worker(missing=True)


if __name__ == '__main__':
    unittest.main()
