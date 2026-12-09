import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import rk3566_h265_transcoder as app
from accompaniment import AccompanimentService


class LogTests(unittest.TestCase):
    def test_worker_output_survives_temporary_directory_and_env_is_clean(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            service = AccompanimentService(app)
            python = sys.executable
            command = [python, '-c', 'import os,sys; print("OUTPUT_MARKER",flush=True); '
                       'print("ERROR_MARKER",file=sys.stderr,flush=True); '
                       'assert "PYTHONHOME" not in os.environ; assert "_PYI_ARCHIVE_FILE" not in os.environ; sys.exit(17)']
            def failing_export(*args, **kwargs):
                with tempfile.TemporaryDirectory(dir=root) as work:
                    service.run(command, None, Path(work), sidecar=True)
            with patch.object(service, '_export', side_effect=failing_export), \
                 patch.object(app.sys, 'frozen', True, create=True), \
                 patch.object(app.sys, 'executable', str(root / 'app.exe')), \
                 patch.dict(os.environ, {'PYTHONHOME':'invalid', '_PYI_ARCHIVE_FILE':'invalid'}):
                with self.assertRaises(ValueError):
                    service.export(root/'source.mp4', root/'result.mp4')
            log = service.last_log_path.read_text(encoding='utf-8')
            for value in ('OUTPUT_MARKER', 'ERROR_MARKER', 'EXIT CODE: 17', 'Traceback', 'Source:', 'Settings:'):
                self.assertIn(value, log)
            self.assertFalse((root/'result.mp4').exists())
            self.assertEqual([p.name for p in root.iterdir()], ['accompaniment-logs'])

    def test_preflight_failure_is_logged_without_changing_exception_type(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            service = AccompanimentService(app)
            with patch.object(app.sys, 'frozen', True, create=True), \
                 patch.object(app.sys, 'executable', str(root/'app.exe')), \
                 patch.object(service, '_export', side_effect=FileNotFoundError('missing source')):
                with self.assertRaisesRegex(FileNotFoundError, 'missing source'):
                    service.export(root/'source.mp4',root/'result.mp4')
            self.assertIn('FileNotFoundError: missing source', service.last_log_path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
