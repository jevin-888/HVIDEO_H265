import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lyrics import LyricsService, _sidecar_environment
from lyrics_log import LyricsTaskLog


class LyricsLogTests(unittest.TestCase):
    def test_live_observer_receives_child_output_before_child_exits(self):
        runtime = Path(__file__).parent / 'lyrics-runtime/python.exe'
        if not runtime.is_file(): self.skipTest('sidecar runtime not installed')
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / 'observed.txt'
            def observe(stage, text, path):
                if stage == '模型 / 子进程实时输出' and '实时中文' in text:
                    marker.write_text('received', encoding='utf-8')
            log = LyricsTaskLog(Path(folder) / 'live.log', observer=observe)
            script = "import time;from pathlib import Path;print('实时中文',flush=True);p=Path(" + repr(str(marker)) + ");t=time.monotonic();\nwhile not p.exists() and time.monotonic()-t<5:time.sleep(.1)\nassert p.exists(),'output was not observed until exit'"
            self.service(log).run([str(runtime), '-B', '-c', script], Path(folder), None)
            self.assertTrue(marker.is_file())

    def service(self, log):
        return LyricsService(SimpleNamespace(find_binary=lambda name: name,
            require_registration=lambda: None, _hidden_process_options=lambda: {}), task_log=log)

    def test_full_unicode_child_failure_survives_temporary_cleanup_and_multiple_commands(self):
        runtime = Path(__file__).parent / 'lyrics-runtime/python.exe'
        if not runtime.is_file():
            self.skipTest('sidecar runtime not installed')
        with tempfile.TemporaryDirectory() as folder:
            log = LyricsTaskLog(Path(folder) / '编号.lyrics.log')
            service = self.service(log)
            with tempfile.TemporaryDirectory(dir=folder) as scratch:
                work = Path(scratch)
                service.run([str(runtime), '-B', '-c', "print('第一步提取音频成功')"], work, None)
                code = "import sys;print('完整输出开始');print('歌词人声中文'*1500);raise ValueError('MMS 字典不支持字符 王')"
                with patch.dict(os.environ, {'PYTHONIOENCODING': 'ascii', 'PYTHONUTF8': '0'}):
                    with self.assertRaisesRegex(ValueError, 'MMS 字典不支持字符 王'):
                        service.run([str(runtime), '-B', '-c', code], work, None)
            self.assertFalse(work.exists())
            text = log.path.read_text(encoding='utf-8-sig')
            self.assertIn('第一步提取音频成功', text)
            self.assertIn('完整输出开始', text)
            self.assertIn('歌词人声中文'*1500, text)
            self.assertIn('Traceback (most recent call last)', text)
            self.assertIn('ValueError: MMS 字典不支持字符 王', text)
            self.assertNotIn('\ufffd', text)

    def test_validation_and_export_errors_also_have_full_tracebacks(self):
        with tempfile.TemporaryDirectory() as folder:
            log = LyricsTaskLog(Path(folder) / 'song.lyrics.log')
            service = self.service(log)
            with self.assertRaisesRegex(ValueError, '源视频不存在'):
                service.recognize(Path(folder) / 'missing.mp4')
            with self.assertRaisesRegex(ValueError, '源视频不存在'):
                service.export(Path(folder) / 'missing.mp4', Path(folder) / 'song.mkv')
            text = log.path.read_text(encoding='utf-8-sig')
            self.assertIn('recognize 异常', text)
            self.assertIn('export 异常', text)
            self.assertEqual(text.count('Traceback (most recent call last)'), 2)

    def test_existing_logs_are_preserved_and_unwritable_output_has_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'song.lyrics.log'
            first = LyricsTaskLog(target)
            first.write('测试', '上一轮内容')
            original = target.read_bytes()
            second = LyricsTaskLog(target)
            self.assertNotEqual(first.path, second.path)
            self.assertEqual(target.read_bytes(), original)
            blocking_file = Path(folder) / 'file'
            blocking_file.write_text('cannot be a directory', encoding='utf-8')
            with patch.dict(os.environ, {'LOCALAPPDATA': str(Path(folder) / 'local')}):
                fallback = LyricsTaskLog(blocking_file / 'song.log')
            self.assertTrue(fallback.path.is_file())
            self.assertTrue(fallback.path.is_relative_to(Path(folder) / 'local/Hvideo-H265/logs'))

    def test_write_permission_failure_switches_to_local_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'song.log'
            log = LyricsTaskLog(target)
            original_open = Path.open
            def open_with_lock(path, *args, **kwargs):
                if isinstance(path, Path) and path == target:
                    raise PermissionError('locked')
                return original_open(path, *args, **kwargs)
            with patch.dict(os.environ, {'LOCALAPPDATA': str(Path(folder)/'local')}), \
                 patch.object(Path, 'open', autospec=True, side_effect=open_with_lock):
                log.write('测试', '网络目录暂时不可写')
            self.assertIn('网络目录暂时不可写', log.path.read_text(encoding='utf-8-sig'))

    def test_sidecar_forces_utf8_without_inherited_python_paths(self):
        with patch.dict(os.environ, {'PYTHONIOENCODING': 'cp936', 'PYTHONUTF8': '0',
                                    'PYTHONHOME': 'wrong', 'PYTHONPATH': 'wrong'}):
            environment = _sidecar_environment()
        self.assertEqual(environment['PYTHONIOENCODING'], 'utf-8')
        self.assertEqual(environment['PYTHONUTF8'], '1')
        self.assertNotIn('PYTHONHOME', environment)
        self.assertNotIn('PYTHONPATH', environment)


if __name__ == '__main__':
    unittest.main()
