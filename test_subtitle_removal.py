"""Tests for soft subtitle removal and stream preservation."""

import hashlib
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import rk3566_h265_transcoder as app
from subtitle_removal import SubtitleRemovalService, plan_jobs
from subtitle_removal_cli import main as cli_main
from video_restoration import RestorationCancelled


class SubtitleRemovalTests(unittest.TestCase):
    def test_plan_jobs_never_overwrites_source_or_existing_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'song.mkv'
            existing = root / 'song_nosub.mkv'
            source.touch()
            existing.touch()
            jobs = plan_jobs([source, existing])
            self.assertEqual(jobs[0][1].name, 'song_nosub_1.mkv')
            self.assertEqual(jobs[1][1].name, 'song_nosub_nosub.mkv')
            self.assertFalse(any(source.resolve() == target for _, target in jobs))

    def _make_source(self, root, with_subtitles=True, mixed=False):
        source = root / 'source.mkv'
        command = [
            app.find_binary('ffmpeg'), '-v', 'error', '-y',
            '-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=4:duration=1.2',
            '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1.2',
        ]
        if with_subtitles:
            srt = root / 'lyrics.srt'
            srt.write_text('1\n00:00:00,000 --> 00:00:01,000\nTEST SOFT SUBTITLE\n', encoding='utf-8')
            command += ['-i', str(srt)]
            if mixed:
                command += ['-i', str(srt)]
        command += ['-map', '0:v', '-map', '1:a', '-map', '1:a']
        if with_subtitles:
            command += ['-map', '2:0']
            if mixed:
                command += ['-map', '3:0']
        command += ['-c:v', 'libx264', '-c:a', 'aac']
        if with_subtitles:
            command += ['-c:s:0', 'ass']
            if mixed:
                command += ['-c:s:1', 'srt']
        command += ['-metadata:s:a:0', 'title=Original', '-metadata:s:a:1', 'title=Instrumental']
        command += [str(source)]
        subprocess.run(command, check=True, capture_output=True, **app._hidden_process_options())
        return source

    def test_export_removes_soft_subtitles_and_keeps_video_audio(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(app, 'require_registration'):
            root = Path(directory)
            source = self._make_source(root)
            target = root / 'clean.mkv'
            source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            service = SubtitleRemovalService(app)
            service.export(source, target)
            source_meta = service.probe(source)
            target_meta = service.probe(target)
            source_v = [s for s in source_meta['streams'] if s['codec_type'] == 'video']
            target_v = [s for s in target_meta['streams'] if s['codec_type'] == 'video']
            source_a = [s for s in source_meta['streams'] if s['codec_type'] == 'audio']
            target_a = [s for s in target_meta['streams'] if s['codec_type'] == 'audio']
            self.assertEqual(len([s for s in target_meta['streams'] if s['codec_type'] == 'subtitle']), 0)
            self.assertEqual([s['codec_name'] for s in source_v], [s['codec_name'] for s in target_v])
            self.assertEqual([s['codec_name'] for s in source_a], [s['codec_name'] for s in target_a])
            self.assertEqual(len(target_a), 2)
            self.assertEqual([s['tags']['title'] for s in target_a], ['Original', 'Instrumental'])
            def payload_hash(path):
                return subprocess.run([service.ffmpeg, '-v', 'error', '-i', str(path), '-map', '0:v', '-map', '0:a', '-c', 'copy', '-f', 'streamhash', '-hash', 'sha256', '-'], capture_output=True, check=True).stdout
            self.assertEqual(payload_hash(source), payload_hash(target))
            self.assertEqual(source_hash, hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertLess(abs(float(source_meta['format']['duration']) - float(target_meta['format']['duration'])), .1)

    def test_export_rejects_files_without_soft_subtitles(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(app, 'require_registration'):
            root = Path(directory)
            source = self._make_source(root, with_subtitles=False)
            with self.assertRaisesRegex(ValueError, '硬字幕'):
                SubtitleRemovalService(app).export(source, root / 'clean.mkv')

    def test_selective_removal_preserves_other_subtitles_and_all_removes_them(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(app, 'require_registration'):
            root = Path(directory)
            source = self._make_source(root, mixed=True)
            service = SubtitleRemovalService(app)
            target = root / 'only-ass.mkv'
            service.export(source, target)
            self.assertEqual([s['codec_name'] for s in service.probe(target)['streams'] if s['codec_type'] == 'subtitle'], ['subrip'])
            with self.assertRaisesRegex(ValueError, 'ASS/SSA'):
                service.export(target, root / 'none-ass.mkv')
            service.export(source, root / 'all.mkv', remove_all=True)
            self.assertFalse([s for s in service.probe(root / 'all.mkv')['streams'] if s['codec_type'] == 'subtitle'])

    def test_failure_cancel_and_same_source_protection(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(app, 'require_registration'):
            root = Path(directory)
            source = self._make_source(root)
            service = SubtitleRemovalService(app)
            with self.assertRaisesRegex(ValueError, '源视频'):
                service.export(source, source, overwrite=True)
            target = root / 'old.mkv'
            target.write_bytes(b'old-result')
            with self.assertRaises(FileExistsError):
                service.export(source, target)
            cancel = threading.Event()
            with self.assertRaises(RestorationCancelled):
                service.export(source, target, overwrite=True, cancel_event=cancel, progress_callback=lambda *_: cancel.set())
            self.assertEqual(target.read_bytes(), b'old-result')
            with patch.object(service, 'run', side_effect=ValueError('failed')):
                with self.assertRaisesRegex(ValueError, 'failed'):
                    service.export(source, target, overwrite=True)
            self.assertEqual(target.read_bytes(), b'old-result')
            self.assertFalse(list(root.glob('.h265-nosub-*')))
            service.export(source, target, overwrite=True)
            self.assertGreater(target.stat().st_size, 100)

    def test_cli_and_tk_panel_use_real_service(self):
        import tkinter as tk
        from tkinter import ttk
        from subtitle_removal_panel import build_subtitle_removal_panel
        with tempfile.TemporaryDirectory() as directory, patch.object(app, 'require_registration'):
            root = Path(directory)
            source = self._make_source(root)
            self.assertEqual(cli_main([str(source)], app), 0)
            window = tk.Tk()
            window.withdraw()
            panel = build_subtitle_removal_panel(window, app, str(source))
            try:
                widgets = []
                def visit(widget):
                    widgets.append(widget)
                    for child in widget.winfo_children(): visit(child)
                visit(panel.widget)
                button = next(w for w in widgets if isinstance(w, ttk.Button) and w.cget('text') == '开始移除')
                button.invoke()
                deadline = time.monotonic() + 10
                while panel.is_busy() and time.monotonic() < deadline:
                    window.update()
                    time.sleep(.02)
                self.assertFalse(panel.is_busy())
                target = root / 'source_nosub_1.mkv'
                self.assertTrue(target.is_file())
                self.assertFalse([s for s in SubtitleRemovalService(app).probe(target)['streams'] if s['codec_type'] == 'subtitle'])
            finally:
                panel.shutdown()
                window.destroy()


if __name__ == '__main__':
    unittest.main()
