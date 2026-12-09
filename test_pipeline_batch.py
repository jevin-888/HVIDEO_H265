import csv
import gc
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pipeline_batch import (run_catalog_batch, run_lyrics_catalog_batch,
                            scan_lyrics_catalog)


def song(code):
    return dict(song_no=code, song_name='歌名（国语版）', singer_name='Liu De Hua', singer_aliases=['刘德华'])


class BatchTests(unittest.TestCase):
    def setUp(self):
        logs = self.enterContext(tempfile.TemporaryDirectory(prefix='h265-batch-log-test-'))
        self.enterContext(patch.dict(os.environ, {'LOCALAPPDATA': logs}))

    def test_only_selected_rows_run_and_one_failure_does_not_stop_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for code in ('100', '200', '300'):
                (root / (code + '.mp4')).touch()
            calls = []
            def runner(app, options, **kwargs):
                calls.append(options)
                if options.song_no == '100':
                    raise ValueError('下载失败')
                options.output.touch()
                return SimpleNamespace(output=options.output, log=options.output.with_suffix('.error.log'), review_reasons=())
            report, jobs = run_catalog_batch(None, [song('100'), song('300')], root, root/'out', runner=runner)
            self.assertEqual([o.song_no for o in calls], ['100', '300'])
            self.assertEqual([j['status'] for j in jobs], ['failed', 'review'])
            self.assertEqual(calls[1].catalog_row['singer_aliases'], ['刘德华'])
            self.assertEqual(calls[1].mv_source, '')
            self.assertFalse(calls[1].skip_watermark)
            self.assertFalse(calls[1].burn_lyrics)
            self.assertEqual(calls[1].output.name, '300.mkv')
            self.assertEqual(json.loads(report.read_text(encoding='utf-8'))['jobs'], jobs)

    def test_cancel_prevents_remaining_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'100.mp4').touch()
            (root/'200.mp4').touch()
            stop = threading.Event()
            def runner(*args, **kwargs):
                stop.set()
                raise RuntimeError('停止')
            _, jobs = run_catalog_batch(None, [song('100'), song('200')], root, root/'out', runner=runner, cancel_event=stop)
            self.assertEqual([j['status'] for j in jobs], ['cancelled', 'cancelled'])

    def test_missing_ambiguous_duplicates_and_existing_results_are_not_processed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('100.mp4', '100.mkv', '200.mp4', '300.mp4', '400_replaced.mkv', '500.mp4'):
                (root/name).touch()
            (root/'out').mkdir()
            (root/'out/200.ass').write_text('existing', encoding='utf-8')
            (root/'out/500.mkv').touch()
            def runner(*a, **k):
                self.fail('Invalid input must never enter the media pipeline')
            _, jobs = run_catalog_batch(None, [song(c) for c in ('100','200','300','300','400','500','../escape')],
                                        root, root/'out', runner=runner)
            self.assertEqual([j['status'] for j in jobs], ['failed','skipped','failed','failed','failed','skipped','failed'])
            self.assertEqual((root/'out/200.ass').read_text(), 'existing')

    def test_direct_scan_keeps_catalog_rows_and_reports_code_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'100_karaoke.mp4').touch()
            (root/'other.mp4').touch()
            report = scan_lyrics_catalog([song('100'), song('200')], root)
            self.assertEqual(report['matched'], 1)
            self.assertEqual(report['row_sources']['100'], root/'100_karaoke.mp4')
            self.assertEqual(report['missing_codes'], ['200'])
            self.assertEqual(report['unmatched_files'], [str(root/'other.mp4')])

    def test_direct_lyrics_batch_exports_numbered_mkv_and_continues_after_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'100_karaoke.mp4').touch()
            (root/'200_karaoke.mp4').touch()
            output = root/'out'
            recognized = []
            class Service:
                def __init__(self, app, task_log=None):
                    self.task_log = task_log
                def probe(self, source):
                    return {'format': {'duration': '90'}}
                def recognize(self, source, options, **kwargs):
                    recognized.append((options, kwargs))
                    if source.stem.startswith('200'):
                        raise ValueError('识别失败')
                    return object()
                def export(self, source, target, **kwargs):
                    target.touch()
                    target.with_suffix('.ass').touch()
                    target.with_suffix('.lyrics.json').touch()
            with patch('pipeline_batch.LyricsService', Service), \
                 patch('pipeline_batch.search_lyrics', return_value=[
                    {'provider': 'mock', 'id': '1', 'syncedLyrics': '[00:01]第一句'}]), \
                 patch('pipeline_batch.candidate_rank', side_effect=lambda item, duration: (0,)):
                _, jobs = run_lyrics_catalog_batch(None, [song('100'), song('200')], root, output)
            self.assertEqual([job['status'] for job in jobs], ['review', 'failed'], jobs)
            self.assertEqual(Path(jobs[0]['output']).name, '100.mkv')
            self.assertTrue((output/'100.ass').exists())
            self.assertTrue((output/'100.lyrics.json').exists())
            self.assertEqual(recognized[0][0].asr_model, 'qwen')
            self.assertEqual(recognized[0][1]['reference_lines'], ['第一句'])
            self.assertEqual(recognized[0][1]['reference_name'], 'mock:1')

    def test_direct_firered_batch_never_searches_lyrics_or_singers(self):
        from unittest.mock import MagicMock
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for code in ('100','200'):
                (root/(code+'.mp4')).touch()
            service=MagicMock()
            events=[]
            with patch('pipeline_batch.LyricsService', return_value=service), \
                 patch('pipeline_batch.search_lyrics', side_effect=AssertionError('No LRC search')) as search, \
                 patch('pipeline_batch.singer_names', side_effect=AssertionError('No singer lookup')) as singers:
                _, jobs=run_lyrics_catalog_batch(None, [song('100'),song('200')], root, root/'out',
                    asr_model='firered', notify=lambda *event: events.append(event))
            self.assertEqual([job['status'] for job in jobs], ['review','review'], jobs)
            search.assert_not_called(); singers.assert_not_called()
            service.probe.assert_not_called()
            self.assertEqual(service.recognize.call_count,2)
            self.assertEqual(service.export.call_count,2)
            for call in service.recognize.call_args_list:
                self.assertEqual(call.args[1].asr_model,'firered')
                self.assertIsNone(call.kwargs['reference_lines'])
                self.assertEqual(call.kwargs['reference_name'],'')
            self.assertTrue(any('不搜索 LRC' in str(event) for event in events))


class SelectionUiTests(unittest.TestCase):
    def tearDown(self):
        # Destroyed widgets must be collected here, before the next worker.
        gc.collect()

    def setUp(self):
        # Collect previous Tk widget cycles on the main thread before a loader
        # thread can trigger cyclic GC.
        gc.collect()

    def test_direct_mode_defaults_to_d_karaoke_and_filters_unmatched_catalog_rows(self):
        import tkinter as tk
        import auto_pipeline_panel as ui
        root = tk.Tk()
        root.withdraw()
        panel = None
        try:
            with tempfile.TemporaryDirectory() as directory, \
                    patch.object(ui, 'SETTINGS', Path(directory)/'settings.json'), \
                    patch.object(ui, 'read_catalog', return_value=[song('100'), song('200')]):
                with patch.object(ui.AutoPipelinePanel, '_load_catalog'):
                    panel = ui.AutoPipelinePanel(root, None)
                self.assertEqual(panel.library_var.get(), r'D:\karaoke')
                panel.library_var.set(directory)
                (Path(directory)/'100_karaoke.mp4').touch()
                panel._load_catalog(None)
                deadline = time.monotonic() + 5
                while panel.loading and time.monotonic() < deadline:
                    root.update()
                    time.sleep(.01)
                self.assertEqual([row['song_no'] for row in panel.rows], ['100'])
                self.assertEqual(panel.results[0]['status'], 'matched')
        finally:
            if panel:
                panel.shutdown()
            root.destroy()

    def test_import_display_and_submission_follow_numeric_popularity(self):
        import tkinter as tk
        import auto_pipeline_panel as ui
        root = tk.Tk()
        root.withdraw()
        panel = None
        submitted = []
        try:
            with tempfile.TemporaryDirectory() as directory, patch.object(ui, 'SETTINGS', Path(directory)/'settings.json'):
                path = Path(directory)/'ranked.csv'
                path.write_text('编号,歌名,歌手,click_time\n001,少,甲,9\n900,多,乙,1000\n500,中,丙,100\n', encoding='utf-8')
                with patch.object(ui.AutoPipelinePanel, '_load_catalog'):
                    panel = ui.AutoPipelinePanel(root, None)
                    root.update()
                panel.workflow_var.set(ui.WORKFLOWS[1])
                panel._load_catalog(str(path))
                deadline = time.monotonic() + 5
                while panel.loading and time.monotonic() < deadline:
                    root.update()
                    time.sleep(.01)
                self.assertFalse(panel.loading)
                self.assertEqual([r['song_no'] for r in panel.rows], ['900', '500', '001'])
                self.assertEqual(panel.tree.set('0', 'clicks'), '1,000')
                panel._check(['2', '0'])
                panel.library_var.set(directory)
                panel.output_var.set(str(Path(directory)/'out'))
                panel.model_var.set(next(k for k,v in ui.ASR_MODELS.items() if v=='firered'))
                for code in ('900', '500', '001'):
                    (Path(directory)/(code+'.mp4')).touch()
                def batch(app, selected, library, output, **kwargs):
                    self.assertEqual(kwargs['asr_model'],'firered')
                    submitted.extend(selected)
                    return Path(output)/'batch.json', []
                with patch.object(ui, 'run_catalog_batch', side_effect=batch):
                    panel._toggle()
                    deadline = time.monotonic() + 5
                    while (panel.loading or panel.running) and time.monotonic() < deadline:
                        root.update()
                        time.sleep(.01)
                self.assertEqual([r['song_no'] for r in submitted], ['900', '001'])
                self.assertEqual(json.loads(ui.SETTINGS.read_text(encoding='utf-8'))['asr_model'],'firered')
                self.assertEqual([r['click_time'] for r in submitted], [1000, 9])
        finally:
            if panel:
                panel.shutdown()
            root.destroy()

    def test_check_all_across_scroll_filter_and_run_snapshot(self):
        import tkinter as tk
        import auto_pipeline_panel as ui
        root = tk.Tk()
        root.withdraw()
        rows = [song(str(i)) for i in range(450)]
        submitted = []
        panel = None
        try:
            with tempfile.TemporaryDirectory() as directory, patch.object(ui, 'SETTINGS', Path(directory)/'settings.json'), \
                    patch.object(ui, 'read_catalog', return_value=rows):
                panel = ui.AutoPipelinePanel(root, None)
                panel.workflow_var.set(ui.WORKFLOWS[1])
                deadline = time.monotonic() + 5
                while (not panel.rows or panel.loading) and time.monotonic() < deadline:
                    root.update()
                    time.sleep(.01)
                self.assertEqual(len(panel.rows), 450)
                self.assertLess(len(panel.tree.get_children()), 200)
                panel._check(['0'])
                panel._set_page(14)
                panel._check(['200'])
                self.assertEqual(panel.checked, {0, 200})
                panel._select_all()
                self.assertEqual(len(panel.checked), 450)
                panel._clear()
                panel.search_var.set('449')
                panel._filter()
                panel._select_all()
                panel.search_var.set('')
                panel._filter()
                self.assertEqual(panel.checked, {449})
                panel.workflow_var.set(ui.WORKFLOWS[1])
                panel.library_var.set(directory)
                panel.output_var.set(str(Path(directory)/'out'))
                (Path(directory)/'449.mp4').touch()
                main_thread = threading.get_ident()
                def batch(app, selected, library, output, **kwargs):
                    self.assertNotEqual(threading.get_ident(), main_thread)
                    submitted.extend(selected)
                    jobs = [dict(row=r, status='review', message='待审核', output='result.mkv') for r in selected]
                    kwargs['notify']('job', 0, jobs[0])
                    return Path(output)/'batch.json', jobs
                with patch.object(ui, 'run_catalog_batch', side_effect=batch):
                    panel._toggle()
                    deadline = time.monotonic() + 5
                    while (panel.loading or panel.running) and time.monotonic() < deadline:
                        root.update()
                        time.sleep(.01)
                self.assertFalse(panel.running)
                self.assertEqual([r['song_no'] for r in submitted], ['449'])
                self.assertEqual(panel.results[0]['status'], 'review')
                self.assertEqual(json.loads(ui.SETTINGS.read_text(encoding='utf-8'))['library'], directory)
                # Validate a real Tk layout at the application's minimum size.
                root.geometry('820x520')
                panel.widget.pack(fill='both', expand=True)
                panel.workflow_var.set(ui.WORKFLOWS[1])
                root.deiconify()
                root.update()
                self.assertLess(panel.start_button.winfo_rooty() - root.winfo_rooty() + panel.start_button.winfo_height(), 520)
                self.assertGreater(panel.tree.winfo_height(), 80)
        finally:
            if panel:
                panel.shutdown()
            root.destroy()

    def test_import_39979_rows_scroll_every_record_and_select_all(self):
        import tkinter as tk
        import auto_pipeline_panel as ui
        root = tk.Tk()
        root.geometry('820x520')
        panel = None
        try:
            with tempfile.TemporaryDirectory() as directory, patch.object(ui, 'SETTINGS', Path(directory)/'settings.json'):
                path = Path(directory)/'catalog.csv'
                with path.open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['歌曲编号', '歌名', '歌手'])
                    writer.writerows((str(60000000 + i), f'歌曲{i}', '测试歌手') for i in range(39979))
                # Load through the real CSV reader and asynchronous catalog event.
                with patch.object(ui.AutoPipelinePanel, '_load_catalog'):
                    panel = ui.AutoPipelinePanel(root, None)
                    panel.widget.pack(fill='both', expand=True)
                    root.update()
                panel.workflow_var.set(ui.WORKFLOWS[1])
                panel._load_catalog(str(path))
                deadline = time.monotonic() + 15
                while panel.loading and time.monotonic() < deadline:
                    root.update()
                    time.sleep(.01)
                self.assertFalse(panel.loading)
                self.assertEqual(len(panel.rows), 39979)
                self.assertEqual(len(panel.filtered), 39979)
                self.assertTrue(panel.tree.bbox('0'))
                panel._check(['0'])
                # Jump through the actual page entry/button and visit every page.
                panel.page_var.set('1333')
                panel.jump_button.invoke()
                root.update()
                self.assertEqual(panel.tree.get_children()[0], '19980')
                panel._check(['19989'])
                panel._last_page()
                root.update()
                self.assertEqual(panel.tree.get_children()[-1], '39978')
                panel.tree.see('39978')
                root.update()
                last_bbox = panel.tree.bbox('39978')
                self.assertTrue(last_bbox)
                panel.tree.event_generate('<Button-1>', x=20, y=last_bbox[1] + last_bbox[3] // 2)
                self.assertEqual(panel.checked, {0, 19989, 39978})
                self.assertIn('39979', panel.range_var.get())
                panel.tree.focus_force()
                panel.tree.event_generate('<Home>')
                root.update()
                self.assertEqual(panel.page, 1)
                panel.tree.event_generate('<Next>')
                root.update()
                self.assertEqual(panel.page, 2)
                panel.tree.event_generate('<End>')
                root.update()
                self.assertEqual(panel.tree.focus(), '39978')
                seen = set()
                for page in range(1, 2667):
                    panel._set_page(page)
                    self.assertLessEqual(len(panel.tree.get_children()), 15)
                    seen.update(int(i) for i in panel.tree.get_children())
                self.assertEqual(seen, set(range(39979)))
                panel._select_all()
                self.assertEqual(panel.checked, set(range(39979)))
                self.assertIn('39979', panel.start_button.cget('text'))
                panel._clear()
                panel.search_var.set('60039978')
                panel._filter()
                self.assertEqual(panel.tree.get_children(), ('39978',))
                panel._select_all()
                panel.search_var.set('')
                panel._filter()
                self.assertEqual(panel.checked, {39978})
                panel._last_page()
                self.assertEqual(panel.tree.item('39978', 'values')[0], '☑')
                # Shrink/expand at the bottom; last row remains fully visible.
                for size in ('1024x720', '820x520'):
                    root.geometry(size)
                    root.update()
                    panel._last_page()
                    root.update()
                    panel.tree.see('39978')
                    root.update()
                    bbox = panel.tree.bbox('39978')
                    self.assertTrue(bbox)
                    self.assertLessEqual(bbox[1] + bbox[3], panel.tree.winfo_height())
                self.assertGreater(panel.tree.winfo_height(), 80)
                self.assertLess(panel.start_button.winfo_rooty() - root.winfo_rooty() + panel.start_button.winfo_height(), 520)
                panel.search_var.set('不存在的歌名')
                panel._filter()
                self.assertEqual(panel.tree.get_children(), ())
                self.assertEqual(panel.page, 1)
                self.assertIn('共 0 条', panel.range_var.get())
        finally:
            if panel:
                panel.shutdown()
            root.destroy()


if __name__ == '__main__':
    unittest.main()
