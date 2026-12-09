import gc
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from pipeline_batch import reconcile_catalog


def row(code, clicks=1):
    return dict(song_no=code, song_name='歌'+code, singer_name='甲', click_time=clicks)


class ReconcileTests(unittest.TestCase):
    def test_exact_number_recursive_matching_excludes_results_and_keeps_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'nested').mkdir()
            (root/'out').mkdir()
            (root/'.h265-pipeline-test').mkdir()
            for name in ('nested/YN001.MKV', '002.mp4', '002.avi', '003_replaced.mkv',
                         '004.ass', 'out/005.mkv', '.h265-pipeline-test/006.mp4', '1007.mp4'):
                (root/name).touch()
            source = [row(c, 100-i) for i,c in enumerate(('yn001','002','003','004','005','006','007'))]
            matched, report = reconcile_catalog(source, root, root/'out')
            self.assertEqual([r['song_no'] for r in matched], ['yn001','002'])
            self.assertEqual(report['removed'], 5)
            self.assertEqual(report['ambiguous_codes'], ['002'])
            self.assertEqual(len(source), 7)

    def test_missing_directory_scan_error_and_cancellation_never_return_empty_success(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, '无法访问'):
                reconcile_catalog([row('1')], root/'absent', root/'out')
            with patch('pipeline_batch.os.walk', side_effect=PermissionError('denied')):
                with self.assertRaises(PermissionError):
                    reconcile_catalog([row('1')], root, root/'out')
            stop = threading.Event()
            stop.set()
            with self.assertRaisesRegex(RuntimeError, '取消'):
                reconcile_catalog([row('1')], root, root/'out', cancel_event=stop)
            with self.assertRaisesRegex(ValueError, '相同'):
                reconcile_catalog([row('1')], root, root)


class ReconcileUiTests(unittest.TestCase):
    def setUp(self):
        gc.collect()
        import tkinter as tk
        import auto_pipeline_panel as ui
        self.ui = ui
        folder = self.enterContext(tempfile.TemporaryDirectory(prefix='h265-catalog-match-'))
        self.folder = Path(folder)
        self.library = self.folder/'library'
        self.library.mkdir()
        self.out = self.library/'out'
        self.out.mkdir()
        self.sheet = self.folder/'songs.csv'
        self.sheet.write_text('编号,歌名,歌手,click_time\n003,歌3,甲,3\n001,歌1,甲,100\n002,歌2,甲,50\n', encoding='utf-8')
        self.original_bytes = self.sheet.read_bytes()
        self.enterContext(patch.object(ui, 'SETTINGS', self.folder/'settings.json'))
        self.root = tk.Tk()
        self.root.withdraw()
        with patch.object(ui.AutoPipelinePanel, '_load_catalog'):
            self.panel = ui.AutoPipelinePanel(self.root, None)
            self.root.update()
        self.panel.library_var.set(str(self.library))
        self.panel.output_var.set(str(self.out))
        self.addCleanup(self.close)

    def close(self):
        self.panel.shutdown()
        self.root.destroy()
        self.panel = None
        self.root = None
        gc.collect()

    def wait(self):
        deadline = time.monotonic()+10
        while time.monotonic() < deadline:
            self.root.update()
            if not (self.panel.loading or self.panel.running or self.panel.directory_refresh_id is not None):
                return
            time.sleep(.01)
        self.fail('UI did not finish reconciliation')

    def load(self):
        self.panel._load_catalog(str(self.sheet))
        self.wait()

    def test_import_removes_missing_and_output_only_rows_preserving_source_table(self):
        (self.library/'002.MP4').touch()
        (self.library/'001.mkv').touch()
        (self.out/'003.mkv').touch()
        self.load()
        self.assertEqual([r['song_no'] for r in self.panel.rows], ['001','002'])
        self.assertIn('已移除无原视频 1 首', self.panel.status_var.get())
        self.panel._select_all()
        self.assertEqual(self.panel.checked, {0,1})
        self.assertEqual(self.sheet.read_bytes(), self.original_bytes)

    def test_directory_edit_and_refresh_restore_records_from_unpruned_source(self):
        (self.library/'001.mp4').touch()
        self.load()
        self.panel._select_all()
        other = self.folder/'other'
        other.mkdir()
        (other/'003.mp4').touch()
        self.panel.library_var.set(str(other))
        self.wait()
        self.assertEqual([r['song_no'] for r in self.panel.rows], ['003'])
        self.assertEqual(self.panel.checked, set())
        self.panel.library_var.set(str(self.library))
        self.wait()
        self.assertEqual([r['song_no'] for r in self.panel.rows], ['001'])
        (self.library/'002.mp4').touch()
        self.panel._load_catalog(self.panel.catalog_path, preserve=True)
        self.wait()
        self.assertEqual([r['song_no'] for r in self.panel.rows], ['001','002'])

    def test_start_rechecks_deleted_video_and_submits_surviving_selection(self):
        for code in ('001','002','003'):
            (self.library/(code+'.mp4')).touch()
        self.load()
        self.panel._check(['0','2'])
        (self.library/'001.mp4').unlink()
        submitted = []
        def batch(app, rows, *args, **kwargs):
            submitted.extend(rows)
            return self.folder/'report.json', []
        with patch.object(self.ui, 'run_catalog_batch', side_effect=batch):
            self.panel._toggle()
            self.wait()
        self.assertEqual([r['song_no'] for r in submitted], ['003'])
        self.assertEqual([r['song_no'] for r in self.panel.rows], ['002','003'])
        self.assertEqual(self.panel.checked, {1})

    def test_disconnected_directory_keeps_rows_and_does_not_start(self):
        (self.library/'001.mp4').touch()
        self.load()
        self.panel._select_all()
        self.panel.library_var.set(str(self.folder/'unavailable'))
        self.wait()
        self.assertEqual([r['song_no'] for r in self.panel.rows], ['001'])
        with patch.object(self.ui, 'run_catalog_batch') as run:
            self.panel._toggle()
            self.wait()
            run.assert_not_called()
        self.assertIn('未删除歌曲数据', self.panel.status_var.get())

    def test_all_missing_at_start_clears_selection_and_submits_nothing(self):
        (self.library/'001.mp4').touch()
        self.load()
        self.panel._select_all()
        (self.library/'001.mp4').unlink()
        with patch.object(self.ui, 'run_catalog_batch') as run:
            self.panel._toggle()
            self.wait()
            run.assert_not_called()
        self.assertEqual(self.panel.rows, [])
        self.assertEqual(self.panel.checked, set())
        self.assertIn('没有启动任务', self.panel.status_var.get())

    def test_catalog_uses_fifteen_row_pages_and_keeps_checks_across_page_jump(self):
        from auto_pipeline_panel import PAGE_SIZE
        self.assertEqual(PAGE_SIZE, 15)
        self.panel.rows = [dict(song_no=f'{i:03}', song_name=f'歌{i}', singer_name='甲')
                           for i in range(1, 36)]
        self.panel.filtered = list(range(35))
        self.panel.page = 1
        self.panel._render()
        self.assertEqual(len(self.panel.tree.get_children()), 15)
        self.assertEqual(self.panel.range_var.get(), '当前显示第 1–15 条 / 共 35 条')
        self.panel.checked.add(0)
        self.panel.page_var.set('2')
        self.panel._jump_to_page()
        self.assertEqual(self.panel.page, 2)
        self.assertEqual(len(self.panel.tree.get_children()), 15)
        self.assertEqual(self.panel.tree.get_children()[0], '15')
        self.assertEqual(self.panel.checked, {0})
        self.panel.page_var.set('999')
        self.panel._jump_to_page()
        self.assertEqual(self.panel.page, 3)
        self.assertEqual(len(self.panel.tree.get_children()), 5)
        self.panel.page_var.set('0')
        self.panel._jump_to_page()
        self.assertEqual(self.panel.page, 3)
        self.assertEqual(self.panel.page_var.get(), '3')
