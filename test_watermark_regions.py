"""Timed rectangles, batch selection state, and real video transport regressions."""
import gc
import inspect
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import rk3566_h265_transcoder as app


A = (0, 0, 12, 10)
B = (20, 10, 32, 20)


class RegionTests(unittest.TestCase):
    def test_feather_never_blends_original_watermark_back_into_core(self):
        for size, rectangles in (((80, 60), ((2, 2, 20, 8), (50, 20, 79, 30))),
                                 ((80, 60), ((0, 0, 10, 10),))):
            with self.subTest(rectangles=rectangles):
                mask = app._watermark_mask(size, None, 8, rectangles=rectangles)
                original = Image.new('RGB', size, 'white')
                repaired = Image.new('RGB', size, 'black')
                result = Image.composite(repaired, original, mask)
                for rectangle in rectangles:
                    self.assertEqual(mask.crop(rectangle).getextrema(), (255, 255))
                    self.assertEqual(result.crop(rectangle).getextrema(), ((0, 0),)*3)
                self.assertEqual(mask.getpixel((40, 59)), 0)
        painted = Image.new('L', (80, 60))
        painted.paste(255, (20, 20, 40, 30))
        mask = app._watermark_mask((80, 60), None, 8, painted)
        self.assertEqual(mask.crop((20, 20, 40, 30)).getextrema(), (255, 255))
        self.assertGreater(mask.getpixel((19, 25)), 0)
        self.assertLess(mask.getpixel((19, 25)), 255)
        self.assertEqual(painted.getpixel((19, 25)), 0)

    def test_feather_has_no_half_opacity_step_at_rectangle_edge(self):
        mask = app._watermark_mask((100, 80), (30, 30, 70, 50), 8)
        samples = [mask.getpixel((x, 40)) for x in range(20, 32)]
        self.assertEqual(samples, sorted(samples))
        self.assertEqual(samples[0], 0)
        self.assertEqual(samples[-1], 255)
        self.assertLessEqual(max(b-a for a, b in zip(samples, samples[1:])), 45)
        self.assertEqual(mask.getpixel((29, 40)), mask.getpixel((70, 40)))

    def test_black_preview_boundaries_and_no_model(self):
        info = app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())
        frame = Image.new('RGB', (80, 60), (100, 120, 140))
        with patch.object(app, 'require_registration'), patch.object(app, 'probe_video', return_value=info), \
             patch.object(app, 'extract_video_frame', return_value=frame), \
             patch.object(app, 'SttnVideoModel') as model:
            for index, black in ((1, False), (2, True), (5, True), (6, False)):
                result = app.watermark_preview_frame(Path('input.mp4'), 'ffmpeg', 'ffprobe', None,
                    frame_index=index, model_kind='sttn', black_mask_regions=((A, .2, .6),), feather=20)
                self.assertEqual(result.getpixel((1, 1)), (0, 0, 0) if black else (100, 120, 140))
                self.assertEqual(result.getpixel((12, 1)), (100, 120, 140))
            model.assert_not_called()
            self.assertEqual(frame.getpixel((1, 1)), (100, 120, 140))

    def test_black_and_ai_preview_can_overlap(self):
        info = app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())
        frame = Image.new('RGB', (80, 60), (100, 120, 140))
        def repair(image, mask, *args):
            result = image.copy()
            result.paste((200, 200, 200), mask=mask)
            return result
        with patch.object(app, 'require_registration'), patch.object(app, 'probe_video', return_value=info), \
             patch.object(app, 'extract_video_frame', return_value=frame), patch.object(app, '_inpaint_frame', side_effect=repair) as inpaint:
            for fixed in (False, True):
                result = app.watermark_preview_frame(Path('input.mp4'), 'ffmpeg', 'ffprobe', A if fixed else None,
                    frame_index=4, feather=0, watermark_regions=None if fixed else ((A, .2, .6),),
                    black_mask_regions=(((4, 4, 16, 14), .3, .8),))
                self.assertEqual(result.getpixel((1, 1)), (200, 200, 200))
                self.assertEqual(result.getpixel((5, 5)), (0, 0, 0))
            self.assertEqual(inpaint.call_count, 2)
            result = app.watermark_preview_frame(Path('input.mp4'), 'ffmpeg', 'ffprobe', A,
                frame_index=4, watermark_intervals=(), black_mask_regions=((B, 0, None),))
            self.assertEqual(result.getpixel((25, 15)), (0, 0, 0))
            self.assertEqual(inpaint.call_count, 2)

    def test_black_region_type_survives_batch_scale(self):
        rows = ((A, .2, .6), (B, .3, .8, 'black'))
        _mask, scaled = app._scale_watermark_selection(Image.new('L', (80, 60)), rows, (160, 120))
        repair, black = app._split_selection_regions(scaled)
        self.assertEqual(repair, (((0, 0, 24, 20), .2, .6),))
        self.assertEqual(black, (((40, 20, 64, 40), .3, .8),))

    def test_overlap_and_exclusive_end(self):
        regions = app._normalise_watermark_regions(((A, 0.2, 0.6), (B, 0.4, None)), (80, 60), 10, 10)
        self.assertEqual(regions, ((A, (2, 5)), (B, (4, 9))))
        self.assertEqual(app._watermark_region_segments(regions, 10),
                         ((2, 3, (A,)), (4, 5, (A, B)), (6, 9, (B,))))
        self.assertEqual(app._watermark_region_segments(regions, 10, ((3, 7),)),
                         ((3, 3, (A,)), (4, 5, (A, B)), (6, 7, (B,))))
        self.assertEqual(app._watermark_region_segments(regions, 10, ()), ())
        self.assertEqual(app._watermark_region_segments((), 1), ())
        self.assertEqual(app._normalise_watermark_regions(((A, 2, 3),), (80, 60), 10, 10), ())

    def test_invalid_space_and_time(self):
        for region in (((-1, 0, 12, 10), 0, 1), ((0, 0, 81, 10), 0, 1),
                       ((1, 1, 1, 5), 0, 1), (A, -1, 2), (A, 2, 2),
                       (A, float('nan'), None), (A, 0, float('inf'))):
            with self.subTest(region=region), self.assertRaises(app.TranscodeError):
                app._normalise_watermark_regions((region,), (80, 60), 10, 10)

    def test_batch_scale_and_collision(self):
        mask = Image.new('L', (80, 60))
        mask.paste(255, A)
        resized, regions = app._scale_watermark_selection(mask, ((A, 1, 2),), (160, 120))
        self.assertEqual(resized.size, (160, 120))
        self.assertEqual(regions, (((0, 0, 24, 20), 1, 2),))
        with self.assertRaises(app.TranscodeError):
            app._scale_watermark_selection(mask, ((A, 1, 2),), (160, 90))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            sources = [folder/'a'/'same.mp4', folder/'b'/'same.mkv', folder/'same_watermark_removed.mp4']
            targets = app._watermark_output_paths(sources, folder)
            self.assertEqual(len(set(targets)), 3)
            self.assertFalse(set(targets) & set(sources))

    def test_preview_only_repairs_active_rectangles(self):
        info = app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())
        frame = Image.new('RGB', (80, 60), (15, 25, 35))
        with patch.object(app, 'require_registration'), patch.object(app, 'probe_video', return_value=info), \
             patch.object(app, 'extract_video_frame', return_value=frame), \
             patch.object(app, '_inpaint_frame', side_effect=lambda f, *args: f) as repair:
            for index, expected in ((0, None), (2, A), (4, (0, 0, 32, 20)), (6, B), (9, None)):
                repair.reset_mock()
                app.watermark_preview_frame(Path('in.mp4'), 'ffmpeg', 'ffprobe', None,
                    frame_index=index, feather=0, watermark_regions=((A, .2, .6), (B, .4, .9)))
                if expected is None:
                    repair.assert_not_called()
                else:
                    self.assertEqual(repair.call_args.args[1].getbbox(), expected)


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.panel = app.build_watermark_panel(self.root)
        self.start = self.callback('start_processing')
        self.state = self.cells(self.start)
        self.image = self.state['canvas_image']

    @staticmethod
    def cells(function):
        return dict(zip(function.__code__.co_freevars, (cell.cell_contents for cell in function.__closure__ or ())))

    def callback(self, name):
        for obj in gc.get_objects():
            if inspect.isfunction(obj) and obj.__module__ == app.__name__ and obj.__name__ == name:
                cells = self.cells(obj)
                if cells.get('window') is self.panel.widget or (hasattr(self, 'image') and cells.get('canvas_image') is self.image):
                    return obj
        raise AssertionError('Missing callback ' + name)

    def tearDown(self):
        self.panel.shutdown()
        for pending in self.root.tk.call('after', 'info'):
            self.root.tk.call('after', 'cancel', pending)
        self.root.destroy()
        self.state.clear()
        self.start = None
        gc.collect()

    def test_large_batch_wheel_scrolls_queue_and_selection_keeps_saved_regions(self):
        self.root.geometry('1100x760')
        self.root.deiconify()
        self.panel.widget.pack(fill='both', expand=True)
        self.root.update()
        add = self.callback('add_batch_files')
        batch = self.cells(add)
        select_fn = next(obj for obj in gc.get_objects()
                         if inspect.isfunction(obj) and obj.__module__ == app.__name__
                         and obj.__name__ == 'select_batch_file')
        select = self.cells(select_fn)
        queue = select['batch_list']
        temp_folder = tempfile.TemporaryDirectory(prefix='h265-batch-ui-')
        self.addCleanup(temp_folder.cleanup)
        paths = [str(Path(temp_folder.name, f'video-{i:02}-with-a-long-name.mp4').resolve()) for i in range(30)]
        for path in paths:
            Path(path).write_bytes(b'placeholder')
        with patch('tkinter.filedialog.askopenfilenames', return_value=paths):
            # Avoid reading placeholder files; this test exercises Tk selection
            # and wheel propagation, independent of video decoding.
            self.state['source_var'].set(paths[0])
            add()
        self.root.update()
        self.assertTrue(self.root.bind_all('<space>'))
        self.assertEqual(queue.size(), 30)
        self.assertEqual(batch['batch_count_var'].get(), '已添加 30 个视频')
        scroll_fn = next(obj for obj in gc.get_objects()
                         if inspect.isfunction(obj) and obj.__module__ == app.__name__
                         and obj.__name__ == 'scroll_side')
        side_canvas = self.cells(scroll_fn)['side_canvas']
        side_canvas.yview_moveto(0)
        before = side_canvas.yview()
        queue.yview_moveto(0)
        # Install the same outer wheel handler used when the pointer enters
        # the settings rail. The inner queue must stop event propagation.
        side_canvas.bind_all('<MouseWheel>', scroll_fn)
        for _ in range(10):
            queue.event_generate('<MouseWheel>', delta=-120)
        self.root.update()
        self.assertGreater(queue.yview()[0], 0)
        self.assertEqual(side_canvas.yview(), before)
        self.image.update(confirmed_mask=Image.new('L', (80, 60), 255),
                          selection_source=paths[0], regions=[(A, .2, .6)])
        with patch.object(app, 'probe_video', return_value=app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())), \
             patch.object(app, 'extract_video_frame', return_value=Image.new('RGB', (80, 60))), \
             patch('tkinter.messagebox.showerror') as error:
            queue.selection_clear(0, 'end')
            queue.selection_set(29)
            queue.event_generate('<<ListboxSelect>>')
            self.root.update()
            self.assertEqual(self.state['source_var'].get(), paths[29])
            self.assertEqual(queue.curselection(), (29,))
            self.assertEqual(self.state['source_selections'][paths[0]][1], ((A, .2, .6),))
            self.assertLessEqual(queue.yview()[0], 29/30)
            error.assert_not_called()
        clear_fn = next(obj for obj in gc.get_objects()
                        if inspect.isfunction(obj) and obj.__module__ == app.__name__
                        and obj.__name__ == 'clear_batch')
        clear_fn()
        self.assertEqual(queue.size(), 0)
        self.assertEqual(batch['batch_count_var'].get(), '尚未添加视频')

    def test_draw_confirm_update_delete_and_restore(self):
        confirm = self.callback('confirm_selection')
        cells = self.cells(confirm)
        cells.update(self.cells(cells['read_region_times']))
        cells['mode_var'].set('矩形')
        self.image.update(source_size=(80, 60), display_scale=1, display_offset=(0, 0), display_size=(80, 60))
        cells['source_var'].set(str(Path('first.mp4').resolve()))
        for x in (2, 25):
            self.callback('begin_canvas_action')(SimpleNamespace(x=x, y=2))
            self.callback('draw_canvas_action')(SimpleNamespace(x=x+10, y=12))
            self.callback('finish_drag')(SimpleNamespace(x=x+10, y=12))
        self.assertEqual(len(self.image['regions']), 2)
        cells['region_start_var'].set('0.2')
        cells['region_end_var'].set('0.6')
        confirm()
        self.assertEqual(self.image['regions'][1][1:], (.2, .6))
        self.assertIsNotNone(self.image['confirmed_mask'])
        restore = self.callback('apply_fixed_mask_template')
        info = app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())
        original = list(self.image['regions'])
        self.assertTrue(restore(Path('second.mp4'), info))
        self.assertEqual(self.image['regions'], original)
        cells['source_var'].set(str(Path('first.mp4').resolve()))
        self.assertTrue(restore(Path('first.mp4'), info))
        self.assertEqual(self.image['regions'], original)
        select = self.cells(self.callback('select_region'))
        select['region_list'].selection_clear(0, 'end')
        select['region_list'].selection_set(1)
        self.callback('select_region')()
        cells['region_end_var'].set('0.8')
        self.callback('update_region_time')()
        self.assertIsNone(self.image['confirmed_mask'])
        self.assertEqual(self.image['regions'][1][2], .8)
        self.callback('delete_region')()
        self.assertEqual(len(self.image['regions']), 1)
        confirm()
        self.assertIsNotNone(self.image['confirmed_mask'])

    def test_batch_continues_after_failure_and_restores_per_file_times(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(app, 'require_registration'), \
             patch('tkinter.messagebox.showinfo'), patch('tkinter.messagebox.showerror'):
            sources = [Path(folder)/f'{name}.mp4' for name in ('first', 'bad', 'third')]
            for path in sources:
                path.write_bytes(b'test')
            self.state['source_var'].set(str(sources[0]))
            self.state['model_var'].set(str(app.find_resource('models/sttn_det_fp32.onnx')))
            self.image.update(confirmed_mask=Image.new('L', (80, 60), 255), selection_source=str(sources[0].resolve()),
                              source_size=(80, 60), regions=[(A, .2, .6)])
            self.state['batch_sources'].extend(sources)
            self.state['source_selections'][str(sources[2].resolve())] = (Image.new('L', (80, 60), 255), ((B, .4, .8),))
            exported = []
            def export(source, target, **options):
                exported.append((source, options['watermark_regions'], options['painted_mask']))
                options['progress_callback'](.5, 'working')
                if source == sources[1]:
                    raise app.TranscodeError('bad video')
            info = app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())
            with patch.object(app, 'probe_video', return_value=info), patch.object(app, 'remove_watermark_video', side_effect=export):
                self.start()
                deadline = time.monotonic()+4
                while self.panel.is_busy() and time.monotonic() < deadline:
                    self.root.update()
                    time.sleep(.01)
            self.assertFalse(self.panel.is_busy())
            self.assertEqual([row[0] for row in exported], sources)
            self.assertEqual(exported[0][1], ((A, .2, .6),))
            self.assertEqual(exported[2][1], ((B, .4, .8),))
            self.assertTrue(all(row[2] is None for row in exported))

    def test_preview_passes_timed_regions_without_fixed_mask(self):
        with tempfile.TemporaryDirectory() as folder, patch('tkinter.messagebox.showerror') as error:
            source = Path(folder)/'first.mp4'
            source.write_bytes(b'test')
            confirm = self.cells(self.callback('confirm_selection'))
            confirm['mode_var'].set('矩形')
            self.state['source_var'].set(str(source))
            self.image.update(source_size=(80, 60), confirmed_mask=Image.new('L', (80, 60), 255),
                              selection_source=str(source.resolve()), regions=[(A, .2, .6), (B, .4, .8)])
            info = app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())
            with patch.object(app, 'probe_video', return_value=info), \
                 patch.object(app, 'watermark_preview_frame', return_value=Image.new('RGB', (80, 60))) as preview:
                self.callback('show_processed_preview')()
                deadline = time.monotonic()+4
                while self.panel.is_busy() and time.monotonic() < deadline:
                    self.root.update()
                    time.sleep(.01)
            self.assertFalse(self.panel.is_busy())
            error.assert_not_called()
            self.assertIsNone(preview.call_args.kwargs['painted_mask'])
            self.assertEqual(preview.call_args.kwargs['watermark_regions'], ((A, .2, .6), (B, .4, .8)))

    def test_black_only_preview_and_batch_do_not_require_model(self):
        with tempfile.TemporaryDirectory() as folder, patch('tkinter.messagebox.showerror') as error, \
             patch('tkinter.messagebox.showinfo'):
            source = Path(folder)/'black.mp4'
            source.write_bytes(b'test')
            self.state['source_var'].set(str(source))
            self.state['model_var'].set('')
            confirm = self.callback('confirm_selection')
            self.cells(confirm)['mode_var'].set('矩形')
            self.image.update(source_size=(80, 60), regions=[(A, .2, .6)])
            select = self.cells(self.callback('select_region'))
            select['region_list'].insert('end', 'one')
            select['region_list'].selection_set(0)
            self.callback('select_region')()
            select['region_kind_var'].set('纯黑遮罩')
            confirm()
            self.assertEqual(self.image['regions'], [(A, .2, .6, 'black')])
            info = app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())
            with patch.object(app, 'probe_video', return_value=info), \
                 patch.object(app, 'watermark_preview_frame', return_value=Image.new('RGB', (80, 60))) as preview, \
                 patch.object(app, 'remove_watermark_video') as export:
                for action in (self.callback('show_processed_preview'), self.start):
                    action()
                    deadline = time.monotonic()+4
                    while self.panel.is_busy() and time.monotonic() < deadline:
                        self.root.update()
                        time.sleep(.01)
                    self.assertFalse(self.panel.is_busy())
                for call in (preview.call_args, export.call_args):
                    self.assertEqual(call.kwargs['black_mask_regions'], ((A, .2, .6),))
                    self.assertEqual(call.kwargs['watermark_regions'], ())
                    self.assertIsNone(call.kwargs['painted_mask'])
                    self.assertIsNone(call.kwargs['model_path'])
            error.assert_not_called()

    def test_add_buttons_keep_ai_and_black_independent_through_export(self):
        with tempfile.TemporaryDirectory() as folder, patch('tkinter.messagebox.showerror') as error, \
             patch('tkinter.messagebox.showinfo'):
            source = Path(folder) / 'mixed.mp4'
            source.write_bytes(b'test')
            self.state['source_var'].set(str(source))
            self.image.update(source_size=(80, 60), display_scale=1,
                              display_offset=(0, 0), display_size=(80, 60))
            confirm = self.callback('confirm_selection')
            self.assertEqual(self.cells(confirm)['mode_var'].get(), '矩形')
            editor = self.cells(self.callback('select_region'))
            actions = self.cells(self.callback('update_action_state'))['action_buttons']

            def draw(rect):
                left, top, right, bottom = rect
                self.callback('begin_canvas_action')(SimpleNamespace(x=left, y=top))
                self.callback('draw_canvas_action')(SimpleNamespace(x=right-1, y=bottom-1))
                self.callback('finish_drag')(SimpleNamespace(x=right-1, y=bottom-1))

            actions['region_add_ai'].invoke()
            editor['region_start_var'].set('.2')
            editor['region_end_var'].set('.6')
            draw(A)
            confirm()
            self.assertIsNotNone(self.image['confirmed_mask'])
            actions['region_add_black'].invoke()
            self.assertEqual(self.image['regions'], [(A, .2, .6)])
            self.assertEqual(editor['region_list'].curselection(), ())
            editor['region_start_var'].set('.4')
            editor['region_end_var'].set('.8')
            draw(B)
            # Beginning another AI region must commit pending time edits but
            # must not change the existing black rectangle's type.
            editor['region_end_var'].set('.9')
            actions['region_add_ai'].invoke()
            expected = [(A, .2, .6), (B, .4, .9, 'black')]
            self.assertEqual(self.image['regions'], expected)
            confirm()
            self.assertEqual(self.image['regions'], expected)
            label = self.cells(self.callback('update_action_state'))['selection_status_var']
            self.assertEqual(label.get(), '已确认：修复 1 个 / 遮罩 1 个')
            info = app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())
            with patch.object(app, 'probe_video', return_value=info), \
                 patch.object(app, 'watermark_preview_frame', return_value=Image.new('RGB', (80, 60))) as preview, \
                 patch.object(app, 'remove_watermark_video') as export:
                for action in (self.callback('show_processed_preview'), self.start):
                    action()
                    deadline = time.monotonic() + 4
                    while self.panel.is_busy() and time.monotonic() < deadline:
                        self.root.update()
                        time.sleep(.01)
                    self.assertFalse(self.panel.is_busy())
                for call in (preview.call_args, export.call_args):
                    self.assertEqual(call.kwargs['watermark_regions'], ((A, .2, .6),))
                    self.assertEqual(call.kwargs['black_mask_regions'], ((B, .4, .9),))
            error.assert_not_called()

    def test_add_region_during_processing_does_not_change_selection(self):
        self.image['regions'] = [(A, .2, .6)]
        self.state['busy']['value'] = True
        self.callback('update_action_state')()
        actions = self.cells(self.callback('update_action_state'))['action_buttons']
        for key in ('region_add_ai', 'region_add_black'):
            self.assertEqual(str(actions[key].cget('state')), 'disabled')
        self.callback('add_region')('纯黑遮罩')
        self.assertEqual(self.image['regions'], [(A, .2, .6)])
        self.state['busy']['value'] = False

    def test_black_drawing_stays_black_after_confirm_select_ai_and_clear(self):
        self.image.update(source_size=(80, 60), display_scale=1,
                          display_offset=(0, 0), display_size=(80, 60))
        editor = self.cells(self.callback('select_region'))
        actions = self.cells(self.callback('update_action_state'))['action_buttons']
        def draw(rect):
            left, top, right, bottom = rect
            self.callback('begin_canvas_action')(SimpleNamespace(x=left, y=top))
            self.callback('draw_canvas_action')(SimpleNamespace(x=right-1, y=bottom-1))
            self.callback('finish_drag')(SimpleNamespace(x=right-1, y=bottom-1))
            self.root.update()
        # Existing AI selection must not change the persistent drawing tool.
        draw(A)
        actions['region_add_black'].invoke()
        draw(B)
        self.callback('confirm_selection')()
        self.root.update()
        editor['region_list'].selection_clear(0, 'end')
        editor['region_list'].selection_set(0)
        editor['region_list'].event_generate('<<ListboxSelect>>')
        self.root.update()
        self.assertEqual(editor['region_kind_var'].get(), 'AI 修复')
        draw((40, 30, 60, 40))
        self.callback('confirm_selection')()
        self.assertEqual(self.image['regions'], [(A, 0, None), (B, 0, None, 'black'),
                                                ((40, 30, 60, 40), 0, None, 'black')])
        self.assertEqual(str(actions['region_add_black'].cget('relief')), 'sunken')
        self.callback('clear_mask')()
        self.root.update()
        draw(B)
        self.assertEqual(self.image['regions'], [(B, 0, None, 'black')])
        actions['region_add_ai'].invoke()
        draw(A)
        self.assertEqual(self.image['regions'], [(B, 0, None, 'black'), (A, 0, None)])

    def test_black_drag_shows_translucent_overlay_and_scaled_corner_markers(self):
        original = Image.new('RGB', (80, 60), 'white')
        self.image.update(source_size=(80, 60), display_scale=.5, display_offset=(10, 20),
                          display_size=(40, 30), current_image=original)
        self.callback('add_region')('纯黑遮罩')
        captured = []
        photo_image = app.ImageTk.PhotoImage
        def capture(image, **kwargs):
            captured.append(image.copy())
            return photo_image(image, **kwargs)
        with patch.object(app.ImageTk, 'PhotoImage', side_effect=capture):
            self.callback('begin_canvas_action')(SimpleNamespace(x=20, y=25))
            self.callback('draw_canvas_action')(SimpleNamespace(x=25.5, y=29.5))
        self.assertEqual(self.image['rectangle'], B)
        overlay = captured[-1]
        self.assertEqual(overlay.size, (40, 30))
        self.assertEqual(overlay.getpixel((10, 5)), (0, 0, 0, 100))
        self.assertEqual(overlay.getpixel((15, 9)), (0, 0, 0, 100))
        self.assertEqual(overlay.getpixel((16, 10))[3], 0)
        self.assertEqual(original.getextrema(), ((255, 255),) * 3)
        canvas = self.cells(self.callback('redraw_selection_overlays'))['canvas']
        selection = canvas.find_withtag('selection')
        boxes = [item for item in selection if canvas.type(item) == 'rectangle']
        self.assertEqual(len(boxes), 6)  # Contrast border, outline, four corner markers.
        self.assertEqual(canvas.coords(boxes[1]), [20, 25, 26, 30])
        self.assertEqual(canvas.itemcget(boxes[1], 'fill'), '')
        texts = [canvas.itemcget(item, 'text') for item in selection if canvas.type(item) == 'text']
        self.assertEqual(texts, ['遮罩 1 · 12×10 像素'])
        self.callback('finish_drag')(SimpleNamespace(x=25.5, y=29.5))
        self.callback('confirm_selection')()
        self.assertEqual(self.image['regions'], [(B, 0, None, 'black')])
        self.image['show_overlay'] = False
        self.callback('redraw_selection_overlays')()
        self.assertEqual(canvas.find_withtag('selection'), ())
        self.assertEqual(canvas.find_withtag('paint'), ())

    def test_black_type_restored_for_each_source(self):
        restore = self.callback('apply_fixed_mask_template')
        self.state['source_selections'][str(Path('black.mp4').resolve())] = (
            Image.new('L', (80, 60), 255), ((A, .2, .6, 'black'), (B, .3, .9)))
        info = app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())
        self.assertTrue(restore(Path('black.mp4'), info))
        self.assertEqual(self.image['regions'], [(A, .2, .6, 'black'), (B, .3, .9)])
        editor = self.cells(self.callback('select_region'))
        self.assertEqual(editor['region_list'].curselection(), (0,))
        self.assertEqual(editor['region_kind_var'].get(), '纯黑遮罩')
        self.callback('confirm_selection')()
        self.assertEqual(self.image['regions'], [(A, .2, .6, 'black'), (B, .3, .9)])

    def test_confirm_then_change_kind_keeps_selected_region_and_export_type(self):
        with tempfile.TemporaryDirectory() as folder, patch('tkinter.messagebox.showerror') as error, \
             patch('tkinter.messagebox.showinfo'):
            source = Path(folder) / 'confirmed.mp4'
            source.write_bytes(b'test')
            self.state['source_var'].set(str(source))
            self.state['model_var'].set('')
            self.image.update(source_size=(80, 60), display_scale=1,
                              display_offset=(0, 0), display_size=(80, 60))
            editor = self.cells(self.callback('select_region'))
            self.callback('begin_canvas_action')(SimpleNamespace(x=0, y=0))
            self.callback('draw_canvas_action')(SimpleNamespace(x=11, y=9))
            self.callback('finish_drag')(SimpleNamespace(x=11, y=9))
            confirm = self.callback('confirm_selection')
            confirm()
            self.root.update()
            self.assertEqual(editor['region_list'].curselection(), (0,))
            editor['region_kind_var'].set('纯黑遮罩')
            # Exercise the real combobox event, including queued list events.
            selector = self.cells(self.callback('update_action_state'))['region_kind_selector']
            selector.event_generate('<<ComboboxSelected>>')
            self.root.update()
            self.assertEqual(self.image['regions'], [(A, 0, None, 'black')])
            self.assertIsNone(self.image['confirmed_mask'])
            confirm()
            self.root.update()
            self.assertEqual(editor['region_kind_var'].get(), '纯黑遮罩')
            info = app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())
            with patch.object(app, 'probe_video', return_value=info), \
                 patch.object(app, 'watermark_preview_frame', return_value=Image.new('RGB', (80, 60))) as preview, \
                 patch.object(app, 'remove_watermark_video') as export:
                for action in (self.callback('show_processed_preview'), self.start):
                    action()
                    deadline = time.monotonic() + 4
                    while self.panel.is_busy() and time.monotonic() < deadline:
                        self.root.update()
                        time.sleep(.01)
                    self.assertFalse(self.panel.is_busy())
                for call in (preview.call_args, export.call_args):
                    self.assertEqual(call.kwargs['black_mask_regions'], ((A, 0, None),))
                    self.assertEqual(call.kwargs['watermark_regions'], ())
            error.assert_not_called()


class ExportTests(unittest.TestCase):
    def test_out_of_video_black_time_fails_before_model_or_overwrite(self):
        info = app.VideoInfo(80, 60, 10, '10/1', 10, 1, 'yuv420p', ())
        with tempfile.TemporaryDirectory() as folder, patch.object(app, 'require_registration'), \
             patch.object(app, 'probe_video', return_value=info), patch.object(app, 'probe_media', return_value=info), \
             patch.object(app, 'SttnVideoModel') as model:
            target = Path(folder) / 'output.mp4'
            target.write_bytes(b'existing output')
            for rows in (((A, 2, 3),), ((A, 0, None), (B, 2, 3))):
                with self.assertRaisesRegex(app.TranscodeError, '没有视频帧'):
                    app.remove_watermark_video(Path(folder)/'input.mp4', target, ffmpeg='ffmpeg', ffprobe='ffprobe',
                        rectangle=None, model_kind='sttn', model_path=Path(__file__), overwrite=True,
                        black_mask_regions=rows)
            model.assert_not_called()
            self.assertEqual(target.read_bytes(), b'existing output')

    def test_black_export_matches_time_in_plain_and_sttn_pipelines(self):
        ffmpeg, ffprobe = app.find_binary('ffmpeg'), app.find_binary('ffprobe')
        class Model:
            engine_label = 'CPU'
            cuda_error = None
            timings_lock = threading.Lock()
            timings = {'frame_conversion': 0.0}
            session = None
            def __init__(self, *args, **kwargs):
                pass
            def repair_rgb_frames(self, frames, size, mask, reference_frames):
                return frames
            def close(self):
                pass
        original_submit = app._VideoFrameWriter.submit
        with tempfile.TemporaryDirectory() as folder, patch.object(app, 'require_registration'):
            source = Path(folder)/'input.mp4'
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'color=white:s=80x60:r=10:d=1',
                            '-f', 'lavfi', '-i', 'sine=duration=1', '-c:v', 'libx264', '-c:a', 'aac', str(source)],
                           check=True, **app._hidden_process_options())
            for codec, label in ((codec, label) for codec in ('h264', 'hevc') for label in ('black-only', 'CPU', 'GPU · CUDA')):
                with self.subTest(codec=codec, pipeline=label):
                    frames = []
                    def submit(writer, data):
                        if data is not None:
                            frames.append(Image.frombytes('RGB', (80, 60), bytes(data)))
                        return original_submit(writer, data)
                    Model.engine_label = label
                    target = Path(folder)/f'output-{len(label)}.mp4'
                    with patch.object(app, 'SttnVideoModel', Model), patch.object(app._VideoFrameWriter, 'submit', submit):
                        app.remove_watermark_video(source, target, ffmpeg=ffmpeg, ffprobe=ffprobe, rectangle=None,
                            model_kind='sttn', model_path=None if label == 'black-only' else Path(__file__),
                            compute_engine='cpu', video_codec=codec, feather=15, overwrite=True,
                            watermark_regions=() if label == 'black-only' else ((A, .1, .7),),
                            black_mask_regions=((A, .2, .6), (B, .4, .8)))
                    self.assertEqual(len(frames), 10)
                    for index, frame in enumerate(frames):
                        for point, active in (((1, 1), 2 <= index < 6), ((25, 15), 4 <= index < 8)):
                            if active:
                                self.assertEqual(frame.getpixel(point), (0, 0, 0))
                            else:
                                self.assertGreater(min(frame.getpixel(point)), 240)
                        self.assertGreater(min(frame.getpixel((50, 40))), 240)
                    metrics = json.loads(target.with_suffix('.performance.json').read_text(encoding='utf-8'))
                    self.assertEqual(metrics['video_codec'], codec)
                    self.assertEqual(metrics['black_mask_frames'], 6)
                    self.assertEqual(metrics['selection']['black_regions_frames'], [[list(A), [2, 5]], [list(B), [4, 7]]])
                    self.assertEqual(metrics['selection']['black_opacity'], 255)
                    self.assertEqual(metrics['frames_written'], 10)
                    decoded = subprocess.run([ffmpeg, '-v', 'error', '-i', str(target), '-f', 'rawvideo',
                        '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True, **app._hidden_process_options()).stdout
                    self.assertEqual(len(decoded), 80 * 60 * 3 * 10)
                    for index in range(10):
                        frame = Image.frombytes('RGB', (80, 60), decoded[index*14400:(index+1)*14400])
                        for point, active in (((5, 5), 2 <= index < 6), ((25, 15), 4 <= index < 8)):
                            if active:
                                self.assertLessEqual(max(frame.getpixel(point)), 3)
                            else:
                                self.assertGreater(min(frame.getpixel(point)), 235)
                    self.assertEqual(app.probe_video(ffprobe, target).frame_count, 10)
                    output = app.probe_media(ffprobe, target)
                    self.assertEqual(len(output.audio_streams), 1)
                    self.assertEqual(output.video_codec, codec)
                    self.assertEqual(output.video_tag, 'avc1' if codec == 'h264' else 'hvc1')
                    with self.assertRaises(app.TranscodeError):
                        app.verify_output(app.probe_media(ffprobe, source), output, 'copy',
                                          video_codec='hevc' if codec == 'h264' else 'h264')
                    self.assertFalse(list(Path(folder).glob('.*')))

    def test_real_ffmpeg_export_respects_mask_changes(self):
        ffmpeg, ffprobe = app.find_binary('ffmpeg'), app.find_binary('ffprobe')
        masks = []
        class Model:
            engine_label = 'CPU'
            cuda_error = None
            timings_lock = threading.Lock()
            timings = {'frame_conversion': 0.0}
            session = None
            def __init__(self, *args, **kwargs):
                pass
            def repair_rgb_frames(self, frames, size, mask, reference_frames):
                masks.extend([mask.getbbox()] * len(frames))
                return frames
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as folder, patch.object(app, 'require_registration'):
            source, target = Path(folder)/'input.mp4', Path(folder)/'output.mp4'
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=80x60:r=10:d=1',
                            '-f', 'lavfi', '-i', 'sine=duration=1', '-c:v', 'libx264', '-c:a', 'aac', str(source)],
                           check=True, **app._hidden_process_options())
            with patch.object(app, 'SttnVideoModel', Model):
                app.remove_watermark_video(source, target, ffmpeg=ffmpeg, ffprobe=ffprobe, rectangle=None,
                    model_kind='sttn', model_path=Path(__file__), compute_engine='cpu', feather=0,
                    watermark_regions=((A, .2, .6), (B, .4, .8)))
            self.assertEqual(masks, [A, A, (0, 0, 32, 20), (0, 0, 32, 20), B, B])
            self.assertEqual(app.probe_video(ffprobe, target).frame_count, 10)
            self.assertEqual(len(app.probe_media(ffprobe, target).audio_streams), 1)
            metrics = json.loads(target.with_suffix('.performance.json').read_text(encoding='utf-8'))
            self.assertEqual(metrics['repair_frames'], 6)
            self.assertEqual(metrics['frames_written'], 10)
            self.assertFalse(list(Path(folder).glob('.*')))


if __name__ == '__main__':
    unittest.main()
