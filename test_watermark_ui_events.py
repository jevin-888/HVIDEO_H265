"""Verify worker progress never waits for Tk's UI thread."""
import inspect
from pathlib import Path
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import patch

from PIL import Image
import rk3566_h265_transcoder as app


class ProgressQueueTests(unittest.TestCase):
    def test_worker_finishes_while_ui_loop_is_paused(self):
        root = tk.Tk()
        root.withdraw()
        panel = None
        try:
            panel = app.build_watermark_panel(root)
            # Reach the real button's closure, rather than duplicate its logic.
            def descendants(widget):
                yield widget
                for child in widget.winfo_children():
                    yield from descendants(child)
            self.assertTrue(any(widget.winfo_class() == 'Button' and widget.cget('text') == '开始处理' for widget in descendants(panel.widget)))
            # Tk wraps the callback in CallWrapper; find the registered closure.
            import gc
            callbacks = [obj for obj in gc.get_objects() if inspect.isfunction(obj) and obj.__name__ == 'start_processing'
                         and obj.__module__ == app.__name__]
            self.assertEqual(len(callbacks), 1)
            start = callbacks[0]
            closure = dict(zip(start.__code__.co_freevars, [cell.cell_contents for cell in start.__closure__]))
            with tempfile.TemporaryDirectory(prefix='h265-ui-events-') as folder:
                source = Path(folder)/'source.mp4'; source.write_bytes(b'input')
                closure['source_var'].set(str(source))
                self.assertEqual(closure['codec_var'].get(), 'H.265')
                closure['codec_var'].set('H.264')
                closure['model_var'].set(str(app.find_resource('models/sttn_det_fp32.onnx')))
                closure['canvas_image']['confirmed_mask'] = Image.new('L', (80,60), 255)
                closure['canvas_image']['selection_source'] = str(source.resolve())
                closure['canvas_image']['source_size'] = (80,60)
                info = app.VideoInfo(80,60,30.0,'30/1',30,1.0,'yuv420p',())
                done = threading.Event()
                def export(*args, **kwargs):
                    self.assertEqual(kwargs['video_codec'], 'h264')
                    kwargs['engine_callback']('GPU · CUDA')
                    for index in range(20):
                        kwargs['progress_callback'](index/20, 'working')
                    done.set()
                with patch.object(app, 'remove_watermark_video', side_effect=export), \
                     patch.object(app, 'probe_video', return_value=info), \
                     patch.object(app, 'require_registration'), \
                     patch('tkinter.messagebox.showinfo'), patch('tkinter.messagebox.showerror'):
                    start()
                    # Do not call root.update while the worker is publishing.
                    self.assertTrue(done.wait(1), 'Worker blocked on the UI message loop')
                    deadline = time.monotonic()+2
                    while panel.is_busy() and time.monotonic()<deadline:
                        root.update()
                        time.sleep(0.01)
                    self.assertFalse(panel.is_busy())
        finally:
            if panel is not None:
                panel.shutdown()
            for pending in root.tk.call('after', 'info'):
                root.tk.call('after', 'cancel', pending)
            root.destroy()


if __name__ == '__main__':
    unittest.main()
