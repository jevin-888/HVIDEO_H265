"""Real FFmpeg output-contract checks; ASR/OCR/network are controlled fixtures."""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import auto_pipeline as pipeline
from lyrics import Cue, Word, LyricProject
from timeline_alignment import TimelineAlignment


class PipelineOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='h265-output-check-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project_root = Path(__file__).parent
        self.source = self.root / '60000114.mp4'
        self.out = self.root / 'out'
        self.app = SimpleNamespace(
            find_binary=lambda name: str(self.project_root / 'tools' / (name + '.exe')),
            find_resource=lambda name: str(self.project_root / name),
            _hidden_process_options=lambda: {})
        subprocess.run([self.app.find_binary('ffmpeg'), '-v', 'error',
            '-f', 'lavfi', '-i', 'color=size=320x240:duration=1',
            '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1',
            '-f', 'lavfi', '-i', 'sine=frequency=880:duration=1',
            '-map', '0:v', '-map', '1:a', '-map', '2:a', '-c:v', 'libx264', '-c:a', 'aac',
            str(self.source)], check=True, capture_output=True, timeout=30)
        self.options = pipeline.PipelineOptions(source=self.source, mv_source='',
            output=self.out / 'wrong-name.mkv', song_no='60000114',
            catalog_row=dict(song_no='60000114', song_name='朋友¹ （MTV）', singer_name='甲'))
        self.stack = self.enterContext(ExitStack())
        def download(app, service, source, target, duration, **kwargs):
            self.assertEqual(kwargs['title'], '朋友')
            self.assertNotIn('¹', kwargs['version_title'])
            shutil.copy2(source, target)
            target.with_name('mv-search.json').write_text('{}')
            kwargs['task_log'].write('MV 匹配记录', 'controlled local fixture')
            return None, duration, TimelineAlignment(0, 0, 0, 0, 1, 0), []
        def align(app, service, source, target, *args, **kwargs):
            shutil.copy2(source, target)
        self.stack.enter_context(patch.object(pipeline, '_download_matching_mv', side_effect=download))
        self.stack.enter_context(patch.object(pipeline, '_align_video', side_effect=align))
        self.detector = self.stack.enter_context(patch.object(pipeline, 'detect_overlay_regions',
            return_value=SimpleNamespace(rectangles=(), method='rapidocr-no-text-detected', error='', samples=3, diagnostics={}, as_dict=lambda: {'method': 'fixture'})))
        self.stack.enter_context(patch.object(pipeline, '_find_reference_lines', return_value=(['朋友'], 'fixture', '', [])))
        project = LyricProject(str(self.source), 1, [Cue(.1, .8, '朋友', [Word('朋', .1, .4), Word('友', .4, .8)])], language='Chinese')
        self.recognize = self.stack.enter_context(patch.object(pipeline.LyricsService, 'recognize', return_value=project))

    def test_success_retains_only_numbered_mkv_ass_log_with_real_mux(self):
        result = pipeline.run_pipeline(self.app, self.options)
        self.assertEqual({p.name for p in self.out.iterdir()}, {'60000114.mkv', '60000114.ass', '60000114.error.log'})
        self.assertEqual(result.output.name, '60000114.mkv')
        self.assertEqual(result.ass.name, '60000114.ass')
        streams = pipeline._probe(self.app, self.app.find_binary('ffprobe'), result.output)['streams']
        self.assertEqual([s['codec_type'] for s in streams], ['video', 'audio', 'audio', 'subtitle'])
        self.assertEqual(streams[-1]['codec_name'], 'ass')
        self.assertNotIn('diagnostics_path', self.detector.call_args.kwargs)
        log = result.log.read_text(encoding='utf-8-sig')
        self.assertIn('逐字识别数据', log)
        self.assertIn('合成校验与审核信息', log)
        self.assertIn('覆盖层检测', log)
        self.assertIn('朋友', result.ass.read_text(encoding='utf-8-sig'))
        self.assertNotIn('¹', result.ass.read_text(encoding='utf-8-sig'))

    def test_failure_cleans_work_and_retry_appends_same_numbered_log(self):
        self.recognize.side_effect = RuntimeError('controlled recognition failure')
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, 'controlled recognition failure'):
                pipeline.run_pipeline(self.app, self.options)
        self.assertEqual({p.name for p in self.out.iterdir()}, {'60000114.error.log'})
        self.assertEqual((self.out/'60000114.error.log').read_text(encoding='utf-8-sig').count('流水线失败'), 2)
        self.recognize.side_effect = None
        pipeline.run_pipeline(self.app, self.options)
        self.assertEqual({p.name for p in self.out.iterdir()}, {'60000114.mkv', '60000114.ass', '60000114.error.log'})

    def test_ass_collision_rolls_back_video_and_preserves_existing_subtitle(self):
        self.out.mkdir()
        (self.out/'60000114.ass').write_text('existing subtitle', encoding='utf-8')
        with self.assertRaisesRegex(pipeline.PipelineError, '结果已存在'):
            pipeline.run_pipeline(self.app, self.options)
        self.assertEqual({p.name for p in self.out.iterdir()}, {'60000114.ass', '60000114.error.log'})
        self.assertEqual((self.out/'60000114.ass').read_text(encoding='utf-8'), 'existing subtitle')

    def test_invalid_number_cannot_escape_output_or_use_windows_device(self):
        for code in ('../bad', 'CON', 'lpt1', 'bad/path'):
            with self.subTest(code=code), self.assertRaisesRegex(pipeline.PipelineError, '编号无效'):
                pipeline.run_pipeline(self.app, replace(self.options, song_no=code))
        self.assertFalse(self.out.exists())
