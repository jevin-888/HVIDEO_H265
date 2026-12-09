"""Language routing, model clocks, Unicode display and alignment contracts."""
import math
import subprocess
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from lyrics_languages import (QWEN_LANGUAGE_CODES, MMS_LANGUAGE_ADAPTERS,
                              MMS_CHINESE_ACOUSTIC_ALIASES, alignment_backend, subtitle_language_code)
from lyrics import Cue, LyricProject, LyricsOptions, Word, build_ass, lyrics_assets
from lyrics_worker import (_chunk_token_boundaries, _ctc_emissions, _merge_marks,
                           _mms_ctc_align, _qwen_forced_align, _recognize_chunks, _extend_vocal_line_ends)


class MultilingualAlignmentTests(unittest.TestCase):
    def test_singer_role_is_kept_in_project_and_ass_metadata(self):
        project = LyricProject('song.mp4', 3, [Cue(1, 2, '아파트',
            [Word('아파트', 1, 2)], role='合')], language='Korean')
        result = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn(',歌词,合,0000,0000,0360,,', result)
        self.assertIn('合: ', result)
        self.assertIn('아파트', result)

    def test_missing_character_aligns_acoustic_token_but_exports_original(self):
        import torch
        processor = MagicMock()
        processor.tokenizer.get_vocab.return_value = {'<pad>': 0, '至': 1, '息': 2}
        processor.tokenizer.pad_token_id = 0
        factory = MagicMock()
        module = SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: processor),
                                 Wav2Vec2ForCTC=SimpleNamespace(from_pretrained=factory))
        logits = torch.tensor([[.99,.005,.005],[.01,.98,.01], [.99,.005,.005],
                               [.01,.01,.98],[.99,.005,.005]]).log()
        times = [(i*.02,(i+1)*.02) for i in range(5)]
        report = {}
        with patch.dict('sys.modules', {'transformers': module}), \
             patch('lyrics_worker._mms_model_files', return_value=Path('model')), \
             patch('lyrics_worker._ctc_emissions', return_value=(logits, times)):
            cues, engine, timing, language = _mms_ctc_align(torch, Path('.'), [0]*1600,16000,
                ['窒息'], 'zh', 'cpu', timing_report=report)
        self.assertEqual(cues[0].text, '窒息')
        self.assertEqual([u.text for u in cues[0].characters], ['窒','息'])
        self.assertAlmostEqual(cues[0].characters[0].start, .02)
        self.assertEqual(report['acoustic_aliases'], {'窒':'至'})
        project = LyricProject('song.mp4',1,cues,language=language,timing=timing)
        result = build_ass(project,Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn('窒', result)
        self.assertNotIn('至', result)
        # A model dictionary that already knows the actual character must
        # use its class and must not report an alias that wasn't applied.
        processor.tokenizer.get_vocab.return_value = {'<pad>':0,'窒':1,'息':2}
        report={}
        with patch.dict('sys.modules', {'transformers': module}), \
             patch('lyrics_worker._mms_model_files', return_value=Path('model')), \
             patch('lyrics_worker._ctc_emissions', return_value=(logits,times)):
            _mms_ctc_align(torch,Path('.'),[0]*1600,16000,['窒息'],'zh','cpu',timing_report=report)
        self.assertEqual(report['acoustic_aliases'], {})

    def test_unmapped_character_rejected_before_loading_or_running_model(self):
        processor = MagicMock()
        processor.tokenizer.get_vocab.return_value = {'<pad>':0,'至':1}
        processor.tokenizer.pad_token_id = 0
        factory = MagicMock()
        module = SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=lambda *a,**k:processor),
                                 Wav2Vec2ForCTC=SimpleNamespace(from_pretrained=factory))
        with patch.dict('sys.modules',{'transformers':module}), \
             patch('lyrics_worker._mms_model_files',return_value=Path('model')), \
             patch('lyrics_worker._ctc_emissions') as forward:
            with self.assertRaisesRegex(ValueError,'龘'):
                _mms_ctc_align(MagicMock(),Path('.'),[0]*1600,16000,['窒龘'],'zh','cpu')
        factory.assert_not_called()
        forward.assert_not_called()

    def test_missing_chinese_character_uses_bundled_pinyin_alias(self):
        import torch
        processor = MagicMock()
        # “昧” is absent in the simplified Chinese head; “妹” has the same
        # reading and is present in this minimal test vocabulary.
        processor.tokenizer.get_vocab.return_value = {'<pad>': 0, '妹': 1}
        processor.tokenizer.pad_token_id = 0
        factory = MagicMock()
        module = SimpleNamespace(
            AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **k: processor),
            Wav2Vec2ForCTC=SimpleNamespace(from_pretrained=factory))
        logits = torch.tensor([[.99, .01], [.01, .99]]).log()
        report = {}
        with patch.dict('sys.modules', {'transformers': module}), \
             patch('lyrics_worker._mms_model_files', return_value=Path('model')), \
             patch('lyrics_worker._ctc_emissions', return_value=(logits, [(0, .1), (.1, .2)])):
            cues, _, _, _ = _mms_ctc_align(torch, Path('.'), [0] * 1600, 16000,
                                           ['昧'], 'zh', 'cpu', timing_report=report)
        self.assertEqual(cues[0].text, '昧')
        self.assertEqual(report['acoustic_aliases'], {'昧': '妹'})

    def test_every_selectable_language_has_an_alignment_backend(self):
        self.assertEqual(len(QWEN_LANGUAGE_CODES) - 1, 30)
        for code in QWEN_LANGUAGE_CODES:
            backend, folder = alignment_backend(code)
            self.assertIn(backend, ('auto', 'ctc', 'qwen', 'mms'))
            if code != 'auto':
                self.assertTrue(folder)
            if backend == 'mms':
                self.assertIn(code, MMS_LANGUAGE_ADAPTERS)
        self.assertEqual(alignment_backend('zh')[0], 'mms')
        self.assertEqual(alignment_backend('id')[0], 'ctc')
        self.assertEqual(alignment_backend('en')[0], 'mms')
        with self.assertRaises(ValueError): alignment_backend('xx')

    def test_selection_requires_only_its_own_model_and_nonempty_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            options = LyricsOptions(model_dir=folder, asr_language='vi')
            _, _, rows = lyrics_assets(options)
            self.assertEqual([row[0] for row in rows], ['Qwen3-ASR', 'mms-1b-all'])
            self.assertIn('adapter.vie.safetensors', rows[-1][1])
            self.assertNotIn('adapter.ara.safetensors', rows[-1][1])
            _, _, rows = lyrics_assets(LyricsOptions(model_dir=folder, asr_language='zh'))
            self.assertEqual(rows[-1][0], 'mms-1b-all')
            self.assertIn('adapter.cmn-script_simplified.safetensors', rows[-1][1])
            self.assertFalse(rows[-1][2])

    def test_auto_routes_detected_language_and_rejects_mixed_chunks(self):
        import numpy as np
        model = MagicMock()
        model.transcribe.return_value = [SimpleNamespace(text='hello', language='English')]
        rows, language, chunks = _recognize_chunks(model, np.zeros(10), 1, 'independent', 'auto')
        self.assertEqual(language, 'en')
        self.assertEqual(chunks[0]['end'], 10)
        self.assertIsNone(model.transcribe.call_args.kwargs['language'])
        model.transcribe.side_effect = [[SimpleNamespace(text='hello', language='English')],
                                       [SimpleNamespace(text='你好', language='Chinese')]]
        with self.assertRaisesRegex(ValueError, '混合'):
            _recognize_chunks(model, np.zeros(40), 1, 'independent', 'auto')

    def test_long_song_boundaries_come_from_transcript_not_audio_proportions(self):
        tokens = ['first', 'verse', 'chorus', 'ending']
        chunks = [dict(lines=['first verse chorus']), dict(lines=['ending'])]
        self.assertEqual(_chunk_token_boundaries(tokens, chunks), [0, 3, 4])
        with self.assertRaisesRegex(ValueError, '差异'):
            _chunk_token_boundaries(tokens, [dict(lines=['wrong song']), dict(lines=['nothing'])])

    def test_qwen_keeps_exact_units_and_timestamps_and_rejects_invalid_outputs(self):
        fake = MagicMock()
        fake.aligner_processor.encode_timestamp.return_value = (['你', '好'], '')
        fake.align.return_value = [[SimpleNamespace(text='你', start_time=.48, end_time=.8),
                                   SimpleNamespace(text='好', start_time=.88, end_time=1.36)]]
        module = SimpleNamespace(Qwen3ForcedAligner=MagicMock())
        module.Qwen3ForcedAligner.from_pretrained.return_value = fake
        with patch.dict('sys.modules', {'qwen_asr': module}), patch('lyrics_worker._forced_aligner_dir', return_value=Path('model')):
            cues, _, _, _ = _qwen_forced_align(MagicMock(), Path('.'), [0] * 20, 10, ['你好'], 'zh', 'cpu')
            self.assertEqual([(w.start, w.end) for w in cues[0].words], [(.48, .8), (.88, 1.36)])
            self.assertEqual(cues[0].text, '你好')
            fake.align.return_value[0][1].text = '错'
            with self.assertRaisesRegex(ValueError, '文字'):
                _qwen_forced_align(MagicMock(), Path('.'), [0] * 20, 10, ['你好'], 'zh', 'cpu')
            fake.align.return_value[0][1].text = '好'
            fake.align.return_value[0][1].start_time = .88
            fake.align.return_value[0][1].end_time = .88
            with self.assertRaisesRegex(ValueError, '零时长'):
                _qwen_forced_align(MagicMock(), Path('.'), [0] * 20, 10, ['你好'], 'zh', 'cpu')
            fake.align.return_value[0][0].end_time = 1.2
            with self.assertRaisesRegex(ValueError, '重叠'):
                _qwen_forced_align(MagicMock(), Path('.'), [0] * 20, 10, ['你好'], 'zh', 'cpu')
            fake.align.return_value[0][0].end_time = .8
            fake.align.return_value[0][1].end_time = math.nan
            with self.assertRaisesRegex(ValueError, '无效'):
                _qwen_forced_align(MagicMock(), Path('.'), [0] * 20, 10, ['你好'], 'zh', 'cpu')

    def test_chunk_alignment_discards_adjacent_lyric_context(self):
        fake = MagicMock()
        fake.aligner_processor.encode_timestamp.side_effect = lambda text, _: (list(text), '')
        def units(times):
            return [SimpleNamespace(text=text, start_time=lo, end_time=hi)
                    for text, (lo, hi) in zip('你好再见', times)]
        fake.align.side_effect = [
            [units([(1, 1.5), (1.5, 2), (30.4, 30.8), (30.8, 31.2)])],
            [units([(0, 0), (0, 0), (6.4, 6.8), (6.8, 7.2)])],
        ]
        module = SimpleNamespace(Qwen3ForcedAligner=MagicMock())
        module.Qwen3ForcedAligner.from_pretrained.return_value = fake
        chunks = [dict(start=0, end=30, lines=['你好']), dict(start=30, end=60, lines=['再见'])]
        with patch.dict('sys.modules', {'qwen_asr': module}), patch('lyrics_worker._forced_aligner_dir', return_value=Path('model')):
            cues, _, _, _ = _qwen_forced_align(MagicMock(), Path('.'), [0] * 60, 1, ['你好', '再见'], 'zh', 'cpu', chunks)
        self.assertEqual([c.text for c in cues], ['你好', '再见'])
        self.assertEqual((cues[0].start, cues[0].end), (1, 2))
        self.assertAlmostEqual(cues[1].start, 30.4)
        self.assertAlmostEqual(cues[1].end, 31.2)
        self.assertTrue(all(call.kwargs['text'] == '你 好 再 见' for call in fake.align.call_args_list))

    def test_ass_preserves_cjk_spacing_uppercase_and_has_no_video_tail(self):
        project = LyricProject('x.mp4', 100, [Cue(.48, 1.36, '你好',
            [Word('你', .48, .8), Word('好', .88, 1.36)])], language='Chinese')
        result = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn('{\\K32}你{\\k8}{\\K48}好', result)
        self.assertIn('0:00:01.36,歌词', result)
        self.assertNotIn('0:01:40.00,歌词', result)
        project = LyricProject('x.mp4', 5, [Cue(1, 2, 'hello world',
            [Word('hello', 1, 1.5), Word('world', 1.5, 2)])], language='English')
        self.assertIn('{\\K50}HELLO {\\K50}WORLD', build_ass(project, Path(__file__).with_name('lyrics_template.ass')))

    def test_combining_marks_remain_with_their_base_character(self):
        units = _merge_marks([Word('ก', 1, 1.02, .9), Word('้', 1.02, 1.04, .8), Word('า', 1.04, 1.1, .9)])
        self.assertEqual([w.text for w in units], ['ก้', 'า'])
        self.assertEqual((units[0].start, units[0].end), (1, 1.04))

    def test_vocal_release_extends_only_the_last_ctc_peak_and_respects_next_line(self):
        import numpy as np
        first_char = Word('一', 1, 1.02)
        next_char = Word('二', 2, 2.02)
        first = Cue(1, 1.02, '一', [Word('一', 1, 1.02)], [first_char])
        second = Cue(2, 2.02, '二', [Word('二', 2, 2.02)], [next_char])
        vocal = np.zeros(500)
        vocal[100:140] = .1
        vocal[200:260] = .1
        _extend_vocal_line_ends([first, second], vocal, 100)
        self.assertEqual((first.start, second.start), (1, 2))
        self.assertAlmostEqual(first.end, 1.4)
        self.assertAlmostEqual(second.end, 2.6)
        self.assertLess(second.end, 5)
        vocal[100:220] = .1
        first_char.end = first.words[0].end = first.end = 1.02
        _extend_vocal_line_ends([first, second], vocal, 100)
        self.assertLessEqual(first.end, second.start - .04)

    def test_subtitle_metadata_uses_iso639_2(self):
        self.assertEqual(subtitle_language_code('English'), 'eng')
        self.assertEqual(subtitle_language_code('Chinese'), 'zho')
        self.assertEqual(subtitle_language_code('Indonesian'), 'ind')
        self.assertEqual(subtitle_language_code('Malay'), 'msa')
        self.assertEqual(subtitle_language_code('unknown'), 'und')

    def test_ctc_frame_clock_is_not_stretched_to_audio_length(self):
        import numpy as np
        import torch
        class Model:
            config = SimpleNamespace(conv_kernel=[10], conv_stride=[5])
            def __call__(self, audio):
                frames = (audio.shape[-1] - 10) // 5 + 1
                return SimpleNamespace(logits=torch.zeros(1, frames, 3))
        def processor(audio, **_):
            return SimpleNamespace(input_values=torch.tensor(audio)[None])
        logits, times = _ctc_emissions(torch, processor, Model(), np.zeros(1600, dtype='float32'), 16000, 'cpu')
        self.assertEqual(len(times), logits.shape[0])
        self.assertAlmostEqual(times[0][0], 2 / 16000)
        self.assertAlmostEqual(times[1][0] - times[0][0], 5 / 16000)
        self.assertLess(times[-1][1], .1)

    def test_embedded_python_can_import_neighboring_worker_resources(self):
        root = Path(__file__).resolve().parent
        runtime = root / 'lyrics-runtime' / 'python.exe'
        if not runtime.is_file():
            self.skipTest('embedded lyrics runtime not installed')
        result = subprocess.run([str(runtime), '-B', str(root / 'lyrics_worker.py'), '--help'],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--request', result.stdout)

    def test_worker_removes_pyinstaller_bundle_from_sidecar_import_path(self):
        root = Path(__file__).resolve().parent
        runtime = root / 'lyrics-runtime' / 'python.exe'
        if not runtime.is_file():
            self.skipTest('embedded lyrics runtime not installed')
        with tempfile.TemporaryDirectory() as folder:
            bundle = Path(folder)
            (bundle / 'lyrics_worker.py').write_bytes((root / 'lyrics_worker.py').read_bytes())
            (bundle / 'lyrics_languages.py').write_bytes((root / 'lyrics_languages.py').read_bytes())
            # This is the same Python 3.14 extension that PyInstaller places
            # beside the extracted worker. A fixed worker must ignore it.
            wrong = Path(sys.base_prefix) / 'DLLs' / '_ctypes.pyd'
            if not wrong.is_file():
                self.skipTest('Python 3.14 _ctypes test extension unavailable')
            (bundle / '_ctypes.pyd').write_bytes(wrong.read_bytes())
            code = ("import importlib.util,sys; p=sys.argv[1]; s=importlib.util.spec_from_file_location('probe_worker',p); "
                    "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); import torch; print(torch.__version__)")
            result = subprocess.run([str(runtime), '-B', '-c', code, str(bundle / 'lyrics_worker.py')],
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
