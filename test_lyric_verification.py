"""Independent Qwen recognition, language mapping and reference verification."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from lyrics import Cue, LyricProject, LyricsOptions, load_project, save_project, verification_summary
from lyrics_worker import (_clean_reference_lines, _load_qwen, _qwen_lines,
                           compare_lyrics, main)
from lyrics_languages import QWEN_LANGUAGE_CODES


class VerificationTests(unittest.TestCase):
    def test_reference_role_prefixes_are_removed_before_alignment(self):
        lines, labels = _clean_reference_lines([
            '合:아파트 아파트', '女：Uh uh huh uh huh', '男:It is whatever',
            '아파트 아파트',
        ])
        self.assertEqual(lines, ['아파트 아파트', 'Uh uh huh uh huh', 'It is whatever', '아파트 아파트'])
        self.assertEqual(labels, ['合', '女', '男', ''])

    def test_unknown_colon_text_is_not_removed(self):
        lines, labels = _clean_reference_lines(['Verse: 아파트 아파트'])
        self.assertEqual(lines, ['Verse: 아파트 아파트'])
        self.assertEqual(labels, [''])

    def test_repeated_chorus_does_not_jump_to_a_later_occurrence_after_edits(self):
        # Real production failure: greedy matching reported 53% on almost
        # identical text, mapping verse 1 to a later repeated chorus.
        verse = ['如果我能看得见', '就能轻易的分辨白天黑夜', '我望向你的脸']
        chorus = ['你是我的眼', '带我领略四季的变换', '你是我的眼', '带我阅读浩瀚的书海']
        reference = verse + chorus + verse + chorus + chorus
        observed = ['如果我能看得见就能轻易地分辨白天黑夜我望向你的脸']
        observed += ['你是我的眼带我领略四季的变换你是我的眼在我阅读浩瀚的书海']
        observed += ['如果我能看得见就能轻易的分辨白天黑夜我望向你的脸']
        observed += ['你是我的眼带我领略四季的变换你是我的眼带我远渡浩瀚的书海']
        observed += ['你是我的眼带我领略四季的变换你是我的眼带我阅读浩瀚的书海']
        report = compare_lyrics(reference, observed)
        self.assertGreater(report['score'], .94)
        self.assertFalse(report['major_difference'])
        self.assertEqual(report['lines'][-1]['score'], 1)
        self.assertEqual(report['lines'][0]['score'], 1)

    def test_normalization_ignores_case_punctuation_and_asr_line_breaks(self):
        report = compare_lyrics(['HATI-HATI!', 'di jalan.'], ['hati hati di jalan'])
        self.assertEqual(report['score'], 1)
        self.assertFalse(report['needs_review'])
        self.assertEqual([row['score'] for row in report['lines']], [1, 1])
        self.assertEqual(report['recognized_lines'], 1)

    def test_omitted_verse_does_not_shift_all_later_line_comparisons(self):
        report = compare_lyrics(['satu dua', 'hilang seluruh baris', 'tiga empat'], ['satu dua tiga empat'])
        self.assertTrue(report['needs_review'])
        self.assertTrue(report['lines'][1]['needs_review'])
        self.assertEqual(report['lines'][2]['score'], 1)

    def test_wrong_song_and_empty_asr_are_not_marked_matching(self):
        self.assertTrue(compare_lyrics(['satu dua'], ['xyz abc'])['needs_review'])
        self.assertFalse(compare_lyrics(['satu dua'], [])['available'])

    def test_missing_single_word_is_flagged_even_with_high_overall_similarity(self):
        report = compare_lyrics(['Dari cinta rumit yang kau jalani'], ['Dari cinta yang kau jalani'])
        self.assertGreater(report['score'], .72)
        self.assertTrue(report['needs_review'])
        self.assertTrue(report['lines'][0]['needs_review'])

    def test_qwen_iso_language_maps_to_bundled_sdk_full_name(self):
        model = MagicMock()
        model.transcribe.return_value = [type('Result', (), {'text': 'Satu dua\ntiga empat'})()]
        self.assertEqual(_qwen_lines(model, [], 16000, 'independent', 'id'), ['Satu dua', 'tiga empat'])
        self.assertEqual(model.transcribe.call_args.kwargs['language'], 'Indonesian')
        _qwen_lines(model, [], 16000, 'independent', 'auto')
        self.assertIsNone(model.transcribe.call_args.kwargs['language'])
        with self.assertRaises(ValueError):
            _qwen_lines(model, [], 16000, 'independent', 'xx')

    def test_qwen_supported_language_codes_are_exposed_and_mapped(self):
        model = MagicMock()
        model.transcribe.return_value = [type('Result', (), {'text': 'hello world'})()]
        self.assertIn('en', QWEN_LANGUAGE_CODES)
        self.assertEqual(_qwen_lines(model, [], 16000, 'independent', 'en'), ['hello world'])
        self.assertEqual(model.transcribe.call_args.kwargs['language'], 'English')

    def test_larger_model_load_failure_uses_existing_small_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'Qwen3-ASR-0.6B').mkdir()
            (root / 'Qwen3-ASR-0.6B' / 'config.json').touch()
            model_class = MagicMock()
            model_class.from_pretrained.side_effect = [RuntimeError('out of memory'), 'small model']
            with patch('lyrics_worker._qwen_model_dir', return_value=(root / 'Qwen3-ASR-1.7B', 'Qwen3-ASR-1.7B')):
                model, name = _load_qwen(MagicMock(), model_class, root, 'cpu')
            self.assertEqual(model, 'small model')
            self.assertIn('0.6B', name)

    def test_old_projects_load_and_new_reports_round_trip(self):
        project = LyricProject('song.mp4', 5, [Cue(1, 2, 'satu dua')])
        old = asdict(project)
        old.pop('lyric_verification')
        self.assertEqual(LyricProject.from_dict(old).lyric_verification, {})
        project.lyric_verification = compare_lyrics(['satu dua'], ['satu dua'])
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'project.json'
            save_project(project, target)
            self.assertEqual(load_project(target).lyric_verification, project.lyric_verification)
        self.assertIn('文本相似度', verification_summary(project.lyric_verification))
        LyricsOptions(asr_language='auto').validate()
        LyricsOptions(asr_language='en').validate()
        with self.assertRaises(ValueError): LyricsOptions(asr_language='xx').validate()

    def test_align_mode_calls_qwen_without_reference_prompt_and_keeps_reference(self):
        torch, sf, transformers, qwen_asr = [MagicMock() for _ in range(4)]
        torch.get_num_threads.return_value = 4
        sf.read.return_value = (np.zeros(32000, dtype=np.float32), 16000)
        processor = transformers.AutoProcessor.from_pretrained.return_value
        processor.tokenizer.get_vocab.return_value = dict(zip('abcdefghijklmnopqrstuvwxyz|', range(1, 28)))
        processor.tokenizer.pad_token_id = 0
        aligner = transformers.AutoModelForCTC.from_pretrained.return_value.to.return_value.eval.return_value
        logits = aligner.return_value.logits.__getitem__.return_value.log_softmax.return_value.cpu.return_value
        logits.shape = (100, 28)
        logits.__getitem__.return_value.exp.return_value.mean.return_value = .9
        qwen = qwen_asr.Qwen3ASRModel.from_pretrained.return_value
        qwen.transcribe.return_value = [type('Result', (), {'text': 'satu salah'})()]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            request = dict(schema=1, mode='align', source='song.mp4', audio='audio.wav', duration=2,
                           model_dir=folder, engine='cpu', reference_lines=['satu dua'], asr_language='id')
            (root / 'request.json').write_text(json.dumps(request), encoding='utf-8')
            with patch.dict('sys.modules', dict(torch=torch, soundfile=sf, transformers=transformers, qwen_asr=qwen_asr)), \
                 patch('lyrics_worker._qwen_model_dir', return_value=(root, 'Qwen3-ASR-1.7B')), \
                 patch('lyrics_worker.ctc_spans', side_effect=lambda _, ids, blank, **kwargs: {i: [i * 3 + 1, i * 3 + 2] for i in range(len(ids))}):
                main(root / 'request.json', root / 'result.json')
            project = load_project(root / 'result.json')
        self.assertEqual(qwen.transcribe.call_count, 1)
        self.assertNotIn('satu dua', qwen.transcribe.call_args.kwargs['context'])
        self.assertEqual(project.cues[0].text, 'satu dua')
        self.assertEqual(project.lyric_verification['recognized_text'], ['satu salah'])
        self.assertEqual(project.lyric_verification['recognizer'], 'Qwen3-ASR-1.7B')


if __name__ == '__main__':
    unittest.main()
