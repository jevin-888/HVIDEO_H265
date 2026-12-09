import unittest
from pathlib import Path
import numpy as np
from lyrics import Cue, LyricProject, Word, build_ass, verification_text
from lyrics_worker import (_extend_vocal_line_ends, _audit_ctc_peaks, apply_timing_offset,
                           _split_long_chinese_cues, _refine_chinese_tail_outliers)


class TimingAuditTests(unittest.TestCase):
    def test_qwen_tail_recheck_preserves_other_starts_and_next_line(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        chars = [Word('不', 1, 1.02, .9), Word('行', 8, 8.02, .001)]
        cue = Cue(1, 8.02, '不行', [Word('不行', 1, 8.02)], chars)
        following = Cue(10, 10.5, '未', [Word('未', 10, 10.5)], [Word('未', 10, 10.5)])
        audio = np.zeros(1200); audio[100:300] = .1
        result = [SimpleNamespace(text='不', start_time=.25, end_time=.45),
                  SimpleNamespace(text='行', start_time=.75, end_time=2.2)]
        aligner = SimpleNamespace(align=lambda **kw: [result])
        module = SimpleNamespace(Qwen3ForcedAligner=SimpleNamespace(from_pretrained=lambda *a, **kw: aligner))
        with patch.dict('sys.modules', qwen_asr=module), \
             patch('lyrics_worker._forced_aligner_dir', return_value=Path('model')):
            rows = _refine_chinese_tail_outliers([cue, following], audio, 100, Path('.'), 'cpu',
                                                SimpleNamespace(float32='float32'))
        self.assertEqual(rows[0]['status'], 'repaired')
        self.assertAlmostEqual(chars[-1].start, 1.5)
        self.assertEqual(chars[0].start, 1)
        self.assertEqual(following.start, 10)
        self.assertAlmostEqual(cue.end, 2.95)

    def test_tail_without_vocal_pause_does_not_get_guessed_duration(self):
        chars = [Word('不', 1, 1.02, .9), Word('行', 8, 8.02, .001)]
        cue = Cue(1, 8.02, '不行', [Word('不行', 1, 8.02)], chars)
        rows = _refine_chinese_tail_outliers([cue], np.ones(1000), 100, Path('.'), 'cpu', None)
        self.assertEqual(rows[0]['status'], 'unresolved')
        self.assertEqual(chars[-1].start, 8)

    def test_long_chinese_line_splits_before_clause_at_character_onset(self):
        text = '最怕这样就是带给你永远的伤害'
        chars = [Word(char, 10 + index * .2, 10.1 + index * .2, .9)
                 for index, char in enumerate(text)]
        cue = Cue(9.8, 13.0, text, [Word(text, 10, 13, .9)], chars)
        split = _split_long_chinese_cues([cue])
        self.assertEqual([row.text for row in split], ['最怕这样就是', '带给你永远的伤害'])
        self.assertAlmostEqual(split[0].start, chars[0].start)
        self.assertAlmostEqual(split[1].start, chars[6].start)
        self.assertEqual(len(split[0].characters), 6)
        self.assertEqual(len(split[1].characters), 8)

    def test_long_chinese_line_keeps_first_phrase_boundary(self):
        text = '不要问我一生曾经爱过多少人'
        chars = [Word(char, 20 + index * .2, 20.1 + index * .2, .9)
                 for index, char in enumerate(text)]
        cue = Cue(20, 24, text,
                  [Word(text[:4], chars[0].start, chars[3].end, .9),
                   Word(text[4:], chars[4].start, chars[-1].end, .9)], chars)
        split = _split_long_chinese_cues([cue])
        self.assertEqual(''.join(row.text for row in split), text)
        self.assertEqual([row.text for row in split], ['不要问我', '一生曾经爱过多少人'])
        self.assertAlmostEqual(split[1].start, chars[4].start)

    def test_long_chinese_line_prefers_phrase_pause_over_balancing(self):
        text = '最怕这样就是带给你永远的伤害'
        starts = [134.64, 134.88, 135.12, 135.38, 135.58, 135.82,
                  136.08, 136.54, 136.80, 137.44, 137.86, 138.38, 138.60, 139.04]
        chars = [Word(char, start, start + .02, .9) for char, start in zip(text, starts)]
        cue = Cue(starts[0], chars[-1].end, text, [Word(text, starts[0], chars[-1].end)], chars)
        rows = _split_long_chinese_cues([cue])
        self.assertEqual([row.text for row in rows], ['最怕这样就是带给你', '永远的伤害'])
        self.assertEqual([unit.start for row in rows for unit in row.characters], starts)

    def test_ah_at_reference_line_end_moves_with_next_phrase(self):
        first_text = '在万丈红尘中'
        first_chars = [Word(char, 10 + i * .2, 10.1 + i * .2, .9) for i, char in enumerate(first_text)]
        ah = Word('啊', 11.4, 12.4, .9)
        next_text = '找个人爱我'
        next_chars = [Word(char, 12.5 + i * .2, 12.6 + i * .2, .9) for i, char in enumerate(next_text)]
        cues = [Cue(10, 11.3, first_text, [Word(first_text, 10, 11.3)], first_chars + [ah]),
                Cue(12.5, 13.6, next_text, [Word(next_text, 12.5, 13.6)], next_chars)]
        rows = _split_long_chinese_cues(cues)
        self.assertEqual([row.text for row in rows], [first_text, '啊' + next_text])
        self.assertAlmostEqual(rows[1].characters[0].start, ah.start)

    def test_continuous_short_transition_uses_acoustic_boundary_without_moving_next_line(self):
        chars = [Word('一', 1.0, 1.02, .9), Word('二', 1.5, 1.52, .9)]
        cues = [Cue(1.0, 1.52, '一二', [Word('一二', 1.0, 1.52)], chars),
                Cue(2.0, 2.02, '三', [Word('三', 2.0, 2.02)], [Word('三', 2.0, 2.02, .9)])]
        audio = np.zeros(400)
        audio[100:200] = .1
        _extend_vocal_line_ends(cues, audio, 100)
        self.assertAlmostEqual(cues[1].start, 2.0)
        self.assertLessEqual(cues[0].end, cues[1].start)
        self.assertAlmostEqual(chars[-1].end, 2.0)

    def test_unresolved_tail_does_not_use_next_line_boundary_as_duration(self):
        chars = [Word('残', 1.0, 1.02, .9), Word('忍', 1.02, 1.04, .9)]
        next_chars = [Word('劝', 1.2, 1.22, .9)]
        cues = [Cue(1.0, 1.04, '残忍', [Word('残忍', 1.0, 1.04)], chars),
                Cue(1.2, 1.22, '劝', [Word('劝', 1.2, 1.22)], next_chars)]
        audio = np.zeros(240)
        audio[100:110] = .1
        audit = _extend_vocal_line_ends(cues, audio, 100)
        self.assertAlmostEqual(chars[-1].end, 1.04)
        self.assertIn('vocal_release_unresolved', audit['lines'][0]['flags'])

    def test_unknown_long_tail_never_gets_fixed_duration_or_entire_pause(self):
        chars = [Word('伤', 1, 1.02, .9), Word('害', 1.5, 1.52, .9)]
        cue = Cue(1, 1.52, '伤害', [Word('伤害', 1, 1.52)], chars)
        next_cue = Cue(12, 12.02, '你', [Word('你', 12, 12.02)], [Word('你', 12, 12.02)])
        audio = np.full(1400, .1)
        audit = _extend_vocal_line_ends([cue, next_cue], audio, 100)
        self.assertAlmostEqual(chars[-1].end, 1.52)
        self.assertEqual(next_cue.start, 12)
        self.assertIn('vocal_release_unresolved', audit['lines'][0]['flags'])

    def test_playback_offset_moves_cue_words_and_characters_together(self):
        chars = [Word('a', 31.46, 31.60, .9), Word('b', 31.60, 31.90, .8)]
        cue = Cue(31.46, 35.74, 'ab', [Word('ab', 31.46, 35.74, .8)], chars)
        shifted = apply_timing_offset([cue], .54, 40.0)[0]
        self.assertAlmostEqual(shifted.start, 32.00, places=6)
        self.assertAlmostEqual(shifted.end, 36.28, places=6)
        self.assertAlmostEqual(shifted.words[0].start, 32.00, places=6)
        self.assertAlmostEqual(shifted.characters[0].start, 32.00, places=6)
        self.assertAlmostEqual(shifted.characters[1].end, 32.44, places=6)

    def test_playback_offset_clips_final_cue_to_duration(self):
        cue = Cue(9.8, 10.0, 'a', [Word('a', 9.8, 10.0, .8)], [Word('a', 9.8, 10.0, .8)])
        shifted = apply_timing_offset([cue], .54, 10.0)[0]
        self.assertLessEqual(shifted.end, 10.0)
        self.assertLessEqual(shifted.words[0].end, shifted.end)
        self.assertLessEqual(shifted.characters[0].end, shifted.end)

    def test_indonesian_long_internal_gap_is_reported_and_not_swept(self):
        chars = [Word('n', 1, 1.02, .01), Word('k', 9, 9.02, .8), Word('u', 9.04, 9.1, .9)]
        cue = Cue(1, 9.1, 'nku', [Word('nku', 1, 9.1)], chars)
        audit = _audit_ctc_peaks([cue])
        self.assertEqual(audit['long_gap_units'], 1)
        self.assertEqual(audit['low_confidence_units'], 1)
        project = LyricProject('x.mp4', 10, [cue], language='Indonesian', timing='ctc-peaks')
        ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn('{\\K2}N{\\k798}{\\K2}K', ass)
        self.assertNotIn('{\\K800}N', ass)

    def test_interior_pause_is_not_swept_and_model_onsets_are_preserved(self):
        # A sung character ends at 1.3; the next starts at 1.8.
        # The old renderer swept all through the half-second pause.
        chars = [Word('一', 1, 1.02, .9), Word('二', 1.8, 1.82, .01)]
        cue = Cue(1, 1.82, '一二', [Word('一二', 1, 1.82)], chars)
        audio = np.zeros(400)
        audio[100:130] = .1
        audio[180:220] = .1
        audit = _extend_vocal_line_ends([cue], audio, 100)
        self.assertEqual([c.start for c in chars], [1, 1.8])
        self.assertAlmostEqual(chars[0].end, 1.3)
        self.assertAlmostEqual(cue.end, 2.2)
        self.assertEqual(audit['unit_count'], 2)
        self.assertEqual(audit['interior_quiet_units'], 1)
        self.assertEqual(audit['low_confidence_units'], 1)
        self.assertFalse(audit['precision_verified'])
        self.assertFalse(audit['listening_reviewed'])
        self.assertEqual(audit['lines'][0]['units'][0]['raw_peak_end'], 1.02)
        project = LyricProject('x.mp4', 4, [cue], language='Chinese', timing='mms-ctc-sweep')
        project.validate(require_words=True)
        ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn('{\\K30}一{\\k50}{\\K40}二', ass)

    def test_continuous_singing_reaches_next_onset_and_never_overlaps_next_line(self):
        chars = [Word('一', 1, 1.02, .9), Word('二', 1.5, 1.52, .9)]
        cues = [Cue(1, 1.52, '一二', [Word('一二', 1, 1.52)], chars),
                Cue(2, 2.02, '三', [Word('三', 2, 2.02)], [Word('三', 2, 2.02, .9)])]
        audio = np.zeros(400)
        audio[100:300] = .1
        audit = _extend_vocal_line_ends(cues, audio, 100)
        self.assertEqual(chars[0].end, 1.5)
        self.assertLessEqual(cues[0].end, cues[1].start)
        self.assertIn('end_limited_without_quiet', audit['lines'][0]['flags'])
        self.assertEqual(audit['line_count'], 2)

    def test_reviewed_unit_end_is_not_overwritten_by_next_start(self):
        cue = Cue(1, 2.3, '你好', [Word('你好', 1, 2.3)],
                  [Word('你', 1, 1.4), Word('好', 2, 2.3)])
        project = LyricProject('x.mp4', 4, [cue], language='Chinese', timing='reviewed-unit')
        ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn('{\\K40}你{\\k60}{\\K30}好', ass)

    def test_internal_word_hold_is_audited_before_next_word(self):
        chars = [Word('a', 1, 1.02, .9), Word('b', 2, 2.02, .9)]
        cue = Cue(1, 2.02, 'a b', [Word('a', 1, 1.02, .9), Word('b', 2, 2.02, .9)], chars)
        audio = np.zeros(400)
        audio[100:150] = .1
        audio[200:230] = .1
        report = _extend_vocal_line_ends([cue], audio, 100)
        self.assertAlmostEqual(cue.words[0].end, 1.5)
        self.assertAlmostEqual(chars[0].end, 1.5)
        self.assertEqual([w.start for w in cue.words], [1, 2])
        self.assertEqual(report['lines'][0]['words'][0]['raw_peak_end'], 1.02)
        self.assertEqual(report['lines'][0]['words'][0]['end_method'], 'vocal_release_estimate')
        project = LyricProject('x.mp4', 4, [cue], timing='ctc-vocal-sweep')
        ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn('{\\K50}A {\\k50}{\\K30}B', ass)

    def test_internal_word_cannot_sweep_into_next_word(self):
        chars = [Word('a', 1, 1.02, .9), Word('b', 1.7, 1.72, .9)]
        cue = Cue(1, 1.72, 'a b', [Word('a', 1, 1.02, .9), Word('b', 1.7, 1.72, .9)], chars)
        audio = np.zeros(400); audio[100:240] = .1
        report = _extend_vocal_line_ends([cue], audio, 100)
        self.assertLessEqual(chars[0].end, chars[1].start)
        self.assertEqual(report['lines'][0]['words'][0]['end_method'], 'next_word_limit_estimate')

    def test_sensitive_residual_tail_uses_earliest_quiet_and_stays_unverified(self):
        chars = [Word('a', 1, 1.1, .9)]
        cue = Cue(1, 1.1, 'a', [Word('a', 1, 1.1)], chars)
        audio = np.zeros(800)
        audio[100:110] = .1
        audio[110:600] = .1 * np.exp(-np.arange(490)/100)
        audit = _extend_vocal_line_ends([cue], audio, 100)
        self.assertAlmostEqual(cue.end, min(audit['lines'][0]['end_candidates'].values()))
        self.assertEqual(audit['unresolved_end_lines'], 1)
        self.assertGreater(audit['lines'][0]['end_sensitivity'], .3)
        self.assertFalse(audit['precision_verified'])
        self.assertEqual(audit['lines'][0]['units'][0]['end_method'], 'vocal_release_conservative')

    def test_report_exposes_every_unit_without_claiming_listening_review(self):
        chars = [Word('h', 1, 1.02, .9), Word('i', 1.3, 1.32, .9)]
        cue = Cue(1, 1.32, 'hi', [Word('hi', 1, 1.32)], chars)
        audio = np.zeros(400); audio[100:160] = .1
        audit = _extend_vocal_line_ends([cue], audio, 100)
        text = verification_text({'timing_audit': audit})
        self.assertIn('时间轴检查 1 行/2 字', text)
        self.assertIn('H 1.000', text)
        self.assertIn('I 1.300', text)
        self.assertIn('未经逐字试听确认', text)

    def test_vocal_onset_is_reported_as_candidate_without_moving_ctc_start(self):
        chars = [Word('a', 1.2, 1.22, .9)]
        cue = Cue(1.2, 1.22, 'a', [Word('a', 1.2, 1.22, .9)], chars)
        audio = np.zeros(400)
        audio[100:140] = .1
        report = _extend_vocal_line_ends([cue], audio, 100)
        line = report['lines'][0]
        self.assertAlmostEqual(cue.start, 1.2)
        self.assertIsNotNone(line['start_candidate'])
        self.assertEqual(line['start_method'], 'vocal_onset_candidate')
        self.assertLess(line['start_candidate'], cue.start)


if __name__ == '__main__':
    unittest.main()
