import copy
import tempfile
import unittest
from pathlib import Path

from lyrics import Cue, LyricProject, LyricsOptions, Word, build_ass, load_project, next_lyrics_target, save_project
from lyrics_worker import Word as WorkerWord, group_words, semantic_groups, split_single_transcript, transcript_lines
from lyrics_reference import parse_lyric_lines


class LyricsFormatTests(unittest.TestCase):
    def test_every_line_trims_first_word_without_changing_times_or_model_text(self):
        template = Path(__file__).with_name('lyrics_template.ass')
        for engine in ('FireRedASR2-AED', 'Qwen3-ASR'):
            with self.subTest(engine=engine):
                project = LyricProject('song.mp4', 10, [
                    Cue(1, 4, ' baby love', [Word(' baby', 1.2, 2), Word(' love', 2, 4)]),
                    Cue(5, 8, '\u3000Hello world', [Word('\u3000Hello', 5, 6), Word(' world', 6, 8)]),
                ], language='English', engine=engine)
                before = copy.deepcopy(project)
                output = build_ass(project, template)
                lines = [line.split(',', 9)[9] for line in output.splitlines()
                         if line.startswith('Dialogue:') and ',歌词,' in line]
                expected = [r'{\k20}{\K80}baby', r'{\K100}Hello']
                for line, prefix in zip(lines, expected):
                    self.assertTrue(line.lower().startswith(prefix.lower()), line)
                self.assertIn(' love', lines[0].lower())
                self.assertIn(' world', lines[1].lower())
                self.assertEqual(project, before)

    def test_failed_attempt_log_does_not_rename_numbered_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'YN10001.mp4'
            source.write_bytes(b'video')
            (Path(directory) / 'YN10001.lyrics.log').write_text('old failure', encoding='utf-8')
            self.assertEqual(next_lyrics_target(source, directory, 'YN10001.mkv').name, 'YN10001.mkv')

    def project(self):
        return LyricProject('song.mp4', 12.0, [Cue(1.0, 3.0, 'Hati hati', [Word('Hati', 1.0, 1.8, .99), Word('hati', 1.8, 3.0, .98)])])

    def test_project_round_trip_and_ass_uses_template_karaoke_tags(self):
        project = self.project()
        project.validate(require_words=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'song.lyrics.json'
            save_project(project, path)
            self.assertEqual(load_project(path).cues[0].words[1].text, 'hati')
        ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'), LyricsOptions(title='Lagu(MTV)'))
        self.assertIn('Style: 歌词,', ass)
        self.assertIn('{\\K80}HATI {\\K120}HATI', ass)
        self.assertIn('Dialogue: 0,0:00:01.00,0:00:03.00,歌词', ass)
        self.assertIn('Dialogue: 0,0:00:01.00,0:00:03.00,歌词,,0000,0000,0360,,', ass)
        self.assertIn('Dialogue: 0,0:00:00.44,0:00:07.63,歌名:,,0000,0000,0000,,Lagu', ass)
        self.assertIn('Dialogue: 0,0:00:00.44,0:00:07.63,演唱,,0000,0000,0000,,演唱:歌手',
                      build_ass(project, Path(__file__).with_name('lyrics_template.ass'),
                                LyricsOptions(title='Lagu', artist='歌手')))
        self.assertIn('Dialogue: 0,0:00:00.44,0:00:07.63,演唱,,0000,0000,0000,,演唱:刘若英',
                      build_ass(project, Path(__file__).with_name('lyrics_template.ass'),
                                LyricsOptions(title='Lagu', artist='Liu Ruo Ying')))
        self.assertIn('Dialogue: 0,0:00:00.44,0:00:07.63,出品,,0000,0000,0000,,出品:火山视觉', ass)
        self.assertNotIn('Lagu(MTV)', ass)

    def test_worker_groups_words_at_musical_pauses(self):
        words = [Word('satu', 0.0, 0.4), Word('dua', 0.5, 0.9), Word('tiga', 2.6, 3.0)]
        groups = group_words(words, 36, pause_seconds=1.5)
        self.assertEqual([cue.text for cue in groups], ['satu dua', 'tiga'])

    def test_character_sweep_covers_intra_word_ctc_blank_frames(self):
        chars = [Word('h', 1.0, 1.02), Word('i', 1.5, 1.52)]
        project = LyricProject('song.mp4', 10, [Cue(1.0, 1.8, 'hi', [Word('hi', 1.0, 1.8)], chars)])
        ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn('{\\K50}H{\\K30}I', ass)
        self.assertNotIn('{\\k48}', ass)

    def test_mixed_korean_line_keeps_english_lrc_words_together(self):
        cue = Cue(
            1.0, 4.0, '아파트 KISSY face',
            [Word('아파트', 1.0, 1.8), Word('KISSY', 1.8, 2.5), Word('face', 2.5, 4.0)],
            [
                Word('아', 1.0, 1.2), Word('파', 1.2, 1.5), Word('트', 1.5, 1.8),
                Word('K', 1.8, 1.92), Word('I', 1.92, 2.05), Word('S', 2.05, 2.18),
                Word('S', 2.18, 2.32), Word('Y', 2.32, 2.5),
                Word('f', 2.5, 2.8), Word('a', 2.8, 3.2), Word('c', 3.2, 3.6), Word('e', 3.6, 4.0),
            ],
        )
        project = LyricProject('song.mp4', 10, [cue], language='Korean')
        ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn('{\\K20}아{\\K30}파{\\K30}트', ass)
        self.assertIn('{\\K70}KISSY', ass)
        self.assertIn('{\\K150}FACE', ass)
        self.assertNotIn('{\\K12}K{\\K13}I', ass)

    def test_english_contractions_and_interword_silence_are_preserved(self):
        chars = [Word(char, 1+i*.1, 1+(i+1)*.1) for i, char in enumerate("Don't")]
        chars += [Word(char, 2+i*.1, 2+(i+1)*.1) for i, char in enumerate("I'm")]
        cue = Cue(1, 2.3, "Don't I'm", [Word("Don't", 1, 1.5), Word("I'm", 2, 2.3)], chars)
        for language in ('Chinese', 'Cantonese', 'English', 'Korean', 'Japanese'):
            project = LyricProject('song.mp4', 10, [cue], language=language, timing='mms-ctc-sweep')
            ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
            self.assertIn("{\\K50}DON'T {\\k50}{\\K30}I'M", ass)
            self.assertEqual(cue.characters, chars)

    def test_korean_spacing_does_not_merge_syllable_spans(self):
        chars = [Word(char, 1+i*.1, 1+(i+1)*.1) for i, char in enumerate('건배건배')]
        project = LyricProject('song.mp4', 10, [Cue(1, 1.4, '건배 건배',
            [Word('건배', 1, 1.2), Word('건배', 1.2, 1.4)], chars)], language='Korean', timing='ctc-peaks')
        ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn('{\\K10}건{\\K10}배 {\\K10}건{\\K10}배', ass)

    def test_chinese_embedded_english_words_preserve_boundaries(self):
        chars = [Word(c, 1+i*.1, 1+(i+1)*.1) for i, c in enumerate('恋爱ing')]
        chars += [Word(c, 2+i*.1, 2+(i+1)*.1) for i, c in enumerate('happy-ing')]
        cue = Cue(1, 3.2, '恋爱ing happy-ing',
                  [Word('恋爱ing', 1, 1.5), Word('happy-ing', 2, 2.9)], chars)
        for language in ('Chinese', 'Cantonese'):
            project = LyricProject('song.mp4', 10, [cue], language=language, timing='mms-ctc-sweep')
            original = copy.deepcopy(project)
            ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
            self.assertIn('{\\K10}恋{\\K10}爱{\\K30}ING {\\k50}{\\K90}HAPPYING{\\k30}', ass)
            self.assertEqual(project, original)

    def test_model_letter_words_group_without_crossing_reference_spaces(self):
        chars = [Word(c, 1+i*.1, 1+(i+1)*.1) for i, c in enumerate('爱orzloveyou')]
        cue = Cue(1, 2.1, '爱orz love you', list(chars), list(chars))
        project = LyricProject('song.mp4', 10, [cue], language='Chinese', timing='ctc-peaks')
        ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn('{\\K10}爱{\\K30}ORZ {\\K40}LOVE {\\K30}YOU', ass)

    def test_explicit_letter_spelling_keeps_letter_timestamps(self):
        chars = [Word(c, 1+i*.1, 1+(i+1)*.1) for i, c in enumerate('l-o-v-e')]
        for language in ('Chinese', 'English'):
            project = LyricProject('song.mp4', 10,
                [Cue(1, 1.7, 'l-o-v-e', [Word('l-o-v-e', 1, 1.7)], chars)],
                language=language, timing='mms-ctc-sweep')
            ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
            self.assertIn('{\\K10}L{\\k10}{\\K10}O{\\k10}{\\K10}V{\\k10}{\\K10}E', ass)

    def test_dash_only_units_do_not_shift_lyrics_or_mutate_project(self):
        text = '-爱—你－'
        chars = [Word(c, 1+i*.2, 1+(i+1)*.2) for i, c in enumerate(text)]
        cue = Cue(1, 2.2, text, list(chars), list(chars))
        project = LyricProject('song.mp4', 10, [cue], language='Chinese', timing='ctc-peaks')
        original = copy.deepcopy(project)
        ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn('{\\k20}{\\K20}爱{\\k20}{\\K20}你{\\k40}', ass)
        self.assertEqual(project, original)

    def test_word_only_export_filters_dash_variants_preserving_contractions(self):
        for dash in ('-', '‐', '‑', '–', '—', '－', '\u00ad', '−'):
            cue = Cue(1, 3, "happy" + dash + "ing don't",
                      [Word('happy'+dash+'ing', 1, 2), Word("don't", 2.5, 3)])
            project = LyricProject('song.mp4', 10, [cue], language='English')
            ass = build_ass(project, Path(__file__).with_name('lyrics_template.ass'))
            self.assertIn("{\\K100}HAPPYING {\\k50}{\\K50}DON'T", ass)

    def test_worker_keeps_asr_semantic_line_breaks(self):
        vocab = set('abcdefghijklmnopqrstuvwxyz|')
        lines = transcript_lines('satu dua\ntiga empat', vocab)
        words = [WorkerWord(text, i * 0.5, i * 0.5 + .4) for i, text in enumerate(('satu', 'dua', 'tiga', 'empat'))]
        cues = semantic_groups(words, lines)
        self.assertEqual([cue.text for cue in cues], ['satu dua', 'tiga empat'])

    def test_worker_splits_single_asr_line_and_keeps_character_spans(self):
        words = [WorkerWord('satu', 0.0, 0.4), WorkerWord('dua', 0.5, 0.9), WorkerWord('tiga', 2.6, 3.0)]
        chars = [WorkerWord(c, i * .1, i * .1 + .08) for i, c in enumerate('satuduatiga')]
        cues = split_single_transcript(words, chars, max_line_chars=12, pause_seconds=1.5)
        self.assertEqual([cue.text for cue in cues], ['satu dua', 'tiga'])
        self.assertEqual([''.join(c.text for c in cue.characters) for cue in cues], ['satudua', 'tiga'])

    def test_lrc_reference_discards_timestamps_and_keeps_lines(self):
        lines = parse_lyric_lines('[ar:Raim]\n[00:16.47] Dari kejauhan, tergambar cerita\n[00:20.00] Tentang kita')
        self.assertEqual(lines, ['Dari kejauhan, tergambar cerita', 'Tentang kita'])

    def test_output_name_increments_for_source_or_existing_sidecars(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / 'YN10008.mkv'
            source.touch()
            self.assertEqual(next_lyrics_target(source, directory, 'YN10008.mkv').name, 'YN10008_1.mkv')
            (folder / 'YN10008_1.ass').touch()
            self.assertEqual(next_lyrics_target(source, directory, 'YN10008.mkv').name, 'YN10008_2.mkv')
            self.assertEqual(next_lyrics_target(source, directory, 'YN10008.mkv', overwrite=True).name, 'YN10008_1.mkv')


if __name__ == '__main__':
    unittest.main()
