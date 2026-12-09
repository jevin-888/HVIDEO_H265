"""Run with lyrics-runtime/python.exe: regression for lyrics followed by speech."""
import unittest
import torch
from lyrics_worker import ctc_spans, _indonesian_ctc_windows


class CTCTimingTests(unittest.TestCase):
    def test_provider_clock_cannot_compress_red_dust_or_delay_ah(self):
        from pathlib import Path
        from unittest.mock import MagicMock, patch
        from lyrics_worker import _mms_ctc_align
        text = '在万丈红尘中啊找'
        vocab = {'<pad>': 0, **{char: i + 1 for i, char in enumerate(text)}}
        processor = MagicMock()
        processor.tokenizer.get_vocab.return_value = vocab
        processor.tokenizer.pad_token_id = 0
        module = type('M', (), {'AutoProcessor': type('P', (), {'from_pretrained': lambda *a, **k: processor}),
                                'Wav2Vec2ForCTC': type('F', (), {'from_pretrained': lambda *a, **k: MagicMock()})})
        logits = torch.full((100, len(vocab)), .0001)
        logits[:, 0] = .99
        peaks = [10, 20, 30, 40, 50, 60, 70, 90]
        for i, peak in enumerate(peaks):
            logits[peak, 0] = .0001
            logits[peak, i + 1] = .99
        times = [(i * .02, (i + 1) * .02) for i in range(100)]
        report = {}
        with patch.dict('sys.modules', {'transformers': module}), \
             patch('lyrics_worker._mms_model_files', return_value=Path('model')), \
             patch('lyrics_worker._ctc_emissions', return_value=(logits.log(), times)):
            cues, *_ = _mms_ctc_align(torch, Path('.'), [0] * 32000, 16000,
                ['在万丈红尘中', '啊', '找'], 'zh', 'cpu', timing_report=report,
                timed_lines=[{'start': 0.0}, {'start': .50}, {'start': 1.8}])
        self.assertEqual([cue.text for cue in cues], ['在万丈红尘中', '啊找'])
        self.assertEqual([round(u.start, 2) for cue in cues for u in cue.characters],
                         [round(i * .02, 2) for i in peaks])
        self.assertFalse(report['provider_clock_used'])

    def test_outro_speech_does_not_extend_final_word(self):
        # blank, a, b, unrelated speech x; a second weak b occurs in the outro.
        rows = [[.98,.01,.005,.005], [.01,.98,.005,.005], [.98,.01,.005,.005],
                [.01,.005,.98,.005], [.98,.01,.005,.005], [.001,.001,.10,.898],
                [.001,.001,.001,.997], [.001,.001,.001,.997]]
        spans = ctc_spans(torch.tensor(rows).log(), [1,2], 0)
        self.assertEqual(spans, {0:[1,1], 1:[3,3]})

    def test_repeated_letters_keep_separate_blank_transition(self):
        rows = [[.99,.01], [.01,.99], [.99,.01], [.01,.99], [.99,.01]]
        spans = ctc_spans(torch.tensor(rows).log(), [1,1], 0)
        self.assertEqual(spans, {0:[1,1], 1:[3,3]})

    def test_too_short_audio_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'CTC'):
            ctc_spans(torch.tensor([[.01,.99]]).log(), [1,1], 0)

    def test_interlude_background_does_not_drag_line_tail_to_noise(self):
        rows = [[.99,.003,.003,.003,.001], [.01,.98,.003,.003,.004],
                [.01,.003,.98,.003,.004], [.01,.003,.003,.98,.004]]
        rows += [[.001,.001,.001,.001,.996]] * 8
        rows += [[.001,.001,.4,.001,.597], [.01,.003,.003,.98,.004],
                 [.01,.98,.003,.003,.004], [.99,.003,.003,.003,.001]]
        logits = torch.tensor(rows).log()
        spans = ctc_spans(logits, [1,2,3,1], 0,
                          label_windows=[(0,5),(0,5),(0,16),(10,16)], background_after=[2])
        self.assertEqual(spans[1], [2,2])
        self.assertEqual(spans[3], [14,14])

    def test_chunk_windows_keep_complete_words_and_repeated_chorus_order(self):
        lines = ['satu jalan', 'ulang lagi', 'satu jalan', 'ulang lagi']
        chars = list(' '.join(lines))
        chunks = [dict(start=0, end=30, lines=lines[:2]),
                  dict(start=30, end=60, lines=lines[2:])]
        clock = [(i / 10, (i + 1) / 10) for i in range(600)]
        windows, ends = _indonesian_ctc_windows(chars, lines, chunks, clock)
        self.assertEqual(windows[0], (0,320))
        self.assertEqual(windows[22], (280,600))
        self.assertEqual(ends, [10,21,32])


if __name__ == '__main__':
    unittest.main()
