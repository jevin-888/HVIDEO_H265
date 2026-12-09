import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import patch

from auto_pipeline import (_download_matching_mv, _align_video, _karaoke_subtitle_evidence,
                          PipelineError)
from kugou_downloader import KugouVideo, search_mv_candidates, resolve_kugou_artist
from lyrics_log import LyricsTaskLog
from timeline_alignment import TimelineAlignment, estimate_alignment


class Response:
    def __init__(self, rows): self.rows = rows
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self): return json.dumps(dict(data=dict(info=self.rows))).encode()


class CandidateTests(unittest.TestCase):
    def test_karaoke_labels_are_explicitly_disqualified(self):
        from kugou_downloader import _looks_like_karaoke
        for title in ('歌曲 KTV版', '歌曲 Karaoke', '歌曲 卡拉 OK', '歌曲（卡拉OK字幕）', '歌曲 歌词版'):
            with self.subTest(title=title):
                self.assertTrue(_looks_like_karaoke(title))
        self.assertFalse(_looks_like_karaoke('歌曲 MV'))

    def test_duration_ranking_version_and_distinct_hashes(self):
        def row(hash, duration, title='伤心1999', artist='王杰'):
            return dict(mvhash=hash, duration=duration, songname=title,
                        songname_original='伤心1999', singername=artist)
        rows = [row('short', 117), row('full', 229), row('full', 228),
                row('cover', 229, artist='翻唱歌手'), row('live', 230, '伤心1999 (Live)'),
                dict(mvhash='other', duration=229, songname_original='其他歌曲', singername='王杰')]
        with patch('kugou_downloader.urlopen', side_effect=lambda *a, **k: Response(rows)):
            results = search_mv_candidates('伤心1999', '王杰', source_duration=229)
            self.assertEqual([r['mvhash'] for r in results], ['full', 'short', 'live'])
            live = search_mv_candidates('伤心1999', '王杰', source_duration=229, version_title='伤心1999(演唱会)')
            self.assertEqual(live[0]['mvhash'], 'live')

    def test_search_page_error_does_not_discard_other_pages(self):
        row = dict(mvhash='ok', songname='歌', singername='歌手', duration=200)
        with patch('kugou_downloader.urlopen', side_effect=[TimeoutError('page1'), Response([row])]):
            self.assertEqual(search_mv_candidates('歌', '歌手')[0]['mvhash'], 'ok')

    def test_pinyin_artist_matches_kugou_chinese_name(self):
        row = dict(mvhash='sun-nan', songname='拯救', songname_original='拯救',
                   singername='孙楠', duration=260)
        with patch('kugou_downloader.urlopen', side_effect=lambda *a, **k: Response([row])):
            self.assertEqual(search_mv_candidates('拯救', 'Sun Nan')[0]['mvhash'], 'sun-nan')

    def test_resolve_pinyin_artist_to_provider_chinese_name(self):
        row = dict(filename='拯救', singername='孙楠', duration=348)
        with patch('kugou_downloader.urlopen', return_value=Response([row])):
            self.assertEqual(resolve_kugou_artist('拯救', 'Sun Nan'), '孙楠')

    def test_resolve_collaboration_uses_matching_chinese_part(self):
        row = dict(filename='拯救', singername='孙楠、韩红', duration=348)
        with patch('kugou_downloader.urlopen', return_value=Response([row])):
            self.assertEqual(resolve_kugou_artist('拯救', 'Sun Nan'), '孙楠')

    def test_ambiguous_homophone_is_not_guessed(self):
        rows = [dict(filename='歌', singername=name) for name in ('张宇', '张羽')]
        with patch('kugou_downloader.urlopen', return_value=Response(rows)):
            self.assertEqual(resolve_kugou_artist('歌', 'Zhang Yu'), 'Zhang Yu')

    def test_alias_cannot_override_requested_singer_pronunciation(self):
        with patch('kugou_downloader.urlopen', return_value=Response([
                dict(filename='歌', singername='韩红')])):
            self.assertEqual(resolve_kugou_artist('歌', 'Sun Nan', artist_aliases=['韩红']), 'Sun Nan')

    def test_canonical_candidate_is_reranked_ahead_of_short_song(self):
        song = dict(mvhash='short', songname='歌', singername='歌手', duration=200)
        canonical = dict(hash='full', filename='歌', singername='歌手', duration=300)
        with patch('kugou_downloader.urlopen', side_effect=[Response([song]), Response([canonical])]):
            rows = search_mv_candidates('歌', '歌手', source_duration=300, pages=1)
        self.assertEqual([r['mvhash'] for r in rows], ['full', 'short'])

    def test_sparse_song_search_adds_canonical_mv_endpoint_rows(self):
        song = dict(mvhash='short', songname='麦恩莉', songname_original='麦恩莉',
                    singername='方大同', duration=288)
        canonical = dict(hash='canonical', filename='麦恩莉', singername='方大同', duration=287)
        with patch('kugou_downloader.urlopen', side_effect=[Response([song]), Response([]),
                Response([canonical]), Response([])]):
            rows = search_mv_candidates('麦恩莉', '方大同', source_duration=294)
        self.assertEqual({row['mvhash'] for row in rows}, {'short', 'canonical'})


class SelectionTests(unittest.TestCase):
    def test_repeated_static_bottom_lyric_is_subtitle_evidence(self):
        detections = [
            {'status': 'complete', 'shape': [540, 960], 'detections': [
                {'text': '副歌重复句', 'confidence': .98, 'rectangle': [250, 500, 700, 535]}]}
            for _ in range(4)
        ]
        result = _karaoke_subtitle_evidence(SimpleNamespace(
            diagnostics={'dynamic_subtitle_regions': [], 'frames': detections}))
        self.assertTrue(result['detected'])
        self.assertEqual(len(result['observations']), 4)

    def test_acoustic_offset_beyond_old_eight_second_limit(self):
        import numpy as np
        rng = np.random.default_rng(42)
        source = rng.normal(size=(1200, 48)).astype(np.float32)
        candidate = np.concatenate([rng.normal(size=(120, 48)).astype(np.float32), source])
        with patch('timeline_alignment._audio_features', side_effect=[source, candidate]), \
             patch('timeline_alignment._features', side_effect=lambda x: x):
            alignment = estimate_alignment('ffmpeg', 'source', 'candidate', 120, 132, max_offset=30)
        self.assertAlmostEqual(alignment.offset, 12, places=1)
        self.assertLess(alignment.spread, .2)
        self.assertGreater(alignment.confidence, .99)
        self.assertAlmostEqual(alignment.pad_tail, 0, places=1)

    def test_negative_offset_duration_includes_head_padding(self):
        import numpy as np
        rng = np.random.default_rng(43)
        source = rng.normal(size=(1200, 48)).astype(np.float32)
        with patch('timeline_alignment._audio_features', side_effect=[source, source[10:]]), \
             patch('timeline_alignment._features', side_effect=lambda x: x):
            alignment = estimate_alignment('ffmpeg', 'source', 'candidate', 120, 119)
        self.assertAlmostEqual(alignment.pad_head, 1, places=1)
        self.assertAlmostEqual(alignment.pad_tail, 0, places=1)

    def run_selection(self, directory, durations, alignments, *, cancel=False, detail_error=False, visual_checks=None):
        folder = Path(directory)
        log = LyricsTaskLog(folder/'song.process.log')
        service = SimpleNamespace(ffmpeg='ffmpeg', ffprobe='ffprobe', task_log=log)
        app = SimpleNamespace(_hidden_process_options=lambda: {})
        stop = threading.Event()
        candidates = [dict(mvhash=str(i), songname='歌', singername='歌手', duration=229) for i in range(len(durations))]
        def resolve(row):
            if detail_error and row['mvhash'] == '0': raise ValueError('详情不可用')
            return KugouVideo('page/' + row['mvhash'], 'media/' + row['mvhash'])
        def download(url, target, **kwargs):
            target.write_bytes(url.encode())
            if cancel: stop.set()
        def probe(app, ffprobe, path):
            i = int(path.stem.rsplit('-', 1)[1]) - 1
            return dict(format=dict(duration=durations[i]), streams=[dict(codec_type='audio'), dict(codec_type='video')])
        with patch('auto_pipeline.search_mv_candidates', return_value=candidates), \
             patch('auto_pipeline.resolve_mv_candidate', side_effect=resolve), \
             patch('auto_pipeline.download_file', side_effect=download), \
             patch('auto_pipeline.detect_overlay_regions', side_effect=visual_checks, return_value=SimpleNamespace(
                 method='rapidocr-no-text-detected', error='', samples=12, rectangles=(),
                 diagnostics={'dynamic_subtitle_regions': []})), \
             patch('auto_pipeline._probe', side_effect=probe), \
             patch('auto_pipeline.estimate_alignment', side_effect=alignments) as align:
            result = _download_matching_mv(app, service, folder/'original.mp4', folder/'selected.mp4', 229,
                title='歌', artist='歌手', artist_aliases=(), version_title='歌(MTV)',
                cancel_event=stop, progress_callback=None, download_progress=None, task_log=log)
        return result, align.call_count

    def test_unstable_then_good_with_durable_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = TimelineAlignment(1, 1, 0, 0, .7, 3, ('偏移不稳定',))
            good = TimelineAlignment(1, 1, 0, 0, .95, .1)
            result, calls = self.run_selection(directory, [117.88, 230, 230], [bad, good])
            self.assertEqual(calls, 2)  # both candidates undergo acoustic matching
            self.assertEqual(result[0].media_url, 'media/1')
            self.assertEqual((Path(directory)/'selected.mp4').read_bytes(), b'media/1')
            report = json.loads((Path(directory)/'mv-search.json').read_text(encoding='utf-8'))
            self.assertEqual([a['status'] for a in report['attempts']], ['rejected', 'selected'])
            self.assertEqual(report['attempts'][0]['actual_duration'], 117.88)
            self.assertEqual(list(Path(directory).glob('mv-candidate-*')), [])

    def test_shortage_over_two_seconds_is_allowed_after_acoustic_match(self):
        with tempfile.TemporaryDirectory() as directory:
            result, _ = self.run_selection(directory, [229, 229], [None, TimelineAlignment(0, 0, 0, 5, .9, .1)])
            self.assertEqual(result[0].media_url, 'media/1')
            report = json.loads((Path(directory)/'mv-search.json').read_text(encoding='utf-8'))
            self.assertEqual(report['attempts'][-1]['status'], 'selected')

    def test_cancel_does_not_start_next_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(PipelineError, '停止'):
                self.run_selection(directory, [229, 229], [], cancel=True)
            report = json.loads((Path(directory)/'mv-search.json').read_text(encoding='utf-8'))
            self.assertEqual(len(report['attempts']), 1)
            self.assertEqual(report['attempts'][0]['status'], 'cancelled')

    def test_detail_failure_tries_next(self):
        with tempfile.TemporaryDirectory() as directory:
            good = TimelineAlignment(0, 0, 0, 0, .95, .1)
            result, calls = self.run_selection(directory, [229, 229], [good], detail_error=True)
            self.assertEqual(result[0].media_url, 'media/1')

    def test_karaoke_subtitle_candidate_is_never_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            good = TimelineAlignment(0, 0, 0, 0, .95, .1)
            clean = SimpleNamespace(method='rapidocr-no-text-detected', error='', samples=12,
                                    rectangles=(), diagnostics={'dynamic_subtitle_regions': [], 'frames': []})
            karaoke = SimpleNamespace(method='rapidocr-temporal', error='', samples=12,
                                      rectangles=((200, 900, 1500, 1020),),
                                      diagnostics={'dynamic_subtitle_regions': [], 'frames': [
                                          {'status': 'complete', 'shape': [540, 960], 'detections': [
                                              {'text': '一样的歌词', 'confidence': .95, 'rectangle': [200, 500, 900, 539]}]},
                                          {'status': 'complete', 'shape': [540, 960], 'detections': [
                                              {'text': '一样的歌词', 'confidence': .95, 'rectangle': [200, 500, 900, 539]}]},
                                          {'status': 'complete', 'shape': [540, 960], 'detections': [
                                              {'text': '一样的歌词', 'confidence': .95, 'rectangle': [200, 500, 900, 539]}]},
                                      ]})
            result, calls = self.run_selection(directory, [229, 229], [good], visual_checks=[karaoke, clean])
            self.assertEqual(result[0].media_url, 'media/1')
            self.assertEqual(calls, 1)
            report = json.loads((Path(directory)/'mv-search.json').read_text(encoding='utf-8'))
            self.assertIn('卡拉 OK', report['attempts'][0]['message'])

    def test_karaoke_ocr_failure_rejects_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            failure = SimpleNamespace(method='rapidocr-initialization-error', error='model missing',
                                      samples=0, rectangles=(), diagnostics={})
            with self.assertRaisesRegex(PipelineError, '已尝试 1'):
                self.run_selection(directory, [229], [], visual_checks=[failure])
            report = json.loads((Path(directory)/'mv-search.json').read_text(encoding='utf-8'))
            self.assertIn('OCR 检查失败', report['attempts'][0]['message'])

    def test_short_mv_uses_moving_segments_to_fill_missing_tail(self):
        service = SimpleNamespace(ffmpeg='ffmpeg', run=lambda cmd, *a: commands.append(cmd))
        commands = []
        alignment = TimelineAlignment(0, 0, 0, 8, .95, .1)
        with patch('auto_pipeline._detect_content_crop', return_value='scale=1920:1080'):
            _align_video(None, service, Path('in.mp4'), Path('out.mp4'), alignment, 229,
                         Path('.'), None, None, candidate_duration=221)
        graph = commands[0][commands[0].index('-filter_complex')+1]
        self.assertNotIn('tpad=', graph)
        self.assertIn('trim=start=', graph)
        self.assertIn('concat=n=4:v=1:a=0', graph)
        self.assertIn('trim=duration=229.000', graph)

    def test_negative_offset_pads_head_with_moving_scene_segments(self):
        service = SimpleNamespace(ffmpeg='ffmpeg', run=lambda cmd, *a: commands.append(cmd))
        commands = []
        alignment = TimelineAlignment(-.5, 0, 0, 0, .95, .1, pad_head=.5)
        with patch('auto_pipeline._detect_content_crop', return_value='scale=1920:1080'):
            _align_video(None, service, Path('in.mp4'), Path('out.mp4'), alignment, 229,
                         Path('.'), None, None, candidate_duration=229)
        graph = commands[0][commands[0].index('-filter_complex')+1]
        self.assertNotIn('tpad=', graph)
        self.assertIn('concat=n=2:v=1:a=0', graph)


if __name__ == '__main__': unittest.main()
