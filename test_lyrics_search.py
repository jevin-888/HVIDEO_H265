"""Provider fallback, safe matching and asynchronous panel regression checks."""
import threading
import base64
import gc
import io
import tempfile
import time
import tkinter as tk
from tkinter import ttk
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import lyrics_panel
from lyrics_reference import clean_reference_lines
import rk3566_h265_transcoder as app
from lyrics_reference import (LyricsSearchError, candidate_rank, candidate_text, parse_lyric_lines,
                              search_lyrics, timed_lyric_lines)


def song(artist='Noah', title='Separuh Aku', **extra):
    return dict(id=7, trackName=title, artistName=artist,
                plainLyrics='satu dua\ntiga empat', duration=266, **extra)


class LyricsSearchTests(unittest.TestCase):
    def test_manual_reference_filters_credits_but_preserves_sentence_order_and_chorus(self):
        lines = ['恋爱Ing - 五月天（Mayday）', '歌名：恋爱Ing', '演唱：五月天',
                 '作词：阿信', '作曲：阿信', '编曲：五月天', '制作：某某', '词曲：阿信',
                 '陪你熬夜 聊天到爆肝也没关系', '恋爱Ing', '恋爱Ing']
        self.assertEqual(clean_reference_lines(lines, '恋爱Ing', ['五月天']), lines[-3:])

    def test_database_artist_alias_matches_provider_without_accepting_cover(self):
        def response(url, deadline):
            return [song(artist='RAN', title='Dekat di Hati'),
                    song(artist='Cover Singer', title='Dekat di Hati')]
        with patch('lyrics_reference._request_json', side_effect=response):
            rows = search_lyrics('Dekat di Hati', 'Ran For Your Life',
                                 artist_aliases=['RAN'], providers=('LRCLIB',))
        self.assertEqual([(row['artistName'], row['trackName']) for row in rows],
                         [('RAN', 'Dekat di Hati')])

    def test_catalog_band_suffix_and_cover_safety(self):
        def response(url, deadline):
            if 'artist_name=Noah+Band' in url:
                return []
            return [song(), song(artist='Cover Singer'), song(title='Separuh Sayapku')]
        with patch('lyrics_reference._request_json', side_effect=response):
            rows = search_lyrics('Separuh Aku', 'Noah Band')
        self.assertEqual([(r['trackName'], r['artistName'], r['provider']) for r in rows],
                         [('Separuh Aku', 'Noah', 'LRCLIB')])

    def test_title_only_fallback_still_filters_artist(self):
        def response(url, deadline):
            return [song(artist='Cover Singer'), song()] if '?q=' in url else []
        with patch('lyrics_reference._request_json', side_effect=response):
            self.assertEqual(len(search_lyrics('Separuh Aku', 'Noah')), 1)

    def test_network_failure_uses_netease_and_drops_credits(self):
        def response(url, deadline):
            if 'lrclib.net' in url:
                raise URLError('offline')
            if '/search/get?' in url:
                return dict(code=200, result=dict(songs=[dict(id=3, name='Separuh Aku',
                    artists=[dict(name='Noah')], duration=266000),
                    dict(id=4, name='Separuh Aku', artists=[dict(name='Someone Else')])]))
            return dict(code=200, lrc=dict(lyric='[00:00.00]作词 : Name\n[00:01.00]satu dua\n[00:02.00]tiga empat'))
        with patch('lyrics_reference._request_json', side_effect=response):
            rows = search_lyrics('Separuh Aku', 'Noah Band')
        self.assertEqual(rows[0]['provider'], '网易云')
        self.assertEqual(parse_lyric_lines(rows[0]['plainLyrics']), ['satu dua', 'tiga empat'])
        self.assertEqual(rows[0]['duration'], 266)

    def test_netease_range_timestamp_credits_are_removed(self):
        text = '[00:00.00-1]作词 : Tulus Rusydi\n[00:00.00-1]作曲 : Tulus Rusydi\n[00:01.00-1]Perjalanan membawamu'
        with patch('lyrics_reference._request_json', side_effect=[
                dict(code=200, result=dict(songs=[dict(id=3, name='Hati-Hati di Jalan',
                    artists=[dict(name='Tulus')], duration=242000)])),
                dict(code=200, lrc=dict(lyric=text))]):
            rows = search_lyrics('Hati-Hati di Jalan', 'Tulus', providers=('网易云',))
        self.assertEqual(rows[0]['plainLyrics'], 'Perjalanan membawamu')

    def test_ovh_is_third_independent_provider(self):
        def response(url, deadline):
            if 'lrclib.net' in url: return []
            if 'music.163.com' in url: return dict(code=200, result={})
            return dict(lyrics='satu dua\ntiga empat')
        with patch('lyrics_reference._request_json', side_effect=response):
            self.assertEqual(search_lyrics('Separuh Aku', 'Noah Band',
                providers=('LRCLIB', '网易云', 'Lyrics.ovh'))[0]['provider'], 'Lyrics.ovh')

    def test_failure_reports_not_found_separately_from_network_errors(self):
        def response(url, deadline):
            if 'lrclib.net' in url: return []
            if 'music.163.com' in url: raise TimeoutError()
            raise HTTPError(url, 404, 'Not Found', {}, io.BytesIO())
        with patch('lyrics_reference._request_json', side_effect=response):
            with self.assertRaises(LyricsSearchError) as error:
                search_lyrics('Separuh Aku', 'Noah', providers=('LRCLIB', '网易云', 'Lyrics.ovh'))
        self.assertIn('LRCLIB：未找到', str(error.exception))
        self.assertIn('网易云：连接超时', str(error.exception))
        self.assertIn('Lyrics.ovh：未找到', str(error.exception))

    def test_empty_and_nontext_lyrics_do_not_hide_valid_plain_text(self):
        rows = [song(syncedLyrics=' '), song(syncedLyrics=12),
                dict(song(), plainLyrics='', syncedLyrics='[ar:Noah]')]
        with patch('lyrics_reference._request_json', return_value=rows):
            self.assertEqual(len(search_lyrics('Separuh Aku', 'Noah', providers=('LRCLIB',))), 2)

    def test_version_duration_beats_presence_of_unused_platform_timestamps(self):
        close = song()
        wrong = dict(song(syncedLyrics='[00:01]test'), duration=180)
        self.assertLess(candidate_rank(close, 266), candidate_rank(wrong, 266))

    def test_manual_provider_selection_does_not_query_other_sources(self):
        with patch('lyrics_reference._request_json', return_value=dict(lyrics='satu\ndua')) as request:
            search_lyrics('Separuh Aku', 'Noah', providers=('Lyrics.ovh',))
        self.assertEqual(request.call_count, 1)
        self.assertIn('api.lyrics.ovh', request.call_args.args[0])

    def test_qq_uses_songmid_and_drops_song_header_and_written_by(self):
        def response(url, deadline):
            if '/soso/' in url:
                return dict(code=0, data=dict(song=dict(list=[dict(songmid='ABC', songname='Separuh Aku',
                    singer=[dict(name='NOAH')], interval=266)])))
            self.assertIn('songmid=ABC', url)
            return dict(retcode=0, lyric='[ti:Separuh Aku]\n[00:00]Separuh Aku - NOAH\n'
                '[00:00]Separuh Aku - NOAH (Noah Band)\n'
                '[00:01]Written by：Name\n[00:03]satu dua\n[00:04]tiga empat')
        with patch('lyrics_reference._request_json', side_effect=response):
            row = search_lyrics('Separuh Aku', 'Noah Band', providers=('QQ音乐',))[0]
        self.assertEqual(row['plainLyrics'], 'satu dua\ntiga empat')
        self.assertEqual(parse_lyric_lines(candidate_text(row)), ['satu dua', 'tiga empat'])
        self.assertEqual(timed_lyric_lines(row), [dict(text='satu dua', start=3), dict(text='tiga empat', start=4)])
        self.assertEqual(row['provider'], 'QQ音乐')

    def test_chinese_alias_header_is_removed_from_synced_and_plain_paths(self):
        text = ('[00:00.00]恋爱ing - 五月天 (Mayday)\n[00:00.10]演唱：五月天\n'
                '[00:01.00]词：阿信\n[00:07.06]陪你熬夜 聊天到爆肝也没关系\n'
                '[00:28.73]恋爱 i n g happy i n g\n[00:40.00]恋爱ing')
        def response(url, deadline):
            if '/soso/' in url:
                return dict(code=0, data=dict(song=dict(list=[dict(songmid='MAYDAY', songname='恋爱ing',
                    singer=[dict(name='五月天')], interval=172)])))
            return dict(retcode=0, lyric=text)
        with patch('lyrics_reference._request_json', side_effect=response):
            row = search_lyrics('恋爱Ing', '五月天', providers=('QQ音乐',))[0]
        expected = ['陪你熬夜 聊天到爆肝也没关系', '恋爱 i n g happy i n g', '恋爱ing']
        self.assertEqual(parse_lyric_lines(candidate_text(row)), expected)
        self.assertEqual(parse_lyric_lines(row['plainLyrics']), expected)
        self.assertEqual([item['start'] for item in timed_lyric_lines(row)], [7.06, 28.73, 40])

    def test_lrclib_also_filters_headers_without_deleting_sung_title(self):
        row = song(artist='五月天', title='恋爱Ing',
                   syncedLyrics='[00:00]恋爱Ing - 五月天（Mayday）\n[00:07.06]陪你熬夜\n[00:28.73]恋爱Ing')
        with patch('lyrics_reference._request_json', return_value=[row]):
            result = search_lyrics('恋爱Ing', '五月天', providers=('LRCLIB',))[0]
        self.assertEqual(parse_lyric_lines(candidate_text(result)), ['陪你熬夜', '恋爱Ing'])

    def test_kugou_lyric_search_and_base64_download(self):
        def response(url, deadline):
            if '/search?' in url:
                return dict(status=200, candidates=[dict(id=7, accesskey='public-key',
                    song='Separuh Aku', singer='Noah', duration=266000)])
            self.assertIn('fmt=lrc', url)
            return dict(status=200, content=base64.b64encode(
                '[ar:Noah]\n[00:01]satu dua\n[00:03]tiga empat'.encode()).decode())
        with patch('lyrics_reference._request_json', side_effect=response):
            row = search_lyrics('Separuh Aku', 'Noah Band', providers=('酷狗',))[0]
        self.assertEqual(row['provider'], '酷狗')
        self.assertEqual(row['plainLyrics'], 'satu dua\ntiga empat')

    def test_malformed_provider_response_still_falls_back(self):
        with patch('lyrics_reference._qq', side_effect=TypeError('bad response')), \
             patch('lyrics_reference._ovh', return_value=[dict(song(), provider='Lyrics.ovh')]):
            self.assertEqual(search_lyrics('Separuh Aku', 'Noah',
                providers=('QQ音乐', 'Lyrics.ovh'))[0]['provider'], 'Lyrics.ovh')


class LyricsSearchPanelTests(unittest.TestCase):
    def test_batch_tracks_completed_failed_skipped_and_live_model_stage(self):
        root = tk.Tk()
        root.withdraw()
        handle = None
        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)
        class Service:
            def __init__(self, app, task_log): self.task_log = task_log
            def probe(self, source): return {'format': {'duration': 200}}
            def recognize(self, source, opts, **kwargs):
                self.task_log.write('模型 / 子进程实时输出', 'Qwen 识别片段 1/2')
                kwargs['progress_callback'](.7, '逐字对齐')
                if source.stem == 'YN10002': raise ValueError('alignment failed')
                return type('Project', (), {'lyric_verification': {}})()
            def export(self, *args, **kwargs): kwargs['progress_callback'](1, '封装完成')
        try:
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder)
                for name in ('YN10001.mp4', 'YN10002.mp4', 'unmatched.mp4'):
                    (directory / name).write_bytes(b'video')
                catalog = [dict(song_no='YN10001', song_name='Song One', singer_name='Singer'),
                           dict(song_no='YN10002', song_name='Song Two', singer_name='Singer')]
                with patch('lyrics_panel.lyrics_runtime_status', return_value=(True, 'ready')), \
                     patch('lyrics_panel.read_catalog', return_value=catalog), \
                     patch('lyrics_panel.filedialog.askdirectory', return_value=folder), \
                     patch('lyrics_panel.search_lyrics', return_value=[dict(song(), provider='LRCLIB')]), \
                     patch('lyrics_panel.LyricsService', Service), \
                     patch.object(app, 'require_registration'):
                    handle = lyrics_panel.build_lyrics_panel(root, app)
                    widgets = list(descendants(handle.widget))
                    button = lambda text: next(w for w in widgets if isinstance(w, ttk.Button) and w.cget('text') == text)
                    button('选择视频文件夹').invoke()
                    button('批量生成歌词 MKV').invoke()
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        root.update()
                        if not handle.is_busy(): break
                        time.sleep(.02)
                    self.assertFalse(handle.is_busy())
                    tree = next(w for w in widgets if isinstance(w, ttk.Treeview))
                    rows = {tree.item(key, 'values')[0]: tree.item(key, 'values') for key in tree.get_children()}
                    self.assertEqual(rows['YN10001.mp4'][2], '完成')
                    self.assertEqual(rows['YN10002.mp4'][2], '失败')
                    self.assertEqual(rows['unmatched.mp4'][2:4], ('跳过', '0%'))
                    labels = [w.cget('text') for w in widgets if isinstance(w, ttk.Label)]
                    self.assertIn('完成 1 · 失败 1 · 跳过 1', labels)
                    self.assertTrue(any('成功 1 / 失败 1 / 跳过 1' in text for text in labels))
                    detail = next(w for w in widgets if isinstance(w, tk.Text))
                    self.assertIn('Qwen 识别片段 1/2', detail.get('1.0', 'end'))
        finally:
            if handle: handle.shutdown()
            root.destroy()
            gc.collect()

    def test_collect_video_files_recurses_and_filters_extensions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'nested').mkdir()
            (root / 'a.MP4').write_bytes(b'')
            (root / 'nested' / 'b.mkv').write_bytes(b'')
            (root / 'ignore.txt').write_text('x', encoding='utf-8')
            self.assertEqual([path.name for path in lyrics_panel.collect_video_files(root)], ['a.MP4', 'b.mkv'])

    def test_selected_catalog_rematches_current_yn_video_and_autosearches(self):
        self.addCleanup(gc.collect)
        root = tk.Tk()
        root.withdraw()
        handle = None
        try:
            with tempfile.TemporaryDirectory() as folder:
                sheet = Path(folder) / 'songs.csv'
                sheet.write_text('song_no,song_name,singer_name\nYN10063,Separuh Aku (Official MV),Noah\n', encoding='utf-8')
                with patch('lyrics_panel.lyrics_runtime_status', return_value=(True, 'test ready')), \
                     patch('lyrics_panel.search_lyrics', return_value=[dict(song(provider='LRCLIB'))]):
                    handle = lyrics_panel.build_lyrics_panel(root, app)
                    widgets = []
                    def descendants(widget):
                        for child in widget.winfo_children():
                            yield child
                            yield from descendants(child)
                    widgets = list(descendants(handle.widget))
                    entries = [w for w in widgets if type(w) is ttk.Entry]
                    by_name = {w.winfo_name(): w for w in entries}
                    source, sheet_entry, reference = [by_name[key] for key in ('source', 'sheet', 'reference')]
                    source.insert(0, 'D:/MV/YN10063.mp4')
                    sheet_entry.insert(0, str(sheet))
                    deadline = time.monotonic() + 5
                    while 'Separuh Aku / Noah' not in reference.get() and time.monotonic() < deadline:
                        root.update(); time.sleep(.02)
                    self.assertIn('Separuh Aku / Noah', reference.get())
        finally:
            if handle: handle.shutdown()
            root.destroy()
            gc.collect()

    def test_changing_song_drops_old_result_and_ignores_inflight_reply(self):
        self.addCleanup(gc.collect)
        root = tk.Tk()
        root.withdraw()
        finished = threading.Event()
        started = threading.Event()
        gate = threading.Event()
        calls = 0
        def delayed(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return [dict(song(), provider='LRCLIB')]
            started.set()
            gate.wait(5)
            finished.set()
            return [dict(song(), provider='LRCLIB')]
        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)
        def pump(seconds):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                root.update()
                time.sleep(.01)
        handle = None
        try:
            with patch('lyrics_panel.lyrics_runtime_status', return_value=(True, 'test ready')), \
                 patch('lyrics_panel.search_lyrics', side_effect=delayed):
                handle = lyrics_panel.build_lyrics_panel(root, app)
                widgets = list(descendants(handle.widget))
                entries = [w for w in widgets if type(w) is ttk.Entry]
                # Top-level entries are source, sheet, reference, output directory, filename.
                by_name = {w.winfo_name(): w for w in entries}
                source, reference, title, artist = [by_name[key] for key in ('source', 'reference', 'title', 'artist')]
                source.insert(0, 'D:/MV/YN10056.mp4')
                title.insert(0, 'Separuh Aku'); artist.insert(0, 'Noah Band')
                search = next(w for w in widgets if isinstance(w, ttk.Button) and w.cget('text') == '搜索公共歌词')
                search.invoke()
                deadline = time.monotonic() + 5
                while not reference.get() and time.monotonic() < deadline:
                    pump(.05)
                self.assertIn('Separuh Aku / Noah', reference.get())
                search.invoke()
                self.assertEqual(reference.get(), '')
                self.assertTrue(started.wait(2))
                title.delete(0, 'end'); title.insert(0, 'New Song')
                gate.set(); self.assertTrue(finished.wait(2)); pump(.3)
                self.assertEqual(reference.get(), '')
                self.assertEqual(str(search.cget('state')), 'normal')
        finally:
            gate.set()
            if handle: handle.shutdown()
            root.destroy()
            handle = None
            gc.collect()


if __name__ == '__main__':
    unittest.main()
