from contextlib import ExitStack
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import auto_pipeline as pipeline
from kugou_downloader import KugouVideo, download_file, DownloadError
from mv_cache import MVCache, default_cache_dir
from timeline_alignment import TimelineAlignment


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.messages = []
        self.cache = MVCache(self.root/'cache', log=self.messages.append)
        self.resolve = Mock(return_value=KugouVideo('page', 'media', quality='hd'))
        self.download = Mock(side_effect=lambda url, path: path.write_bytes(b'complete-video'))
        self.validate = lambda path: None

    def fetch(self, **kwargs):
        return self.cache.fetch(kwargs.get('identity', {'mvhash':'one'}), self.resolve,
                                self.download, kwargs.get('validate', self.validate))

    def test_reopen_cache_offline_skips_resolve_and_download(self):
        path, video, hit = self.fetch()
        self.assertFalse(hit)
        self.cache = MVCache(self.cache.root)
        self.resolve.side_effect = AssertionError('offline resolver called')
        self.download.side_effect = AssertionError('offline download called')
        reused, saved, hit = self.fetch()
        self.assertTrue(hit)
        self.assertEqual((reused, saved), (path, video))
        self.assertEqual(reused.read_bytes(), b'complete-video')

    def test_same_size_corruption_redownloads(self):
        path, _, _ = self.fetch()
        path.write_bytes(b'x' * path.stat().st_size)
        path, _, hit = self.fetch()
        self.assertFalse(hit)
        self.assertEqual(self.download.call_count, 2)
        self.assertEqual(path.read_bytes(), b'complete-video')

    def test_incomplete_or_invalid_download_never_becomes_cache_hit(self):
        for reason in ('network', 'probe'):
            with self.subTest(reason=reason):
                if reason == 'network':
                    def fail(url, path):
                        path.with_suffix('.part').write_bytes(b'partial')
                        raise DownloadError('network')
                    self.download.side_effect = fail
                    validator = self.validate
                else:
                    self.download.side_effect = lambda url, path: path.write_bytes(b'bad')
                    validator = Mock(side_effect=ValueError('invalid media'))
                with self.assertRaises((DownloadError, ValueError)):
                    self.fetch(identity={'mvhash':reason}, validate=validator)
        self.assertEqual(list(self.cache.root.rglob('original.mp4')), [])
        self.assertEqual(list(self.cache.root.rglob('.download-*')), [])

    def test_version_hashes_do_not_collide(self):
        first = self.fetch()[0]
        second = self.fetch(identity={'mvhash':'other-version'})[0]
        self.assertNotEqual(first, second)
        self.assertEqual(self.download.call_count, 2)

    def test_query_reuses_offline_then_searches_new_versions_after_rejection(self):
        query = dict(title='歌', artist='人', version_title='MTV')
        one = dict(mvhash='one')
        search = Mock(return_value=[one])
        self.assertEqual(next(self.cache.candidates(query, search)), one)
        search.side_effect = AssertionError('should remain offline')
        self.assertEqual(next(self.cache.candidates(query, search)), one)
        search.side_effect = None
        search.return_value = [one, dict(mvhash='two')]
        self.assertEqual(list(self.cache.candidates(query, search)), [one, dict(mvhash='two')])
        changed = dict(query, version_title='Live')
        search.return_value = [dict(mvhash='live')]
        self.assertEqual(next(self.cache.candidates(changed, search)), dict(mvhash='live'))

    def test_parallel_requests_download_once(self):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self.fetch) for _ in range(2)]
            results = [future.result(timeout=10) for future in futures]
        self.assertEqual(self.download.call_count, 1)
        self.assertEqual(sorted(row[2] for row in results), [False, True])

    def test_cancellation_does_not_publish_or_fetch(self):
        stop = threading.Event(); stop.set()
        self.cache.cancel = stop
        with self.assertRaisesRegex(RuntimeError, '停止'):
            self.fetch()
        self.download.assert_not_called()

    def test_frozen_cache_is_next_to_exe_not_extraction_directory(self):
        import mv_cache
        with patch.object(mv_cache.sys, 'frozen', True, create=True), \
             patch.object(mv_cache.sys, 'executable', str(self.root/'app'/'hvideo.exe')):
            self.assertEqual(default_cache_dir(), self.root/'app'/'MV缓存')

    def test_direct_url_uses_same_persistent_cache(self):
        url = 'https://example.invalid/movie.mp4'
        with patch.object(pipeline, 'parse_kugou_page', self.resolve), \
             patch.object(pipeline, 'download_file', side_effect=lambda url, path, **kw: self.download(url, path)):
            for number in range(2):
                path, _ = pipeline._copy_or_download(url, self.root/f'copy-{number}.mp4', None,
                    cache=self.cache, validate=self.validate)
                self.assertEqual(path.read_bytes(), b'complete-video')
        self.assertEqual(self.resolve.call_count, 1)
        self.assertEqual(self.download.call_count, 1)

    def test_truncated_content_length_does_not_publish_download(self):
        from io import BytesIO
        class Response(BytesIO):
            headers = {'Content-Length': '100'}
            status = 200
        target = self.root/'incomplete.mp4'
        with patch('kugou_downloader.urlopen', return_value=Response(b'truncated')):
            with self.assertRaisesRegex(DownloadError, '下载不完整'):
                download_file('https://example.invalid/movie.mp4', target)
        self.assertFalse(target.exists())


class FullPipelineCacheTests(unittest.TestCase):
    def test_real_http_download_survives_asr_failure_and_retries_without_network(self):
        from test_pipeline_outputs import PipelineOutputTests
        real_select = pipeline._download_matching_mv
        fixture = PipelineOutputTests('test_success_retains_only_numbered_mkv_ass_log_with_real_mux')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        cache_root = fixture.root/'MV缓存'
        content = fixture.source.read_bytes()
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.path)
                self.send_response(200)
                self.send_header('Content-Length', str(len(content)))
                self.end_headers(); self.wfile.write(content)
            def log_message(self, *args): pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f'http://127.0.0.1:{server.server_port}/video.mp4'
        row = dict(mvhash='test-real-video', songname='朋友', singername='甲', duration=1)
        with ExitStack() as stack:
            stack.enter_context(patch.object(pipeline, '_download_matching_mv', side_effect=real_select))
            stack.enter_context(patch('mv_cache.default_cache_dir', return_value=cache_root))
            search = stack.enter_context(patch.object(pipeline, 'search_mv_candidates', return_value=[row]))
            resolve = stack.enter_context(patch.object(pipeline, 'resolve_mv_candidate', return_value=KugouVideo('page', url)))
            align = stack.enter_context(patch.object(pipeline, 'estimate_alignment', return_value=TimelineAlignment(0,0,0,0,1,0)))
            fixture.recognize.side_effect = RuntimeError('controlled ASR failure')
            with self.assertRaisesRegex(RuntimeError, 'ASR failure'):
                pipeline.run_pipeline(fixture.app, fixture.options)
            self.assertEqual(len(requests), 1)
            self.assertEqual(len(list(cache_root.rglob('original.mp4'))), 1)
            search.side_effect = AssertionError('search used during cached retry')
            resolve.side_effect = AssertionError('resolve used during cached retry')
            fixture.recognize.side_effect = None
            result = pipeline.run_pipeline(fixture.app, replace(fixture.options, asr_model='firered'))
            self.assertEqual(len(requests), 1)
            self.assertEqual(align.call_count, 2)  # Revalidate against the song library.
            self.assertEqual({p.name for p in fixture.out.iterdir()}, {'60000114.mkv','60000114.ass','60000114.error.log'})
            self.assertIn('命中 MV 缓存', result.log.read_text(encoding='utf-8-sig'))
            self.assertEqual([s['codec_type'] for s in pipeline._probe(fixture.app, fixture.app.find_binary('ffprobe'), result.output)['streams']],
                             ['video','audio','audio','subtitle'])


if __name__ == '__main__': unittest.main()
