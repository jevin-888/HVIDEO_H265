import unittest
import subprocess
import tempfile
import json
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from auto_pipeline import _ass_filter, _mux_ass_tracks, _overlay_frame_intervals, _find_reference_lines, parse_rect, parse_rects, suggest_watermark_rects
from lyrics import verification_summary
from lyrics_reference import filter_sung_lyric_lines
from overlay_detector import _overlay_candidate, _stable_text_boxes, scale_overlay_rectangles
from song_catalog import pinyin_artist_aliases
from kugou_downloader import _candidate_urls, _is_media_url, search_mv


class AutoPipelineInputTests(unittest.TestCase):
    def test_short_text_masks_are_converted_to_bounded_frame_intervals(self):
        self.assertEqual(_overlay_frame_intervals({'intervals_seconds': [[0, 2], [8.2, 10]]}, 25),
                         ((0, 49), (205, 249)))
        self.assertIsNone(_overlay_frame_intervals({'mode': 'temporal-subtitle-band'}, 25))

    def test_soft_ass_mux_keeps_picture_audio_and_player_karaoke(self):
        root = Path(__file__).parent
        ffmpeg, ffprobe = str(root/'tools/ffmpeg.exe'), str(root/'tools/ffprobe.exe')
        with tempfile.TemporaryDirectory(prefix='h265 soft ASS ') as directory:
            work = Path(directory)
            source, ass, output = work/'source.mkv', work/'lyrics.ass', work/'result.mkv'
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'color=size=320x240:duration=1',
                '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1', '-f', 'lavfi', '-i', 'sine=frequency=880:duration=1',
                '-map', '0:v', '-map', '1:a', '-map', '2:a', '-c:v', 'libx264', '-c:a', 'aac', str(source)], check=True, capture_output=True)
            ass.write_text('[Script Info]\nScriptType: v4.00+\nPlayResX: 320\nPlayResY: 240\n'
                '[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n'
                'Style: Default,Arial,40,&H0000FF00,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,5,0,0,0,1\n'
                '[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n'
                'Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,{\\K100}TEST\n', encoding='utf-8')
            service = SimpleNamespace(ffmpeg=ffmpeg, run=lambda command, *args:
                subprocess.run(command, check=True, capture_output=True, timeout=30))
            _mux_ass_tracks(service, source, source, ass, output, [{'index': 1}, {'index': 2}], 'Chinese', work)
            meta = json.loads(subprocess.check_output([ffprobe, '-v', 'error', '-show_streams', '-of', 'json', str(output)]))
            streams = meta['streams']
            self.assertEqual([s['codec_type'] for s in streams], ['video','audio','audio','subtitle'])
            self.assertEqual(streams[-1]['codec_name'], 'ass')
            self.assertEqual(streams[-1]['disposition']['default'], 1)
            def hashes(path):
                return subprocess.check_output([ffmpeg, '-v', 'error', '-i', str(path), '-map', '0:v', '-map', '0:a',
                    '-c', 'copy', '-f', 'streamhash', '-hash', 'sha256', '-'])
            self.assertEqual(hashes(source), hashes(output), 'Soft ASS must not change any video or audio packets')
            exported = subprocess.check_output([ffmpeg, '-v', 'error', '-i', str(output), '-map', '0:s:0', '-f', 'ass', '-'])
            self.assertIn(b'{\\K100}TEST', exported)
            def rendered_hash(position):
                return subprocess.check_output([ffmpeg, '-v', 'error', '-i', str(output), '-vf', _ass_filter(ass),
                    '-ss', str(position), '-frames:v', '1', '-an', '-sn', '-f', 'hash', '-hash', 'sha256', '-'])
            self.assertNotEqual(rendered_hash(.08), rendered_hash(.84), 'The player renderer must change karaoke highlight over time')

    def test_ass_filter_renders_on_windows_drive_with_spaces(self):
        ffmpeg = Path(__file__).parent / 'tools' / 'ffmpeg.exe'
        self.assertTrue(ffmpeg.is_file(), 'The bundled FFmpeg is required for this export regression')
        with tempfile.TemporaryDirectory(prefix='h265 ass regression ') as directory:
            subtitle = Path(directory) / 'lyrics test.ass'
            subtitle.write_bytes(Path(__file__).with_name('lyrics_template.ass').read_bytes())
            result = subprocess.run([str(ffmpeg), '-v', 'error', '-f', 'lavfi',
                '-i', 'color=size=320x240:duration=1', '-vf', _ass_filter(subtitle),
                '-frames:v', '1', '-f', 'null', '-'], capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr.decode('utf-8', errors='replace'))

    def test_synced_reference_does_not_claim_independent_asr_accuracy(self):
        summary = verification_summary({'available': False, 'needs_review': True,
            'recognizer': '同步歌词时间戳', 'independent_asr': False, 'reference_lines': 49})
        self.assertIn('未做独立', summary)
        self.assertNotIn('100%', summary)

    def test_parse_rect(self):
        self.assertEqual(parse_rect("1,2,100,200"), (1, 2, 100, 200))

    def test_parse_rect_rejects_invalid_geometry(self):
        for value in ("1,2,3", "a,2,3,4", "10,2,1,4", "1,20,30,10"):
            with self.assertRaises(ValueError):
                parse_rect(value)

    def test_parse_rects_accepts_multiple_regions(self):
        self.assertEqual(parse_rects("0,0,100,80; 1500,0,1920,140"), ((0, 0, 100, 80), (1500, 0, 1920, 140)))

    def test_standard_kugou_regions_scale_to_hd(self):
        self.assertEqual(suggest_watermark_rects(1920, 1080), ((1540, 10, 1920, 145), (0, 920, 760, 1010)))

    def test_overlay_detection_keeps_recurring_text_boxes_and_drops_scene_noise(self):
        boxes = [(820, 20, 930, 55), (818, 21, 932, 56), (821, 20, 931, 55),
                 (70, 460, 180, 490), (72, 461, 182, 491), (71, 459, 181, 489),
                 (420, 250, 600, 280)]
        self.assertEqual(_stable_text_boxes(boxes, 20), ((818, 20, 932, 56), (70, 459, 182, 491)))

    def test_overlay_rectangles_scale_from_actual_4_3_sample_geometry(self):
        self.assertEqual(
            scale_overlay_rectangles(((100, 600, 300, 700),), 960, 720, 1440, 1080),
            ((150, 900, 450, 1050),),
        )

    def test_overlay_rectangles_are_clamped_to_output_bounds(self):
        self.assertEqual(
            scale_overlay_rectangles(((-10, -5, 110, 105),), 100, 100, 200, 200),
            ((0, 0, 200, 200),),
        )

    def test_overlay_candidate_rejects_large_or_interior_scene_text(self):
        self.assertTrue(_overlay_candidate((820, 20, 935, 58), 960, 540))
        self.assertTrue(_overlay_candidate((120, 480, 430, 525), 960, 540))
        self.assertFalse(_overlay_candidate((160, 110, 740, 150), 960, 540))
        self.assertFalse(_overlay_candidate((120, 150, 450, 330), 960, 540))

    def test_corner_color_boxes_detect_red_left_and_blue_right_logos(self):
        import numpy as np
        from overlay_detector import _corner_color_boxes
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        image[20:60, 180:280] = (220, 20, 20)
        image[20:60, 780:900] = (20, 120, 230)
        boxes = _corner_color_boxes([image] * 4)
        self.assertTrue(any(rect[0] < 300 for rect in boxes))
        self.assertTrue(any(rect[0] > 700 for rect in boxes))

    def test_reference_lyrics_are_cleaned_and_selected(self):
        rows = [{"provider": "test", "duration": 245, "plainLyrics": "[00:01.00]第一行\n[00:03.00]第二行"}]
        with patch("auto_pipeline.search_lyrics", return_value=rows):
            lines, provider, error = _find_reference_lines("歌", "歌手", 245, cancel_event=None, progress_callback=None)
        self.assertEqual(lines, ["第一行", "第二行"])
        self.assertEqual(provider, "test")
        self.assertEqual(error, "")

    def test_reference_lyrics_drop_trailing_credits(self):
        lines = filter_sung_lyric_lines(["第一行", "第二行", "改编曲 : 林俊杰", "OP : EXAMPLE", "键盘 : 某某"])
        self.assertEqual(lines, ["第一行", "第二行"])

    def test_raw_timed_candidate_drops_alias_header_before_alignment(self):
        row = dict(provider='QQ音乐', duration=172,
                   syncedLyrics='[00:00.00]恋爱ing - 五月天 (Mayday)\n'
                                '[00:07.06]陪你熬夜 聊天到爆肝也没关系\n'
                                '[00:11.81]陪你逛街 逛成扁平足也没关系')
        with patch('auto_pipeline.search_lyrics', return_value=[row]):
            lines, provider, error, timed = _find_reference_lines('恋爱Ing', '五月天', 171.89,
                cancel_event=None, progress_callback=None, return_timed=True)
        self.assertEqual(lines, ['陪你熬夜 聊天到爆肝也没关系', '陪你逛街 逛成扁平足也没关系'])
        self.assertEqual(timed, [dict(text=lines[0], start=7.06), dict(text=lines[1], start=11.81)])
        self.assertEqual(error, '')
        self.assertEqual(provider, 'QQ音乐')

    def test_reference_lyrics_drop_leading_credits_but_keep_timed_sung_lines(self):
        lines = filter_sung_lyric_lines(["作词 : 作者", "作曲 : 作曲者", "第一句", "第二句", "制作人 : 制作者"])
        self.assertEqual(lines, ["第一句", "第二句"])

    def test_pinyin_artist_alias_resolves_to_catalog_chinese_name(self):
        self.assertEqual(pinyin_artist_aliases("Lin Jun Jie", [{"singer_name": "林俊杰"}]), ["林俊杰"])

    def test_candidate_media_url_is_extracted_from_escaped_page(self):
        page = r'''{"playurl":"https:\\/\\/cdn.example.test\\/mv\\/fhd.mp4?x=1"}'''
        self.assertEqual(_candidate_urls(page), ["https://cdn.example.test/mv/fhd.mp4?x=1"])
        self.assertTrue(_is_media_url(_candidate_urls(page)[0]))

    def test_kugou_mv_html_page_is_not_treated_as_media_file(self):
        self.assertFalse(_is_media_url("https://www.kugou.com/mvweb/html/mv_758138.html"))

    def test_kugou_song_row_can_resolve_an_mv_without_manual_url(self):
        payload = {
            "data": {"info": [{"mvhash": "abc", "songname_original": "歌", "singername": "歌手", "duration": 200}]}}
        detail = {"data": {"info": {"mvdata": {"hd": {"downurl": "http://cdn.test/mv/hd.mkv"}}}}}
        class Response:
            headers = type("Headers", (), {"get_content_charset": lambda self: "utf-8"})()
            def __init__(self, value): self.value = value
            def read(self):
                import json
                return json.dumps(self.value).encode()
            def __enter__(self): return self
            def __exit__(self, *args): pass
        with patch("kugou_downloader.urlopen", side_effect=[Response(payload), Response(detail)]):
            result = search_mv("歌", "歌手")
        self.assertEqual(result.media_url, "http://cdn.test/mv/hd.mkv")
        self.assertEqual(result.quality, "hd")


if __name__ == "__main__":
    unittest.main()

