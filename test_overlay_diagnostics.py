import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from overlay_detector import (detect_overlay_regions, _stable_text_boxes, _overlay_candidate,
                              _build_overlay_masks, _dynamic_subtitle_regions, _stable_color_regions,
                              _timed_text_masks)


def output(rects=(), scores=None):
    return SimpleNamespace(
        boxes=np.array([[[l, t], [r, t], [r, b], [l, b]] for l, t, r, b in rects]),
        scores=np.array(scores if scores is not None else [0.95] * len(rects)),
        txts=tuple("文字" for _ in rects))


class OverlayDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.frames = []
        for i in range(3):
            frame = self.root / f"frame-{i}.png"
            Image.new("RGB", (960, 540)).save(frame)
            self.frames.append(frame)
        self.report = self.root / "result.ocr.json"

    def detect(self, engine=lambda rgb: output(), factory=None, frames=None):
        module = ModuleType("rapidocr")
        module.__file__ = str(self.root / "rapidocr/__init__.py")
        module.RapidOCR = factory or (lambda **kw: engine)
        with patch.dict(sys.modules, rapidocr=module), \
             patch("overlay_detector._sample_paths", return_value=self.frames if frames is None else frames), \
             patch("overlay_detector._rapidocr_model_root", return_value=self.root):
            result = detect_overlay_regions("ffmpeg", Path("input.mp4"), self.root,
                                            diagnostics_path=self.report)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], result.method)
        self.assertFalse(self.report.with_name(self.report.name + ".partial").exists())
        return result, report

    def test_import_failure_keeps_full_exception_and_frozen_runtime_does_not_use_dev_path(self):
        before = list(sys.path)
        with patch.dict(sys.modules, rapidocr=None), patch.object(sys, "frozen", True, create=True), \
             patch("overlay_detector._sample_paths", return_value=self.frames):
            result = detect_overlay_regions("ffmpeg", Path("input.mp4"), self.root, diagnostics_path=self.report)
        self.assertEqual(result.method, "rapidocr-import-error")
        self.assertIn("ModuleNotFoundError", result.error)
        self.assertIn("Traceback", result.error)
        self.assertEqual(before, sys.path)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertFalse(report["import_attempts"][0]["success"])

    def test_initialization_failure_is_distinct_and_not_truncated(self):
        def fail(**kw):
            raise RuntimeError("x" * 500 + "MISSING_MODEL_DETAIL")
        result, report = self.detect(factory=fail)
        self.assertEqual(result.method, "rapidocr-initialization-error")
        self.assertIn("MISSING_MODEL_DETAIL", result.error)
        self.assertGreater(len(result.error), 500)
        self.assertEqual(report["engine"]["model_root"], str(self.root))

    def test_valid_empty_ocr_is_not_missing_engine(self):
        result, report = self.detect()
        self.assertEqual(result.method, "rapidocr-no-text-detected")
        self.assertEqual(result.error, "")
        self.assertTrue(report["engine"]["initialized"])
        self.assertEqual(len(report["frames"]), 3)

    def test_filter_reasons_and_numpy_scores_are_recorded(self):
        result, report = self.detect(lambda rgb: output(
            [(820, 20, 930, 50), (100, 200, 250, 240), (100, 20, 700, 50), (10, 10, 100, 200)],
            [0.2, 0.9, 0.9, 0.9]))
        self.assertEqual(result.method, "rapidocr-temporal")
        self.assertEqual(len(result.rectangles), 2)
        self.assertTrue(all(m['mode'] == 'timed-text' for m in report['masks']))
        self.assertEqual(report["aggregate"]["decisions"],
                         {"low-confidence": 3, "interior-position": 3, "too-wide": 3, "too-tall": 3})
        self.assertEqual(report["frames"][0]["detections"][0]["text"], "文字")

    def test_single_frame_text_preserves_hit_counts_and_gets_limited_interval(self):
        result, report = self.detect(lambda rgb: output([(820, 20, 930, 50)]), frames=self.frames[:1])
        self.assertEqual(result.method, "rapidocr-temporal")
        self.assertEqual(report['masks'][0]['intervals_seconds'], [[0,3]])
        self.assertEqual(report["temporal_decisions"][0]["overlap_hits"], 1)
        self.assertEqual(report["temporal_decisions"][0]["minimum_hits"], 3)

    def test_success_survives_temporary_frame_cleanup(self):
        result, report = self.detect(lambda rgb: output([(820, 20, 930, 50)]))
        self.assertEqual(result.method, "rapidocr-temporal")
        self.assertEqual(result.rectangles, ((1595, 0, 1905, 106),))
        for frame in self.frames:
            frame.unlink()
        self.assertEqual(json.loads(self.report.read_text(encoding="utf-8")), report)
        self.assertEqual(report["aggregate"]["final_region_count"], 1)

    def test_inference_failure_keeps_finished_frames_and_failed_frame(self):
        calls = []
        def engine(rgb):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("failed on second frame")
            return output([(820, 20, 930, 50)])
        result, report = self.detect(engine)
        self.assertEqual(result.method, "rapidocr-inference-error")
        self.assertEqual([f["status"] for f in report["frames"]], ["complete", "failed"])
        self.assertIn("failed on second frame", report["failure"]["traceback"])

    def test_frame_extraction_error_is_persisted(self):
        with patch("overlay_detector._sample_paths", side_effect=RuntimeError("ffmpeg failed")):
            result = detect_overlay_regions("ffmpeg", Path("input.mp4"), self.root, diagnostics_path=self.report)
        self.assertEqual(result.method, "frame-extraction-error")
        self.assertIn("ffmpeg failed", json.loads(self.report.read_text(encoding="utf-8"))["error"])

    def test_no_frames_is_distinct_from_no_text(self):
        result, _ = self.detect(frames=[])
        self.assertEqual(result.method, "no-sample-frames")

    def test_wide_text_rejection_is_preserved_but_overlapping_rows_get_timed_mask(self):
        result, report = self.detect(lambda rgb: output([(100, 20, 400, 50), (350, 20, 650, 50)]))
        self.assertEqual(result.method, "rapidocr-temporal")
        self.assertEqual(len(result.rectangles), 1)
        self.assertEqual(report['masks'][0]['mode'], 'timed-text')
        self.assertEqual(report["final_filter"][0]["decision"], "too-wide")

    def test_real_copy_and_eeg_edge_geometry_survives_scaling(self):
        result, report = self.detect(lambda rgb: output([(156, 3, 289, 90), (668, 0, 881, 83)]))
        self.assertEqual(result.method, "rapidocr-temporal")
        self.assertEqual(len(result.rectangles), 2)
        left_region = min(result.rectangles, key=lambda rect: rect[0])
        self.assertLessEqual(left_region[0], 200)
        self.assertGreaterEqual(left_region[2], 700)
        self.assertEqual(left_region[1], 0)
        self.assertTrue(_overlay_candidate((312, 6, 578, 180), 1920, 1080))

    def test_duplicate_boxes_in_one_frame_do_not_make_a_stable_logo(self):
        self.assertEqual(_stable_text_boxes([(10, 0, 100, 40)] * 3, 3,
                         frame_ids=[0, 0, 0], texts=["Logo"] * 3), ())

    def test_different_scene_text_at_same_position_is_not_repeated_logo(self):
        self.assertEqual(_stable_text_boxes([(10, 0, 100, 40)] * 3, 3,
                         frame_ids=[0, 1, 2], texts=["ABC", "DEF", "GHI"]), ())

    def test_clipped_large_text_with_two_frames_is_limited_to_appearance_window(self):
        result, report = self.detect(lambda rgb: output([(156, 3, 289, 90)]), frames=self.frames[:2])
        self.assertEqual(result.method, "rapidocr-temporal")
        self.assertEqual(report['masks'][0]['intervals_seconds'], [[0,5]])

    def test_glyph_mask_keeps_repeated_strokes_and_preserves_background(self):
        images, frames = [], []
        for index in range(3):
            image = Image.new("RGB", (240, 160), (20 + index * 20,) * 3)
            draw = ImageDraw.Draw(image)
            for x in (30, 50, 70):
                draw.rectangle((x, 10, x + 3, 35), fill="white")
            images.append(np.array(image))
            frames.append({"detections": [{"rectangle": [30, 10, 74, 36], "decision": "accepted"}]})
        masks = _build_overlay_masks(images, frames, ((10, 0, 100, 60),), (240, 160), self.root)
        self.assertEqual(masks[0]["mode"], "temporal-glyphs")
        mask = np.array(Image.open(masks[0]["path"]))
        self.assertEqual(mask[20, 31], 255)
        self.assertEqual(mask[50, 90], 0)
        self.assertEqual(mask[120, 120], 0)

    def test_changing_bottom_lyrics_use_full_subtitle_band(self):
        images, frames = [], []
        texts = ["坐上一台噴射機", "戀愛ing", "改變了黃昏黎明"]
        for index, text in enumerate(texts):
            image = Image.new("RGB", (240, 160), (20 + index * 20,) * 3)
            images.append(np.array(image))
            frames.append({"detections": [{"text": text, "rectangle": [70, 130, 170, 159],
                                            "decision": "accepted"}]})
        masks = _build_overlay_masks(images, frames, ((60, 125, 180, 160),), (240, 160), self.root)
        self.assertEqual(masks[0]["mode"], "temporal-subtitle-band")
        mask = np.array(Image.open(masks[0]["path"]))
        self.assertEqual(mask[140, 100], 255)
        self.assertEqual(mask[90, 100], 0)

    def test_dynamic_subtitle_region_ignores_text_changes(self):
        rects = [(80, 500, 240, 539), (220, 498, 520, 539), (220, 501, 480, 539)]
        region = _dynamic_subtitle_regions(rects, [0, 1, 2],
                                           ["第一句", "第二句", "第三句"], 960, 540)
        self.assertEqual(region, ((80, 498, 520, 539),))

    def test_real_changing_lyric_width_survives_complete_detector(self):
        rows = iter([((489, 500, 840, 539), '未来某年某月某日'),
                     ((581, 498, 842, 539), '坐上一台喷射机'),
                     ((530, 501, 849, 539), '有你都心跳到不行')])
        def engine(rgb):
            rect, text = next(rows)
            value = output([rect])
            value.txts = (text,)
            return value
        result, report = self.detect(engine)
        self.assertEqual(result.method, 'rapidocr-temporal')
        self.assertEqual(len(result.rectangles), 1)
        self.assertLessEqual(result.rectangles[0][0], 978)
        self.assertGreaterEqual(result.rectangles[0][2], 1698)
        self.assertEqual(report['masks'][0]['mode'], 'temporal-subtitle-band')

    def test_long_subtitle_is_not_filtered_like_a_logo(self):
        self.assertTrue(_overlay_candidate((90, 498, 849, 539), 960, 540))
        self.assertFalse(_overlay_candidate((90, 10, 849, 51), 960, 540))

    def test_separate_left_and_right_bands_preserve_unrelated_middle(self):
        boxes = [(89, 495, 265, 539), (489, 495, 849, 539)] * 3
        regions = _dynamic_subtitle_regions(boxes, [0, 0, 1, 1, 2, 2], ['text'] * 6, 960, 540)
        self.assertEqual(len(regions), 2)

    def test_same_colored_scenery_bounds_are_not_a_fixed_logo(self):
        images = []
        for x in (10, 35, 60):
            rgb = np.zeros((100, 100, 3), dtype=np.uint8)
            rgb[5:20, x:x + 10] = (220, 0, 0)
            images.append(rgb)
        self.assertEqual(_stable_color_regions(images, [(0, 0, 80, 30)] * 3, [0, 1, 2]), ())
        self.assertEqual(len(_stable_color_regions([images[0]] * 3,
                         [(0, 0, 80, 30)] * 3, [0, 1, 2])), 1)

    def test_short_interior_title_gets_appearance_intervals(self):
        frames = [{'detections': [{'text': '五月天', 'confidence': .96,
                                   'rectangle': [300, 180, 520, 270], 'decision': 'interior-position'}]},
                  {'detections': [{'text': '五月天', 'confidence': .94,
                                   'rectangle': [303, 182, 523, 272], 'decision': 'interior-position'}]},
                  {'detections': []}]
        masks = _timed_text_masks(frames, (), (960,540), (1920,1080), .5, self.root)
        self.assertEqual(len(masks), 1)
        self.assertEqual(masks[0]['mode'], 'timed-text')
        self.assertEqual(masks[0]['intervals_seconds'], [[0, 5]])
        self.assertTrue(masks[0]['requires_review'])

    def test_timed_text_skips_existing_mask_and_low_confidence_text(self):
        frames = [{'detections': [{'text':'五月天','confidence':.96,'rectangle':[300,180,520,270],
                                   'decision':'interior-position'},
                                  {'text':'误判','confidence':.4,'rectangle':[100,180,200,270]}]}]
        self.assertEqual(_timed_text_masks(frames, ((500,300,1100,600),),
            (960,540), (1920,1080), .5, self.root), [])

    def test_overlapping_title_rows_in_same_frames_share_one_mask(self):
        frames = [{'detections': [{'text':'五月天','confidence':.96,'rectangle':[300,180,520,270]},
                                  {'text':'恋爱ing','confidence':.96,'rectangle':[320,260,610,360]}]}]
        masks = _timed_text_masks(frames, (), (960,540), (1920,1080), .5, self.root)
        self.assertEqual(len(masks), 1)
        self.assertLess(masks[0]['rectangle'][1], 360)
        self.assertGreater(masks[0]['rectangle'][3], 720)

    def test_long_caption_includes_ocr_omitted_trailing_punctuation_context(self):
        frames = [{'detections': [{'text':'just my pride','confidence':.99,
                                  'rectangle':[277,103,584,163]}]}]
        masks = _timed_text_masks(frames, (), (960,540), (1920,1080), .5, self.root)
        self.assertGreaterEqual(masks[0]['rectangle'][2], 1300)


if __name__ == "__main__":
    unittest.main()
