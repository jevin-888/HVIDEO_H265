"""Run the production overlay detector without encoding or changing a video."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from lyrics_log import LyricsTaskLog
from overlay_detector import detect_overlay_regions


def main(argv, app):
    parser = argparse.ArgumentParser(description="仅检测画面文字并保存诊断，不修改视频")
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="诊断日志路径；同名日志自动编号")
    args = parser.parse_args(argv)
    log = LyricsTaskLog(args.output)
    try:
        log.write("OCR 诊断程序", json.dumps({"version": app.APP_VERSION, "source": str(args.source)}, ensure_ascii=False))
        ffmpeg = app.find_binary("ffmpeg", None, required=True)
        ffprobe = app.find_binary("ffprobe", None, required=True)
        metadata = subprocess.run([ffprobe, "-v", "error", "-show_streams", "-of", "json", str(args.source)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
            **app._hidden_process_options())
        if metadata.returncode:
            raise RuntimeError(metadata.stderr)
        stream = next(s for s in json.loads(metadata.stdout)["streams"] if s.get("codec_type") == "video")
        with tempfile.TemporaryDirectory(prefix="h265-ocr-diagnostics-") as directory:
            detection = detect_overlay_regions(ffmpeg, args.source, Path(directory),
                output_width=int(stream["width"]), output_height=int(stream["height"]),
                hidden_options=app._hidden_process_options(),
                diagnostics_path=log.path.with_suffix(".ocr.json"),
                diagnostics_callback=lambda stage, details: log.write("OCR / " + stage, json.dumps(details, ensure_ascii=False)))
        log.write("检测结果", json.dumps(detection.as_dict(), ensure_ascii=False))
        return 1 if detection.error or detection.method == "no-sample-frames" else 0
    except Exception:
        log.exception("OCR 诊断异常（完整 traceback）")
        return 1
