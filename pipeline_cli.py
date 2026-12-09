"""Command-line entry point for the automatic MV replacement pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from auto_pipeline import PipelineOptions, parse_rects, run_pipeline


def main(argv, app) -> int:
    parser = argparse.ArgumentParser(description="自动下载无字幕 MV、识别歌词并保留原双音轨封装 MKV")
    parser.add_argument("source", help="原歌曲视频（必须包含两条音轨）")
    parser.add_argument("--mv-url", default="", help="酷狗 MV 页面地址、直接视频地址或本地无字幕 MV；省略时按歌库数据自动搜索")
    parser.add_argument("-o", "--output", help="输出位置；文件名统一为歌曲编号.mkv，默认保存到原视频旁的自动替换结果目录")
    parser.add_argument("--sheet", help="歌曲数据表 .xlsx/.csv")
    parser.add_argument("--song-no", default="", help="数据表歌曲编号")
    parser.add_argument("--title", default="", help="歌名；提供数据表时可省略")
    parser.add_argument("--artist", default="", help="歌手；提供数据表时可省略")
    parser.add_argument("--asr-language", default="auto", help="音频识别语言，默认 auto")
    parser.add_argument("--asr-model", choices=("qwen", "firered"), default="qwen", help="歌词模型；firered 不使用参考 LRC")
    parser.add_argument("--engine", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--vocal-separation", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--watermark-rect", help="手工指定水印/硬字幕区域 left,top,right,bottom；多个区域用分号分隔；留空自动检测")
    parser.add_argument("--watermark-model", choices=("sttn", "lama", "opencv", "fast"), default="sttn",
                        help="去除模型；opencv 使用自动检测区域的 Telea 修复，fast 使用 FFmpeg delogo")
    parser.add_argument("--watermark-engine", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--skip-watermark", action="store_true", help="跳过去水印并强制进入人工审核")
    parser.add_argument("--sync-tolerance", type=float, default=0.5, help="允许的时长差，单位秒")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        output = Path(args.output).expanduser() if args.output else Path(args.source).parent / '自动替换结果' / (Path(args.source).stem + '.mkv')
        rects = parse_rects(args.watermark_rect) if args.watermark_rect else ()
        result = run_pipeline(
            app,
            PipelineOptions(
                source=Path(args.source), mv_source=args.mv_url, output=output,
                title=args.title, artist=args.artist, sheet=Path(args.sheet) if args.sheet else None,
                song_no=args.song_no, asr_language=args.asr_language, asr_model=args.asr_model, engine=args.engine,
                vocal_separation=args.vocal_separation, watermark_rect=rects[0] if len(rects) == 1 else None,
                watermark_rects=rects,
                watermark_model=args.watermark_model, watermark_engine=args.watermark_engine,
                skip_watermark=args.skip_watermark, sync_tolerance=args.sync_tolerance,
                overwrite=args.overwrite,
            ),
            progress_callback=lambda _fraction, message: app._safe_print(message),
        )
        app._safe_print(f"输出：{result.output}")
        app._safe_print(f"状态：{result.status}")
        app._safe_print(f"日志：{result.log}")
        if result.review_reasons:
            app._safe_print("审核原因：" + "；".join(result.review_reasons))
        return 0
    except Exception as exc:
        app._safe_print(f"自动替换失败：{exc}", file=sys.stderr)
        return 1

