"""Batch CLI for removing soft subtitle streams."""

import argparse

from subtitle_removal import SubtitleRemovalService, plan_jobs


def main(argv, app):
    parser = argparse.ArgumentParser(description='移除视频中的软字幕轨道，视频和音频不重编码')
    parser.add_argument('inputs', nargs='+')
    parser.add_argument('-o', '--output-dir')
    parser.add_argument('-r', '--recursive', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--all', action='store_true', help='移除全部软字幕；默认仅移除 ASS/SSA')
    args = parser.parse_args(argv)
    try:
        app.require_registration()
        inputs = [p for p in app.expand_inputs(args.inputs, args.recursive) if '_nosub' not in p.stem.lower()]
        jobs = plan_jobs(inputs, args.output_dir, overwrite=args.overwrite)
        if not jobs:
            raise ValueError('没有待处理的视频文件')
        service = SubtitleRemovalService(app)
        failures = 0
        for source, target in jobs:
            try:
                service.export(source, target, remove_all=args.all, overwrite=args.overwrite)
                print(f'完成：{source} -> {target}')
            except Exception as exc:
                failures += 1
                print(f'失败：{source}：{exc}')
        print(f'处理结束：成功 {len(jobs)-failures} / 失败 {failures}')
        return int(failures > 0)
    except Exception as exc:
        print(f'错误：{exc}')
        return 2
