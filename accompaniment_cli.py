"""One CLI entry maps to the same options/service used by the desktop panel."""
import argparse
from accompaniment import AccompanimentOptions, AccompanimentService, plan_jobs


def main(argv, app):
    parser = argparse.ArgumentParser(description='生成 MP4 第二音轨伴奏，第一音轨为所选原唱')
    parser.add_argument('inputs', nargs='+')
    parser.add_argument('-o', '--output-dir')
    parser.add_argument('-r', '--recursive', action='store_true')
    parser.add_argument('--engine', choices=('auto', 'cpu', 'gpu'), default='auto')
    parser.add_argument('--audio-track', type=int, default=1, help='原唱音轨序号（从1开始）')
    parser.add_argument('--denoise', action='store_true', help='正负双推理降噪，耗时约翻倍')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    try:
        settings = AccompanimentOptions(args.engine, args.audio_track, args.denoise)
        settings.validate()
        app.require_registration()
        sources = [p for p in app.expand_inputs(args.inputs, args.recursive) if '_karaoke' not in p.stem.lower()]
        if not sources:
            raise ValueError('没有源视频；已生成的 _karaoke 文件会自动跳过')
        service = AccompanimentService(app)
        failed = 0
        for source, target in plan_jobs(sources, args.output_dir):
            try:
                service.export(source, target, settings, overwrite=args.overwrite,
                               engine_callback=app._safe_print)
                app._safe_print(f'完成：{target}')
            except Exception as exc:
                failed += 1
                app._safe_print(f'失败：{source}：{exc}')
        app._safe_print(f'伴奏处理结束：成功 {len(sources)-failed}，失败 {failed}')
        return 1 if failed else 0
    except Exception as exc:
        app._safe_print(f'错误：{exc}')
        return 2
