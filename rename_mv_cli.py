"""Rename downloaded MV files to the song_no values from the import sheet."""
import argparse
from song_catalog import rename_mv_files

def main(argv, app):
    parser = argparse.ArgumentParser(description='按歌曲数据表编号重命名 MV 文件')
    parser.add_argument('--sheet', required=True, help='xlsx/xlsm/csv 数据表')
    parser.add_argument('--mv-dir', required=True, help='MV 文件夹，例如 D:\\MV')
    parser.add_argument('--apply', action='store_true', help='实际执行重命名；默认只预览')
    args = parser.parse_args(argv)
    try:
        jobs = rename_mv_files(args.mv_dir, args.sheet, apply=args.apply)
        for source, target, row in jobs:
            app._safe_print(('已重命名' if args.apply else '预览') + f'：{source.name} -> {target.name} · {row["song_name"]} / {row["singer_name"]}')
        app._safe_print(('完成' if args.apply else '预览完成') + f'：{len(jobs)} 个文件')
        return 0
    except Exception as exc:
        app._safe_print('错误：' + str(exc))
        return 2
