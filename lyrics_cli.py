"""CLI uses exactly the same lyric service and options as the GUI."""
import argparse
from pathlib import Path
from lyrics import LyricsOptions, LyricsService, load_project, save_project
from lyrics_languages import QWEN_LANGUAGE_CODES
from lyrics_log import LyricsTaskLog
from lyrics import next_lyrics_target, verification_summary
from song_catalog import display_song_name, match_song, read_catalog
from lyrics_reference import load_lyric_lines, search_lyrics, candidate_text

def main(argv, app):
    task_log = None
    parser = argparse.ArgumentParser(description='Qwen 多语言歌词：识别/重新对齐/双音轨 MKV')
    parser.add_argument('action', choices=('recognize', 'align', 'export', 'auto'))
    parser.add_argument('input')
    parser.add_argument('-o', '--output', required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--project', help='歌词工程 JSON')
    group.add_argument('--ass', help='已有 ASS 原样封装')
    group.add_argument('--lrc', help='LRC/TXT 歌词行参考；忽略其中时间戳，由模型重新对齐')
    parser.add_argument('--lrclib', action='store_true', help='从 LRCLIB 搜索同步歌词行；忽略平台时间戳')
    parser.add_argument('--runtime-dir', default='')
    parser.add_argument('--model-dir', default='')
    parser.add_argument('--engine', choices=('auto', 'cpu', 'gpu'), default='auto')
    parser.add_argument('--vocal-separation', choices=('auto', 'on', 'off'), default='auto', help='歌词对齐前用 MDX 去除原唱中的伴奏；默认自动开启')
    parser.add_argument('--asr-language', choices=QWEN_LANGUAGE_CODES, default='id', help='Qwen 识别语言代码；id 为印尼语，auto 为自动检测')
    parser.add_argument('--title', default='')
    parser.add_argument('--artist', default='')
    parser.add_argument('--max-line-chars', type=int, default=36)
    parser.add_argument('--sheet', help='歌曲数据表；自动读取歌名、歌手和歌曲编号')
    parser.add_argument('--song-no', help='指定歌曲编号；省略时按视频文件名匹配')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    try:
        app.require_registration()
        sheet_row = None
        if args.sheet or not (args.title and args.artist):
            rows = read_catalog(args.sheet or None)
            sheet_row = next((row for row in rows if args.song_no and row['song_no'] == args.song_no), None) if args.song_no else match_song(rows, args.input)
            if sheet_row is None and args.sheet: raise ValueError('数据表中找不到当前视频对应的歌曲编号')
            if sheet_row:
                args.title = args.title or display_song_name(sheet_row['song_name'])
                args.artist = args.artist or sheet_row['singer_name']
        options = LyricsOptions(args.engine, args.runtime_dir, args.model_dir, args.max_line_chars, args.title, args.artist,
                                asr_language=args.asr_language, vocal_separation=args.vocal_separation)
        options.validate()
        if args.action in ('recognize', 'align'):
            output = Path(args.output).resolve()
        elif sheet_row and Path(args.output).suffix.lower() != '.mkv':
            output = next_lyrics_target(args.input, args.output, sheet_row['song_no'] + '.mkv', overwrite=args.overwrite)
        else:
            requested = Path(args.output).resolve()
            output = next_lyrics_target(args.input, str(requested.parent), requested.name, overwrite=args.overwrite)
        if output == Path(args.input).resolve() or (args.ass and output == Path(args.ass).resolve()):
            raise ValueError('输出不能覆盖源视频/ASS')
        if output.exists() and not args.overwrite:
            raise FileExistsError('编号后的结果也已存在，请另选名称或使用 --overwrite')
        task_log = LyricsTaskLog(output.with_suffix('.lyrics.log'))
        app._safe_print(f'完整日志：{task_log.path}')
        service = LyricsService(app, task_log=task_log)
        progress = lambda _fraction, message: app._safe_print(message)
        project = load_project(args.project) if args.project else None
        reference_lines = load_lyric_lines(args.lrc) if args.lrc else None
        reference_name = Path(args.lrc).name if args.lrc else ''
        if args.lrclib:
            if not args.title or not args.artist:
                raise ValueError('--lrclib 需要 --title、--artist，或同时使用 --sheet')
            matches = search_lyrics(args.title, args.artist)
            if not matches: raise ValueError('LRCLIB 没有找到带歌词文字的结果')
            reference_lines = __import__('lyrics_reference').parse_lyric_lines(candidate_text(matches[0]))
            reference_name = 'LRCLIB:' + str(matches[0].get('id', ''))
        if args.action in ('recognize', 'align'):
            if args.ass or (args.action == 'recognize' and project) or (args.action == 'align' and not (project or reference_lines)):
                raise ValueError('recognize 不接收工程/ASS，align 需要 --project')
            if output.suffix.lower() != '.json': raise ValueError('识别/对齐请输出 .json')
            project = service.recognize(args.input, options, project=project, reference_lines=reference_lines, reference_name=reference_name, progress_callback=progress)
            save_project(project, output)
        elif args.action == 'export':
            service.export(args.input, output, project=project, ass_path=args.ass, options=options, overwrite=args.overwrite, progress_callback=progress)
        else:
            if args.ass: raise ValueError('现成 ASS 请使用 export')
            project = service.recognize(args.input, options, project=project, reference_lines=reference_lines, reference_name=reference_name, progress_callback=progress)
            service.export(args.input, output, project=project, options=options, overwrite=args.overwrite, progress_callback=progress)
        app._safe_print(f'完成：{output}')
        if project:
            app._safe_print(verification_summary(project.lyric_verification))
        return 0
    except Exception as exc:
        if task_log:
            task_log.exception('命令行任务异常')
            app._safe_print(f'完整日志：{task_log.path}')
        app._safe_print(f'错误：{exc}')
        return 2
