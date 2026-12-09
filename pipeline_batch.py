"""Sequential catalog jobs; no GUI access and no implicit input overwrite."""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import re
import stat
import threading
import uuid

from auto_pipeline import PipelineOptions, run_pipeline, valid_song_code
from lyrics_log import LyricsTaskLog
from lyrics import LyricsOptions, LyricsService, lyrics_paths
from lyrics_reference import PROVIDERS, candidate_rank, candidate_text, parse_lyric_lines, search_lyrics
from song_catalog import display_song_name, singer_names

VIDEO_SUFFIXES = {'.mkv', '.mp4', '.mov', '.m4v', '.ts', '.avi', '.mpg', '.mpeg'}


def scan_lyrics_catalog(rows, video_dir, *, cancel_event=None):
    """Match finished karaoke videos to catalog rows by code, title and singer.

    The old full-MV batch requires an exact numbered source.  Finished karaoke
    files normally use names such as ``歌名 歌手_karaoke.mp4``; this scanner
    keeps all catalog rows and reports those matches separately so the UI can
    show unmatched and ambiguous files instead of silently dropping records.
    """
    cancel_event = cancel_event or threading.Event()
    root = Path(video_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError('已制作视频目录不存在或无法访问：' + str(root))
    files = []
    for directory, dirs, names in os.walk(root):
        if cancel_event.is_set():
            raise RuntimeError('已取消视频目录扫描')
        dirs[:] = [name for name in dirs if not name.startswith('.')]
        for name in names:
            path = Path(directory) / name
            if path.suffix.casefold() in VIDEO_SUFFIXES:
                try:
                    if stat.S_ISREG(path.stat().st_mode):
                        files.append(path)
                except FileNotFoundError:
                    continue
    files.sort(key=lambda path: (str(path.parent).casefold(), path.name.casefold()))
    rows_by_code = {str(row.get('song_no', '')).strip().casefold(): row
                    for row in rows if str(row.get('song_no', '')).strip()}
    by_code = defaultdict(list)
    unmatched = []
    for source in files:
        if cancel_event.is_set():
            raise RuntimeError('已取消视频目录扫描')
        stem = source.stem.casefold()
        row = rows_by_code.get(stem)
        if row is None:
            # Renamed catalog videos may keep a descriptive suffix such as
            # ``60000149_karaoke.mp4``. Resolve their leading numeric or YN ID
            # in O(1) instead of fuzzy-scanning every catalog row per file.
            match = re.match(r'^((?:[a-z]+\d+|\d+))(?:$|[ _.-])', stem)
            if match:
                row = rows_by_code.get(match.group(1))
        if row is None:
            unmatched.append(str(source))
            continue
        by_code[str(row.get('song_no', '')).strip().casefold()].append(source)
    row_sources = {}
    ambiguous_codes = []
    missing_codes = []
    for row in rows:
        code = str(row.get('song_no', '')).strip()
        paths = by_code.get(code.casefold(), [])
        if len(paths) == 1:
            row_sources[code.casefold()] = paths[0]
        elif len(paths) > 1:
            ambiguous_codes.append(code)
        else:
            missing_codes.append(code)
    return dict(files=files, row_sources=row_sources, by_code=dict(by_code),
                ambiguous_codes=ambiguous_codes, missing_codes=missing_codes,
                unmatched_files=unmatched, matched=len(row_sources),
                ambiguous=len(ambiguous_codes), unmatched=len(unmatched))


def run_lyrics_catalog_batch(app, rows, video_dir, output_dir, *, cancel_event=None,
                             notify=None, asr_model='qwen', engine='auto',
                             vocal_separation='auto', asr_language='auto',
                             overwrite=False, providers=None):
    """Recognize lyrics in finished videos and export numbered MKV files.

    Each selected song is independent: a missing match, lyric search failure,
    or model error is written to its own log and the following songs continue.
    """
    if asr_model not in ('qwen', 'firered'):
        raise ValueError('未知歌词识别模型')
    cancel_event = cancel_event or threading.Event()
    notify = notify or (lambda *event: None)
    rows = deepcopy(list(rows))
    if not rows:
        raise ValueError('请先勾选歌曲数据')
    video_dir, output_dir = Path(video_dir).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    if video_dir == output_dir:
        raise ValueError('输出目录不能与视频目录相同')
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData/Local') / 'Hvideo-H265/logs'
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f'lyrics-batch-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}.json'
    report = dict(status='running', mode='direct-lyrics', video_dir=str(video_dir),
                  output_dir=str(output_dir), asr_model=asr_model, jobs=[])

    def save():
        temporary = report_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        temporary.replace(report_path)

    try:
        notify('stage', '正在扫描视频目录并匹配歌曲编号…')
        scan = scan_lyrics_catalog(rows, video_dir, cancel_event=cancel_event)
    except Exception as exc:
        report['status'] = 'failed'; report['error'] = str(exc); save()
        raise
    row_sources = scan['row_sources']
    providers = tuple(providers or PROVIDERS)
    runtime_dir, model_dir = lyrics_paths()
    jobs = []
    for row in rows:
        code = str(row.get('song_no', '')).strip()
        source = row_sources.get(code.casefold())
        output = output_dir / (code + '.mkv') if valid_song_code(code) else output_dir / 'invalid-song.mkv'
        job = dict(row=row, status='queued', source=str(source or ''), output=str(output), message='等待处理')
        if not source:
            job.update(status='failed', message='视频目录中没有唯一匹配的视频' if code in scan['missing_codes'] else '匹配到多个同歌曲视频，请保留一个')
        jobs.append(job)
    report['jobs'] = jobs; save()
    duplicate_codes = Counter(str(row.get('song_no', '')).strip().casefold() for row in rows)
    base = LyricsOptions(engine=engine, runtime_dir=str(runtime_dir), model_dir=str(model_dir),
                          asr_language=asr_language, vocal_separation=vocal_separation,
                          asr_model=asr_model)
    for index, job in enumerate(jobs):
        if cancel_event.is_set():
            job.update(status='cancelled', message='已停止，未执行')
            notify('job', index, dict(job)); continue
        row, code = job['row'], str(job['row'].get('song_no', '')).strip()
        source = Path(job['source']) if job['source'] else None
        try:
            if job['status'] == 'failed':
                raise ValueError(job['message'])
            if not valid_song_code(code):
                raise ValueError('歌曲编号无效，不能生成文件名')
            if duplicate_codes[code.casefold()] > 1:
                raise ValueError('选中数据存在重复歌曲编号，请核对记录')
            output = Path(job['output'])
            if output.resolve() == source.resolve():
                raise ValueError('输出不能覆盖原视频')
            sidecars = (output, output.with_suffix('.ass'), output.with_suffix('.lyrics.json'))
            if not overwrite and any(path.exists() for path in sidecars):
                job.update(status='skipped', message='已有 MKV/ASS/歌词工程，已跳过')
                notify('job', index, dict(job)); save(); continue
            job.update(status='running', message=('FireRed 直接音频识别，不搜索网络歌词…'
                       if asr_model == 'firered' else '搜索歌词并识别逐字时间…'))
            notify('job', index, dict(job)); save()
            title = display_song_name(row.get('song_name', ''))
            artist = str(row.get('singer_name', '')).strip()
            task_log = LyricsTaskLog(output.with_suffix('.lyrics.log'), append=True)
            service = LyricsService(app, task_log=task_log)
            reference_lines, reference_name = None, ''
            if asr_model == 'qwen':
                duration = float(service.probe(source)['format'].get('duration') or 0)
                notify('progress', index, 0.05, '搜索歌词：' + title)
                matches = search_lyrics(title, artist, artist_aliases=singer_names(row)[1:],
                                        providers=providers, cancel_event=cancel_event,
                                        progress_callback=lambda message: task_log.write('歌词搜索', message))
                if not matches:
                    raise ValueError('没有找到可用歌词')
                matches.sort(key=lambda item: candidate_rank(item, duration))
                selected = matches[0]
                reference_lines = parse_lyric_lines(candidate_text(selected))
                reference_name = selected.get('provider', 'lyrics') + ':' + str(selected.get('id', ''))
            else:
                notify('progress', index, 0.05, 'FireRed 直接音频识别：不搜索 LRC，不核对歌手')
            task_log.write('批量任务参数', f'输入：{source}\n输出：{output}\n歌曲：{title} / {artist}\n模型：{asr_model}\n歌词：{reference_name or "直接音频识别，不使用参考 LRC，不搜索歌手"}')
            options = LyricsOptions(engine=base.engine, runtime_dir=base.runtime_dir, model_dir=base.model_dir,
                                    max_line_chars=base.max_line_chars, title=title, artist=artist,
                                    producer=base.producer, asr_language=base.asr_language,
                                    vocal_separation=base.vocal_separation, asr_model=base.asr_model)
            project = service.recognize(source, options, reference_lines=reference_lines,
                reference_name=reference_name, cancel_event=cancel_event,
                progress_callback=lambda fraction, message: notify('progress', index, .1 + fraction * .75, message))
            service.export(source, output, project=project, options=options, overwrite=overwrite,
                           cancel_event=cancel_event,
                           progress_callback=lambda fraction, message: notify('progress', index, .85 + fraction * .15, message))
            job.update(status='review', message='已生成 MKV、ASS、歌词工程', log=str(task_log.path))
            task_log.write('批量任务完成', str(output))
        except Exception as exc:
            job.update(status='cancelled' if cancel_event.is_set() else 'failed', message=str(exc))
            safe_code = code if valid_song_code(code) else f'invalid-row-{index + 1}'
            task_log = LyricsTaskLog(output_dir / (safe_code + '.lyrics.log'), append=True)
            task_log.exception('批量歌词任务失败：' + str(exc))
            job['log'] = str(task_log.path)
        notify('job', index, dict(job)); save()
    report['status'] = 'cancelled' if cancel_event.is_set() else 'finished'
    save()
    return report_path, jobs


def index_library(folder, excluded, cancel_event):
    """Scan once per batch; never treat generated outputs as originals."""
    index = defaultdict(list)
    def fail(error):
        raise error
    for directory, dirs, files in os.walk(folder, onerror=fail):
        if cancel_event.is_set():
            raise RuntimeError('已取消歌库扫描，未更新歌曲数据')
        dirs[:] = [name for name in dirs if not name.startswith('.h265-')
                   and (Path(directory) / name).resolve() != excluded]
        for name in files:
            path = Path(directory) / name
            if path.suffix.lower() in VIDEO_SUFFIXES:
                try:
                    is_file = stat.S_ISREG(path.stat().st_mode)
                except FileNotFoundError:
                    continue
                if is_file:
                    index[path.stem.casefold()].append(path)
    return index


def reconcile_catalog(rows, library, output_dir, *, cancel_event=None):
    """Remove only records whose exact numbered original is absent after a full scan."""
    cancel_event = cancel_event or threading.Event()
    library, output_dir = Path(library).resolve(), Path(output_dir).resolve()
    if not library.is_dir():
        raise ValueError('原歌库目录不存在或无法访问，未删除歌曲数据')
    if library == output_dir:
        raise ValueError('成品目录不能与原歌库根目录相同，未删除歌曲数据')
    index = index_library(library, output_dir, cancel_event)
    if cancel_event.is_set() or not library.is_dir():
        raise RuntimeError('歌库扫描取消或目录已断开，未删除歌曲数据')
    matched, missing, ambiguous = [], [], []
    for row in rows:
        code = str(row.get('song_no', '')).strip()
        paths = index.get(code.casefold(), []) if valid_song_code(code) else []
        if paths:
            matched.append(row)
            if len(paths) > 1:
                ambiguous.append(code)
        else:
            missing.append(code)
    return matched, dict(total=len(rows), matched=len(matched), removed=len(missing),
                        missing_codes=missing, ambiguous_codes=ambiguous)


def run_catalog_batch(app, rows, library, output_dir, *, cancel_event=None, notify=None, runner=None, asr_model='qwen'):
    """Only selected row snapshots become jobs; failures do not block later rows."""
    runner = runner or run_pipeline
    if asr_model not in ('qwen', 'firered'):
        raise ValueError('未知歌词识别模型')
    cancel_event = cancel_event or threading.Event()
    notify = notify or (lambda *event: None)
    rows = deepcopy(list(rows))
    if not rows:
        raise ValueError('请先勾选歌曲数据')
    library, output_dir = Path(library).resolve(), Path(output_dir).resolve()
    if not library.is_dir():
        raise ValueError('歌库目录不存在或无法访问')
    if output_dir == library:
        raise ValueError('成品目录不能与歌库根目录相同')
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData/Local') / 'Hvideo-H265/logs'
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f'batch-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}.json'
    jobs = [dict(row=row, status='queued', source='', output='', message='等待处理') for row in rows]
    report = dict(status='running', library=str(library), output_dir=str(output_dir), asr_model=asr_model, jobs=jobs)

    def save():
        temporary = report_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(report_path)

    save()
    notify('stage', '正在扫描歌库视频，按完整歌曲编号匹配…')
    try:
        index = index_library(library, output_dir, cancel_event)
    except Exception as exc:
        for i, job in enumerate(jobs):
            job.update(status='failed', message=f'歌库扫描失败：{exc}')
            notify('job', i, dict(job))
        report['status'] = 'failed'
        save()
        return report_path, jobs
    counts = Counter(str(row.get('song_no', '')).strip().casefold() for row in rows)
    for i, job in enumerate(jobs):
        if cancel_event.is_set():
            for rest in range(i, len(jobs)):
                jobs[rest].update(status='cancelled', message='已停止，未执行')
                notify('job', rest, dict(jobs[rest]))
            break
        row = job['row']
        code = str(row.get('song_no', '')).strip()
        try:
            if not valid_song_code(code):
                raise ValueError('歌曲编号无效，不能生成文件名')
            if counts[code.casefold()] > 1:
                raise ValueError('选中数据存在重复歌曲编号，请核对记录')
            paths = index.get(code.casefold(), [])
            if len(paths) != 1:
                raise ValueError('找不到编号同名原视频' if not paths else f'找到 {len(paths)} 个同编号原视频，无法唯一匹配')
            source = paths[0]
            output = output_dir / (code + '.mkv')
            job.update(source=str(source), output=str(output))
            if output.resolve() == source.resolve():
                raise ValueError('输出不能覆盖原视频')
            if any(path.exists() for path in (output, output.with_suffix('.ass'),
                    output.with_suffix('.lyrics.json'), output.with_suffix('.pipeline.json'))):
                job.update(status='skipped', message='已有结果，已跳过；请在审核后移动成品或选择新成品目录')
            else:
                job.update(status='running', message='自动搜索 MV、处理画面、生成歌词及双音轨 MKV')
                notify('job', i, dict(job))
                save()
                options = PipelineOptions(source=source, mv_source='', output=output,
                                          song_no=code, catalog_row=deepcopy(row), asr_model=asr_model)
                result = runner(app, options, cancel_event=cancel_event,
                                progress_callback=lambda fraction, message, n=i:
                                    notify('progress', n, fraction, message))
                job.update(status='review', message='待审核' + (
                    '：' + '；'.join(result.review_reasons) if result.review_reasons else ''),
                    output=str(result.output), log=str(result.log))
        except Exception as exc:
            job.update(status='cancelled' if cancel_event.is_set() else 'failed', message=str(exc))
            safe_code = code if valid_song_code(code) else f'invalid-row-{i+1}'
            log = LyricsTaskLog(output_dir / (safe_code + '.error.log'), append=True)
            log.exception('批处理失败：' + str(exc))
            job['log'] = str(log.path)
        notify('job', i, dict(job))
        save()
    report['status'] = 'cancelled' if cancel_event.is_set() else 'finished'
    save()
    return report_path, jobs
