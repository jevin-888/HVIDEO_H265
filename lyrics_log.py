"""Persistent UTF-8 diagnostics shared by lyric GUI, CLI and service."""
from datetime import datetime
from functools import wraps
import json
import os
from pathlib import Path
import threading
import traceback
import uuid


class LyricsTaskLog:
    def __init__(self, preferred=None, observer=None, *, append=False):
        self._lock = threading.RLock()
        self.observer = observer
        fallback = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData/Local') / 'Hvideo-H265/logs'
        preferred = Path(preferred).expanduser().resolve() if preferred else None
        candidates = [preferred] if preferred else []
        candidates.append(fallback / f'lyrics-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}.log')
        for candidate in candidates:
            try:
                candidate.parent.mkdir(parents=True, exist_ok=True)
                for index in range(10000):
                    path = candidate if index == 0 else candidate.with_name(f'{candidate.stem}_{index}{candidate.suffix}')
                    try:
                        with path.open('a' if append else 'x', encoding='utf-8-sig') as stream:
                            stream.write('Hvideo H265 歌词任务完整日志\n')
                        self.path = path
                        break
                    except FileExistsError:
                        continue
                else:
                    raise OSError('日志文件名冲突过多')
                break
            except OSError:
                if candidate == candidates[-1]:
                    raise
        self.write('开始', f'日志位置：{self.path}')

    def _fallback(self):
        fallback = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData/Local') / 'Hvideo-H265/logs'
        fallback.mkdir(parents=True, exist_ok=True)
        stem = f'lyrics-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}.log'
        path = fallback / stem
        with path.open('x', encoding='utf-8-sig') as stream:
            stream.write('Hvideo H265 歌词任务完整日志\n')
        self.path = path
        return path

    def write(self, stage, text):
        entry = f'\n[{datetime.now():%Y-%m-%d %H:%M:%S}] {stage}\n{str(text).rstrip()}\n'
        with self._lock:
            try:
                with self.path.open('a', encoding='utf-8', newline='') as stream:
                    stream.write(entry)
            except OSError:
                # A network output directory can become read-only or have its
                # file locked while the video is still usable.  Move logging
                # to the durable local log and let the media pipeline proceed.
                self._fallback()
                with self.path.open('a', encoding='utf-8', newline='') as stream:
                    stream.write(entry)
        if self.observer:
            self.observer(stage, str(text), self.path)

    def exception(self, stage):
        self.write(stage, traceback.format_exc())


def logged_operation(function):
    """Record exceptions outside temporary workdirs without changing callers."""
    @wraps(function)
    def wrapper(self, *args, **kwargs):
        if self.task_log is None:
            self.task_log = LyricsTaskLog()
        source = args[0] if args else kwargs.get('source', '')
        options = args[1] if function.__name__ == 'recognize' and len(args) > 1 else kwargs.get('options')
        self.task_log.write(function.__name__, json.dumps({
            'source': str(source), 'target': str(args[1]) if function.__name__ == 'export' and len(args) > 1 else '',
            'options': vars(options) if options is not None else '默认参数',
            'reference_name': kwargs.get('reference_name', ''),
            'reference_lines': len(kwargs.get('reference_lines') or []),
        }, ensure_ascii=False, indent=2))
        callback = kwargs.get('progress_callback')
        def progress(fraction, message):
            self.task_log.write('进度', f'{fraction:.1%} {message}')
            if callback:
                callback(fraction, message)
        kwargs['progress_callback'] = progress
        try:
            result = function(self, *args, **kwargs)
        except Exception:
            self.task_log.exception(function.__name__ + ' 异常（完整 traceback）')
            raise
        self.task_log.write(function.__name__, '完成')
        return result
    return wrapper
