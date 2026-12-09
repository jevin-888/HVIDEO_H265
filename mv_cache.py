"""Persistent raw MV cache, independent of disposable synthesis workspaces."""
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from kugou_downloader import KugouVideo


def default_cache_dir():
    base = Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path(__file__).parent
    return base / 'MV缓存'


def _key(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()


def _read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.writing-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _digest(path, cancel):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(4 * 1024 * 1024):
            if cancel is not None and cancel.is_set():
                raise RuntimeError('用户已停止缓存校验')
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _locked(path, cancel):
    """OS locks release on process termination; no stale lock to delete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        deadline = time.monotonic() + 600
        while True:
            if cancel is not None and cancel.is_set():
                raise RuntimeError('用户已停止等待 MV 缓存')
            try:
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError('等待其他任务写入 MV 缓存超时，请稍后重试')
                if cancel is not None: cancel.wait(.2)
                else: time.sleep(.2)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt': msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class MVCache:
    def __init__(self, root=None, *, cancel=None, log=None):
        self.root = Path(root) if root is not None else default_cache_dir()
        self.cancel = cancel
        self.log = log or (lambda message: None)

    def candidates(self, query, search):
        """Try remembered versions offline; search only when none is accepted."""
        path = self.root / 'queries' / (_key(query) + '.json')
        old = _read(path)
        seen = set()
        if isinstance(old, dict) and old.get('query') == query:
            for row in old.get('candidates', []):
                if isinstance(row, dict) and isinstance(row.get('mvhash'), str):
                    key = row['mvhash'].casefold()
                    if key not in seen:
                        seen.add(key)
                        yield row
        rows = search()
        _write(path, dict(query=query, candidates=rows))
        for row in rows:
            key = str(row['mvhash']).casefold()
            if key not in seen:
                seen.add(key)
                yield row

    def fetch(self, identity, resolve, download, validate):
        """Publish only complete, probeable media; verify SHA-256 on every hit."""
        folder = self.root / 'videos' / _key(identity)
        folder.mkdir(parents=True, exist_ok=True)
        media, manifest = folder / 'original.mp4', folder / 'source.json'
        with _locked(folder / '.lock', self.cancel):
            saved = _read(manifest)
            if isinstance(saved, dict) and saved.get('identity') == identity and media.is_file():
                try:
                    if media.stat().st_size != saved['size'] or _digest(media, self.cancel) != saved['sha256']:
                        raise ValueError('文件大小或 SHA-256 不一致')
                    video = KugouVideo(**saved['video'])
                    validate(media)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    self.log('缓存失效，重新下载：' + str(exc))
                else:
                    self.log('命中 MV 缓存，不访问下载地址：' + str(media))
                    return media, video, True
            # Temporary files survive neither successful nor failed attempts;
            # completed media survives any later ASR/render/mux failure.
            with tempfile.TemporaryDirectory(prefix='.download-', dir=folder) as temp:
                target = Path(temp) / 'download.mp4'
                video = resolve()
                download(video.media_url, target)
                if self.cancel is not None and self.cancel.is_set():
                    raise RuntimeError('用户已停止下载')
                validate(target)
                size = target.stat().st_size
                if not size: raise ValueError('下载文件为空，未保存缓存')
                checksum = _digest(target, self.cancel)
                target.replace(media)
                _write(manifest, dict(identity=identity, size=size, sha256=checksum, video=asdict(video)))
            self.log('下载 MV 已永久保存：' + str(media))
            return media, video, False
