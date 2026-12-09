"""Lyric references with consistent metadata filtering for text and LRC."""
import base64
import binascii
import html
import json
from pathlib import Path
import re
import socket
import copy
from queue import Empty, Queue
import threading
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

# Some lyric endpoints append a confidence/segment suffix to the timestamp,
# e.g. ``[00:00.00-1]``.  Strip that suffix too, otherwise a following
# ``作词``/``作曲`` credit no longer starts at column zero and is accepted as
# a sung lyric line.
_STAMP = re.compile(r'\[\d+:\d+(?:[.:]\d+)?(?:-\d+(?:\.\d+)?)?\]')
_META = re.compile(r'^\[(?:ar|ti|al|by|offset|length|re|ve|au|id):.*\]$', re.I)
_WORD_STAMP = re.compile(r'<\d+:\d+(?:[.:]\d+)?>')

# Credits appended to otherwise valid LRC files are not sung content and make
# forced alignment produce long, nonsensical subtitle cues.
_CREDIT_START = re.compile(
    r'^(?:作词|作曲|编曲|改编曲|制作人?|混音师?|录音师?|母带|监制|发行|出品|出版|配器|和声|'
    r'键盘|吉他|低音吉他|贝斯|鼓|鼓手|和声|和音|尤克里里|计算机音乐编成|成音工程师|OP|SP)\s*[:：]',
    re.I,
)
_CREDIT_LINE = re.compile(
    r'^(?:lyrics?\s+by|written\s+by|composer|arranger|producer|mix(?:ed|ing)?\s+by|'
    r'master(?:ing)?\s+by|copyright|all\s+rights)\b', re.I,
)


def filter_sung_lyric_lines(lines):
    """Drop leading/trailing production metadata while keeping sung lines."""
    result = []
    credits_started = False
    for line in lines:
        text = str(line).strip()
        if not text:
            continue
        credit = bool(_CREDIT_START.match(text) or _CREDIT_LINE.match(text))
        if credit:
            # Credits before the first lyric are headers. Credits after lyric
            # text mark the end of the sung section.
            if result:
                credits_started = True
            continue
        if not credits_started:
            result.append(text)
    return result


def parse_lyric_lines(text):
    """Keep text/order/repetitions, discard LRC metadata and all timestamps."""
    lines = []
    for raw in str(text).lstrip('\ufeff').splitlines():
        if _META.match(raw.strip()):
            continue
        line = _WORD_STAMP.sub('', _STAMP.sub('', raw)).strip()
        line = ' '.join(line.split())
        if line:
            if any(ord(c) < 32 for c in line):
                raise ValueError('歌词含无效控制字符')
            lines.append(line)
    if not lines:
        raise ValueError('LRC / TXT 没有歌词文字')
    if len(lines) > 2000 or sum(map(len, lines)) > 100000:
        raise ValueError('歌词文本过长')
    return lines


def load_lyric_lines(path):
    file = Path(path)
    if file.suffix.lower() not in ('.lrc', '.txt'):
        raise ValueError('参考歌词需要 .lrc 或 .txt')
    if file.stat().st_size > 2_000_000:
        raise ValueError('参考歌词文件过大')
    return parse_lyric_lines(file.read_text(encoding='utf-8-sig'))


PROVIDERS = ('LRCLIB', '网易云', 'QQ音乐', '酷狗', 'Lyrics.ovh')

# Public lyric services are slow and are often queried repeatedly while a user
# edits a song title.  Keep a small in-process cache so a second lookup does
# not hit the network again.  Successful results live for 30 minutes; failures
# are held only briefly to avoid retry storms after a transient outage.
_CACHE_LOCK = threading.RLock()
_SEARCH_CACHE = {}
_CACHE_SOURCE_MARKER = None
_CACHE_SUCCESS_TTL = 30 * 60
_CACHE_FAILURE_TTL = 30


def clear_search_cache():
    """Clear the process-local public lyric cache (used by diagnostics/tests)."""
    with _CACHE_LOCK:
        _SEARCH_CACHE.clear()


class LyricsSearchError(ValueError):
    """No provider returned matching lyric text; contains per-provider diagnostics."""


def _key(value):
    value = unicodedata.normalize('NFKC', str(value)).casefold()
    return ''.join(char for char in value if char.isalnum())


def artist_variants(artist):
    """Try a catalog's band suffix without accepting unrelated singers/covers."""
    original = ' '.join(str(artist).split())
    short = re.sub(r'\s+band$', '', original, flags=re.I)
    return list(dict.fromkeys((original, short)))


def _request_json(url, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('搜索总时间已达上限')
    referer = 'https://y.qq.com/' if 'c.y.qq.com/' in url else 'https://music.163.com/'
    request = Request(url, headers={'User-Agent': 'Mozilla/5.0 Hvideo-H265-Lyrics/1.6.23',
                                    'Referer': referer})
    with urlopen(request, timeout=min(8, remaining)) as response:
        data = response.read(8_000_001)
    if len(data) > 8_000_000:
        raise ValueError('歌词查询响应过大')
    return json.loads(data)


def _matching(row, title, artists):
    names = row.get('artistNames') or [row.get('artistName', '')]
    return (_key(row.get('trackName', '')) == _key(title) and
            any(_key(name) in {_key(artist) for artist in artists} for name in names))


def _valid_rows(rows, title, artists, provider):
    if not isinstance(rows, list):
        raise ValueError('歌词平台返回格式无效')
    result = []
    for row in rows:
        if not isinstance(row, dict) or not _matching(row, title, artists) or row.get('instrumental'):
            continue
        try:
            row = clean_lyric_candidate(row, title, artists)
            parse_lyric_lines(candidate_text(row))
        except ValueError:
            continue
        result.append(dict(row, provider=provider))
    return result


def _is_lyric_metadata(line, title, artists):
    """Match complete provider headers, never a sung title or artist substring."""
    if _CREDIT_START.match(line) or _CREDIT_LINE.match(line) or re.match(
        r'^(?:歌名|歌曲名|演唱|歌手|作词|作曲|词曲|编曲|制作|制作人|制作统筹|词|曲|混音|录音|母带|监制|发行|出品|版权|'
        r'lyrics?\s+by|written\s+by|composer|arranger|producer)\s*[:：]', line, re.I):
        return True
    artists = [artist for artist in artists if str(artist).strip()]
    if not str(title).strip() or not artists:
        return False
    headers = {_key(title + artist) for artist in artists}
    if _key(line) in headers:
        return True
    # QQ's timestamped header can contain a singer alias: 五月天 (Mayday).
    # Text and timed paths must use this same predicate; candidate_text prefers LRC.
    parts = re.split(r'\s+[-–—]\s+', line, maxsplit=1)
    return (len(parts) == 2 and _key(parts[0]) == _key(title) and
            _key(re.sub(r'\s*[（(][^()（）]*[）)]\s*$', '', parts[1])) in
            {_key(artist) for artist in artists})


def _platform_lines(text, title, artists):
    """Remove platform song headers/credits while keeping sung lines and order."""
    lines = parse_lyric_lines(html.unescape(text))
    return '\n'.join(line for line in lines if not _is_lyric_metadata(line, title, artists))


def _platform_synced(text, title, artists):
    """Clean a timed lyric response while retaining genuine line timestamps.

    Provider timestamps are useful sentence-start anchors.  Metadata and
    credits must be removed before alignment; otherwise a credit at 00:00 can
    make CTC assign the first sung line to an arbitrary early peak.
    """
    result = []
    for raw in html.unescape(str(text or '')).splitlines():
        stamps = _STAMP.findall(raw)
        line = _WORD_STAMP.sub('', _STAMP.sub('', raw)).strip()
        line = ' '.join(line.split())
        if not line or _META.match(raw.strip()):
            continue
        if _is_lyric_metadata(line, title, artists):
            continue
        if stamps:
            result.append(stamps[0] + line)
    return '\n'.join(result)


def clean_lyric_candidate(row, title, artists):
    """Clean both representations, including LRCLIB and cached/raw candidates."""
    cleaned = dict(row)
    for field, cleaner in (('plainLyrics', _platform_lines), ('syncedLyrics', _platform_synced)):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            cleaned[field] = cleaner(value, title, artists)
    return cleaned


def clean_reference_lines(lines, title='', artists=()):
    """Apply the same filter to manual references before worker submission."""
    return [line for line in lines if not _is_lyric_metadata(str(line).strip(), title, artists)]


def timed_lyric_lines(row):
    """Return ``[{text, start}]`` from a candidate's cleaned synced lyrics."""
    text = row.get('syncedLyrics') if isinstance(row, dict) else ''
    result = []
    for raw in str(text or '').splitlines():
        match = _STAMP.match(raw.strip())
        if not match:
            continue
        try:
            stamp = match.group(0)[1:-1].split('-', 1)[0]
            minutes, seconds = stamp.split(':', 1)
            start = int(minutes) * 60 + float(seconds)
        except (ValueError, IndexError):
            continue
        line = _STAMP.sub('', raw).strip()
        line = ' '.join(line.split())
        if line:
            result.append({'text': line, 'start': start})
    return result


def _lrclib(title, artists, deadline):
    # Exact artist first, simplified band name next, title-only last. Every
    # result still requires matching title AND artist before it can be used.
    queries = [dict(track_name=title, artist_name=artist) for artist in artists]
    queries.append(dict(q=title))
    for query in queries:
        rows = _request_json('https://lrclib.net/api/search?' + urlencode(query), deadline)
        matches = _valid_rows(rows, title, artists, 'LRCLIB')
        if matches:
            return matches
    return []


def _netease(title, artists, deadline):
    base = 'https://music.163.com/api/'
    data = _request_json(base + 'search/get?' + urlencode(
        dict(s=title + ' ' + artists[-1], type=1, limit=20, offset=0)), deadline)
    if not isinstance(data, dict) or data.get('code') != 200:
        raise ValueError('搜索接口返回异常')
    result = data.get('result') or {}
    songs = result.get('songs') or []
    if not isinstance(songs, list):
        raise ValueError('歌曲列表格式无效')
    rows, errors = [], []
    for song in songs:
        if not isinstance(song, dict):
            continue
        names = [item.get('name', '') for item in song.get('artists', []) if isinstance(item, dict)]
        row = dict(id=song.get('id'), trackName=song.get('name', ''), artistNames=names,
                   artistName=' / '.join(names), duration=float(song.get('duration') or 0) / 1000)
        if not _matching(row, title, artists):
            continue
        try:
            lyric = _request_json(base + 'song/lyric?' + urlencode(
                dict(id=row['id'], lv=-1, kv=-1, tv=-1)), deadline)
            if not isinstance(lyric, dict) or lyric.get('code') != 200:
                raise ValueError('歌词接口返回异常')
            if lyric.get('nolyric'):
                continue
            text = (lyric.get('lrc') or {}).get('lyric') or ''
            # Platform credits are not sung lyrics and must not enter CTC alignment.
            row['syncedLyrics'] = _platform_synced(text, title, artists)
            row['plainLyrics'] = _platform_lines(text, title, artists)
            rows.extend(_valid_rows([row], title, artists, '网易云'))
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            errors.append(_error_message(exc))
        if len(rows) >= 3:
            break
    if not rows and errors:
        raise ValueError('歌词读取失败：' + errors[-1])
    return rows


def _qq(title, artists, deadline):
    base = 'https://c.y.qq.com/'
    data = _request_json(base + 'soso/fcgi-bin/search_for_qq_cp?' + urlencode(
        dict(w=title + ' ' + artists[-1], format='json', p=1, n=20)), deadline)
    if not isinstance(data, dict) or data.get('code') != 0:
        raise ValueError('搜索接口返回异常')
    songs = ((data.get('data') or {}).get('song') or {}).get('list') or []
    rows, errors = [], []
    for song in songs:
        names = [item.get('name', '') for item in song.get('singer', []) if isinstance(item, dict)]
        row = dict(id=song.get('songmid'), trackName=song.get('songname', ''), artistNames=names,
                   artistName=' / '.join(names), duration=song.get('interval') or 0)
        if not _matching(row, title, artists) or not row['id']:
            continue
        try:
            lyric = _request_json(base + 'lyric/fcgi-bin/fcg_query_lyric_new.fcg?' + urlencode(
                dict(songmid=row['id'], format='json', nobase64=1, g_tk=5381)), deadline)
            if not isinstance(lyric, dict) or lyric.get('retcode') != 0:
                raise ValueError('歌词接口未提供文本')
            raw_lyric = lyric.get('lyric') or ''
            row['syncedLyrics'] = _platform_synced(raw_lyric, title, artists)
            row['plainLyrics'] = _platform_lines(raw_lyric, title, artists)
            rows.extend(_valid_rows([row], title, artists, 'QQ音乐'))
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            errors.append(_error_message(exc))
        if len(rows) >= 3:
            break
    if not rows and errors:
        raise ValueError('歌词读取失败：' + errors[-1])
    return rows


def _kugou(title, artists, deadline):
    base = 'https://lyrics.kugou.com/'
    # Lyric search avoids the obsolete mobilecdn host and its invalid TLS certificate.
    data = _request_json(base + 'search?' + urlencode(
        dict(ver=1, man='yes', client='pc', keyword=title + ' ' + artists[-1])), deadline)
    if not isinstance(data, dict) or data.get('status') != 200:
        raise ValueError('搜索接口返回异常')
    rows, errors = [], []
    for item in data.get('candidates') or []:
        row = dict(id=item.get('id'), trackName=item.get('song', ''),
                   artistName=item.get('singer', ''), duration=float(item.get('duration') or 0) / 1000)
        if not _matching(row, title, artists) or not row['id'] or not item.get('accesskey'):
            continue
        try:
            # This access key is supplied by the public lyric-search response.
            lyric = _request_json(base + 'download?' + urlencode(dict(
                ver=1, client='pc', id=row['id'], accesskey=item['accesskey'], fmt='lrc', charset='utf8')), deadline)
            if not isinstance(lyric, dict) or lyric.get('status') != 200:
                raise ValueError('歌词接口返回异常')
            text = base64.b64decode(lyric.get('content') or '', validate=True).decode('utf-8-sig')
            row['syncedLyrics'] = _platform_synced(text, title, artists)
            row['plainLyrics'] = _platform_lines(text, title, artists)
            rows.extend(_valid_rows([row], title, artists, '酷狗'))
        except (HTTPError, URLError, TimeoutError, ValueError, binascii.Error) as exc:
            errors.append(_error_message(exc))
        if len(rows) >= 3:
            break
    if not rows and errors:
        raise ValueError('歌词读取失败：' + errors[-1])
    return rows


def _ovh(title, artists, deadline):
    for artist in reversed(artists):
        try:
            data = _request_json('https://api.lyrics.ovh/v1/' + quote(artist, safe='') +
                                 '/' + quote(title, safe=''), deadline)
        except HTTPError as exc:
            if exc.code == 404:
                exc.close()
                continue
            raise
        if not isinstance(data, dict):
            raise ValueError('歌词接口返回格式无效')
        rows = _valid_rows([dict(id=artist + '/' + title, trackName=title, artistName=artist,
                                plainLyrics=data.get('lyrics') or '', duration=0)],
                           title, artists, 'Lyrics.ovh')
        if rows:
            return rows
    return []


def _error_message(exc):
    if isinstance(exc, HTTPError):
        return f'HTTP {exc.code}'
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return '连接超时'
    if isinstance(exc, URLError):
        return '网络连接失败（' + str(exc.reason)[:120] + '）'
    return str(exc)[:160]


def _cache_key(title, artists, providers):
    return (_key(title), tuple(_key(artist) for artist in artists), tuple(providers))


def _cached_search(key):
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _SEARCH_CACHE.get(key)
        if not entry:
            return None
        expires, ok, value = entry
        if expires <= now:
            _SEARCH_CACHE.pop(key, None)
            return None
        if ok:
            return copy.deepcopy(value)
        raise LyricsSearchError(value)


def _store_search(key, value=None, error=None):
    with _CACHE_LOCK:
        if error is None:
            _SEARCH_CACHE[key] = (time.monotonic() + _CACHE_SUCCESS_TTL, True,
                                  copy.deepcopy(value))
        else:
            _SEARCH_CACHE[key] = (time.monotonic() + _CACHE_FAILURE_TTL, False, str(error))


def search_lyrics(title, artist, *, artist_aliases=(), providers=PROVIDERS, progress_callback=None,
                  cancel_event=None):
    title, artist = str(title).strip(), str(artist).strip()
    if not title or not artist:
        raise ValueError('搜索歌词需要歌名和歌手，可从歌曲数据表导入')
    providers = tuple(providers)
    # Test/integration callers may replace the HTTP transport.  Do not let a
    # result from one transport implementation leak into another one; the
    # marker is changed once per replacement, so caching still works within a
    # single mocked or custom transport session.
    global _CACHE_SOURCE_MARKER
    source_marker = _request_json
    if source_marker is not _CACHE_SOURCE_MARKER:
        with _CACHE_LOCK:
            if source_marker is not _CACHE_SOURCE_MARKER:
                _SEARCH_CACHE.clear()
                _CACHE_SOURCE_MARKER = source_marker
    artists = list(dict.fromkeys(name for value in (artist, *artist_aliases)
                                for name in artist_variants(value)))
    key = _cache_key(title, artists, providers)
    cached = _cached_search(key)
    if cached is not None:
        if progress_callback:
            progress_callback('已使用歌词搜索缓存')
        return cached
    deadline = time.monotonic() + 15
    handlers = {'LRCLIB': _lrclib, '网易云': _netease, 'QQ音乐': _qq,
                '酷狗': _kugou, 'Lyrics.ovh': _ovh}
    for provider in providers:
        if provider not in handlers:
            raise ValueError('未知歌词来源：' + provider)
    if cancel_event is not None and cancel_event.is_set():
        raise LyricsSearchError('搜索已取消')

    # Providers are independent services.  Run them together so one stalled
    # endpoint cannot make the user wait before a healthy endpoint is tried.
    diagnostics = {}
    results = Queue()

    def run_provider(provider):
        try:
            value = handlers[provider](title, artists, deadline)
        except Exception as exc:  # provider failures are isolated from one another
            value = exc
        results.put((provider, value))

    for provider in providers:
        if progress_callback:
            progress_callback('正在 ' + provider + ' 搜索歌词…')
        # Daemon workers ensure a slow losing endpoint cannot hold up app exit.
        threading.Thread(target=run_provider, args=(provider,),
                         name='lyrics-provider-' + provider, daemon=True).start()
    pending = len(providers)
    while pending and time.monotonic() < deadline:
        if cancel_event is not None and cancel_event.is_set():
            raise LyricsSearchError('搜索已取消')
        try:
            provider, value = results.get(timeout=max(0.01, deadline - time.monotonic()))
        except Empty:
            break
        pending -= 1
        if isinstance(value, BaseException):
            diagnostics[provider] = provider + '：' + _error_message(value)
        elif value:
            _store_search(key, value=value)
            return copy.deepcopy(value)
        else:
            diagnostics[provider] = provider + '：未找到匹配歌名和歌手的歌词'
    ordered = [diagnostics.get(provider, provider + '：搜索超时') for provider in providers]
    error = '；'.join(ordered) + '。可导入本地 LRC/TXT 歌词行。'
    _store_search(key, error=error)
    raise LyricsSearchError(error)


def candidate_text(row):
    for field in ('syncedLyrics', 'plainLyrics'):
        text = row.get(field)
        if isinstance(text, str) and text.strip():
            return text
    return ''


def candidate_rank(row, duration=0):
    """Version duration matters more than platform timestamps, which we discard."""
    try:
        value = float(row.get('duration') or 0)
    except (TypeError, ValueError):
        value = 0
    difference = abs(value - duration) if value > 0 and duration > 0 else float('inf')
    return difference, not bool(row.get('syncedLyrics'))
