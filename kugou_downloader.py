"""Small, resumable downloader used by the automatic karaoke pipeline.

The downloader accepts either a direct media URL or a Kugou MV page.  Kugou
changes its page payload periodically, so page parsing is deliberately kept
isolated from the rest of the pipeline and fails with an actionable message
when no playable URL can be found.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
from pathlib import Path
import re
from typing import Callable, Optional
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
QUALITY_ORDER = ("fhd", "hd", "qhd", "sd", "ld")
VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".flv", ".webm", ".ts"}


class DownloadError(RuntimeError):
    """Raised when a page cannot be resolved or a download is incomplete."""


@dataclass(frozen=True)
class KugouVideo:
    source_url: str
    media_url: str
    title: str = ""
    quality: str = ""
    duration_ms: Optional[int] = None
    size: Optional[int] = None


def _is_media_url(value: str) -> bool:
    parsed = urlparse(value)
    suffix = Path(parsed.path).suffix.lower()
    if suffix in {".html", ".htm", ".php", ".asp", ".aspx"}:
        return False
    return parsed.scheme in ("http", "https") and (
        suffix in VIDEO_SUFFIXES
        or any(token in parsed.path.lower() for token in ("mv", "video", "playurl"))
    )


def _unescape(value: str) -> str:
    value = html.unescape(value)
    value = re.sub(r"\\+\/", "/", value).replace("\\u0026", "&")
    return value.replace("\\u003a", ":").replace("\\u003f", "?")


def _candidate_urls(text: str) -> list[str]:
    candidates: list[str] = []
    # Page payloads commonly contain JSON escaped slashes (and occasionally
    # escaped unicode punctuation). Normalize once before scanning the body so
    # URLs are not hidden behind the page's serialization format.
    normalized = _unescape(text)
    for match in re.finditer(r"https?://[^\"'<>\\\s]+", normalized, re.I):
        candidate = _unescape(match.group(0)).rstrip("\\,;)")
        if _is_media_url(candidate):
            candidates.append(candidate)
    # Some responses store the URL as a JSON string with escaped quotes.
    for match in re.finditer(r"[\"']?(?:playurl|play_url|video_url|mvurl|url)[\"']?\s*[:=]\s*[\"']([^\"']+)", normalized, re.I):
        candidate = _unescape(match.group(1))
        if _is_media_url(candidate):
            candidates.append(candidate)
    return list(dict.fromkeys(candidates))


def parse_kugou_page(source_url: str, *, timeout: float = 30.0) -> KugouVideo:
    """Resolve a direct video URL or a Kugou MV page into a media URL."""
    source_url = str(source_url).strip()
    if not source_url:
        raise DownloadError("酷狗 MV 地址为空")
    if _is_media_url(source_url):
        return KugouVideo(source_url, source_url, quality="direct")
    if "kugou.com" not in urlparse(source_url).netloc.lower():
        raise DownloadError("请输入酷狗 MV 页面地址或可直接下载的视频地址")
    request = Request(source_url, headers={"User-Agent": USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9"})
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
            charset = response.headers.get_content_charset() or "utf-8"
    except Exception as exc:  # pragma: no cover - network dependent
        raise DownloadError(f"读取酷狗 MV 页面失败：{exc}") from exc
    text = raw.decode(charset, errors="replace")
    candidates = _candidate_urls(text)
    if not candidates:
        raise DownloadError("酷狗页面未找到可下载的 MV 地址；请检查页面登录状态或改用直接视频地址")
    # Prefer the highest quality marker when the page exposes one.
    def rank(url: str) -> tuple[int, int]:
        lower = url.lower()
        quality = next((QUALITY_ORDER.index(q) for q in QUALITY_ORDER if q in lower), len(QUALITY_ORDER))
        return quality, -len(url)
    media_url = sorted(candidates, key=rank)[0]
    title = ""
    title_match = re.search(r"<title[^>]*>(.*?)</title>", text, re.I | re.S)
    if title_match:
        title = re.sub(r"\s+", " ", html.unescape(title_match.group(1))).strip()
    quality = next((q for q in QUALITY_ORDER if q in media_url.lower()), "")
    duration_ms = None
    duration_match = re.search(r"(?:duration|duration_ms)\D{0,8}(\d{3,})", text, re.I)
    if duration_match:
        duration_ms = int(duration_match.group(1))
    return KugouVideo(source_url, media_url, title=title, quality=quality, duration_ms=duration_ms)


def download_file(
    media_url: str,
    target: Path,
    *,
    progress_callback: Optional[Callable[[int, Optional[int]], None]] = None,
    timeout: float = 60.0,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download a media URL atomically, resuming an existing ``.part`` file."""
    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    existing = partial.stat().st_size if partial.is_file() else 0
    headers = {"User-Agent": USER_AGENT}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = Request(media_url, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", None)
            if existing and status != 206:
                existing = 0
                partial.unlink(missing_ok=True)
            total_header = response.headers.get("Content-Range") or response.headers.get("Content-Length")
            total = None
            if total_header:
                match = re.search(r"(?:/|^)(\d+)$", total_header)
                total = int(match.group(1)) if match else None
            mode = "ab" if existing else "wb"
            completed = existing
            with partial.open(mode) as stream:
                while True:
                    block = response.read(chunk_size)
                    if not block:
                        break
                    stream.write(block)
                    completed += len(block)
                    if progress_callback:
                        progress_callback(completed, total)
    except Exception as exc:  # pragma: no cover - network dependent
        raise DownloadError(f"下载 MV 失败：{exc}") from exc
    if not partial.is_file() or partial.stat().st_size <= 0:
        raise DownloadError("下载结果为空")
    if total is not None and completed != total:
        raise DownloadError(f"下载不完整：收到 {completed} 字节，预期 {total} 字节")
    partial.replace(target)
    return target


def resolve_and_download(
    source_url: str,
    target: Path,
    *,
    progress_callback: Optional[Callable[[int, Optional[int]], None]] = None,
) -> KugouVideo:
    source = parse_kugou_page(source_url)
    download_file(source.media_url, target, progress_callback=progress_callback)
    return source


def _search_key(value):
    return ''.join(c for c in str(value).casefold() if c.isalnum())


def _pinyin_artist_key(value):
    """Normalize Chinese singer names to the same key as Latin pinyin.

    Imported song tables often contain ``Sun Nan`` while Kugou returns
    ``孙楠``.  Comparing only the literal strings made valid MV rows look like
    a search miss.  This key is deliberately limited to Chinese characters
    and uses the bundled character pinyin table; Latin names continue through
    the ordinary normalization path.
    """
    try:
        import gzip
        import json
        from pathlib import Path
        import song_catalog
        table = song_catalog._PINYIN_TABLE
        if table is None:
            with gzip.open(Path(song_catalog.__file__).with_name('chinese_pinyin.json.gz'),
                           'rt', encoding='utf-8') as stream:
                table = json.load(stream)
            song_catalog._PINYIN_TABLE = table
        if not table:
            return ''
        han = re.findall(r'[\u3400-\u9fff]', str(value))
        if not han:
            return ''
        return ''.join(re.sub(r'\d+$', '', str(table.get(char, ''))) for char in han).casefold()
    except Exception:
        return ''


def _artist_keys(value):
    """Literal and pinyin keys for each singer in a collaboration string."""
    result = set()
    for part in re.split(r'[,，、/&|]+', str(value or '')):
        key = _search_key(part)
        if key:
            result.add(key)
        pinyin = _pinyin_artist_key(part)
        if pinyin:
            result.add(pinyin)
    return result


def resolve_kugou_artist(title: str, artist: str, *, artist_aliases=(), timeout=15.0):
    """Return Kugou's Chinese singer spelling for a pinyin catalog value.

    Confirm both the title and singer pronunciation. Return only the matching
    singer, not other artists appearing in a collaboration result.
    """
    if re.search(r'[\u3400-\u9fff]', str(artist)):
        return str(artist).strip()
    wanted = {_search_key(artist)} - {''}
    if not wanted:
        return str(artist).strip()
    matches = set()
    for endpoint in ('search/mv', 'search/song'):
        query = urlencode({'format': 'json', 'keyword': f'{_base_title(title)} {artist}',
                           'page': 1, 'pagesize': 30})
        request = Request('https://mobileservice.kugou.com/api/v3/' + endpoint + '?' + query,
                          headers={'User-Agent': USER_AGENT})
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode('utf-8', errors='replace'))
        except Exception:
            continue
        for row in ((payload.get('data') or {}).get('info') or []):
            if not isinstance(row, dict):
                continue
            row_title = str(row.get('songname_original') or row.get('filename') or row.get('songname') or '')
            row_artist = str(row.get('singername') or '').strip()
            if _search_key(_base_title(row_title)) != _search_key(_base_title(title)):
                continue
            parts = [part.strip() for part in re.split(r'[,，、/&|]+', row_artist) if part.strip()]
            matches.update(part for part in parts if wanted.intersection(_artist_keys(part))
                           and re.search(r'[\u3400-\u9fff]', part))
    return next(iter(matches)) if len(matches) == 1 else str(artist).strip()


def _base_title(value):
    return re.split(r'[（(]', str(value), maxsplit=1)[0].strip()


def _duration_seconds(value):
    try:
        result = float(value or 0)
        return result if 0 < result < 86400 else 0.0
    except (ValueError, TypeError):
        return 0.0


def _version_tags(value):
    text = str(value).casefold()
    return {name for name, tokens in {
        'live': ('live', '演唱会', '现场'), 'remix': ('remix', 'dj', '混音'),
        'cantonese': ('粤语',), 'mandarin': ('国语', '普通话'),
        'instrumental': ('伴奏', '纯音乐'), 'clip': ('片段', '剪辑', '试听'),
    }.items() if any(token in text for token in tokens)}


def _looks_like_karaoke(value):
    """Return true for provider labels that indicate burned karaoke lyrics."""
    text = re.sub(r'[\s_\-]+', '', str(value or '').casefold())
    text = re.sub(r'(?:无|無|不带|不帶|没有)(?:卡拉ok|karaoke|ktv|歌词|歌詞|字幕)(?:字幕)?(?:版)?', '', text)
    return any(token in text for token in (
        'karaoke', 'ktv', '卡拉ok', '伴奏', '纯伴奏', '字幕版', '歌词版',
        '歌词字幕', '字幕mv',
    ))


def search_mv_candidates(title: str, artist: str, *, artist_aliases=(),
                         source_duration=0.0, version_title='', timeout=30.0,
                         limit=8, pages=2, cancel_event=None):
    """Collect distinct matching MVs, rank by version and source duration.

    Search durations belong to song records, not necessarily the MV. They
    only determine trial order; downloaded media is probed before acceptance.
    """
    if not str(title).strip() or not str(artist).strip():
        raise DownloadError('自动搜索 MV 需要歌名和歌手')
    artists = list(dict.fromkeys([artist] + [str(a).strip() for a in artist_aliases if str(a).strip()]))
    wanted_artists = {_search_key(a) for a in artists}
    wanted_title = _search_key(_base_title(title))
    wanted_tags = _version_tags(version_title or title)
    candidates, errors = [], []
    for query_artist in artists[:4]:
        for page in range(1, max(1, min(3, pages)) + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadError('用户已停止 MV 搜索')
            query = urlencode({'format': 'json', 'keyword': f'{_base_title(title)} {query_artist}',
                               'page': page, 'pagesize': 30})
            request = Request('https://mobileservice.kugou.com/api/v3/search/song?' + query,
                              headers={'User-Agent': USER_AGENT})
            try:
                with urlopen(request, timeout=timeout) as response:
                    payload = json.loads(response.read().decode('utf-8', errors='replace'))
                rows = ((payload.get('data') or {}).get('info') or [])
            except Exception as exc:
                errors.append(str(exc))
                continue
            expanded = []
            for row in rows:
                if isinstance(row, dict):
                    expanded.append(row)
                    expanded.extend(item for item in (row.get('group') or []) if isinstance(item, dict))
            for row in expanded:
                if not isinstance(row, dict) or not row.get('mvhash'):
                    continue
                row_title = str(row.get('songname_original') or row.get('songname') or '')
                row_artist = str(row.get('singername') or '')
                if _looks_like_karaoke(row_title + ' ' + str(row.get('songname') or '')):
                    continue
                names = _artist_keys(row_artist)
                if _search_key(_base_title(row_title)) != wanted_title or not wanted_artists.intersection(names):
                    continue
                seconds = _duration_seconds(row.get('duration'))
                tags = _version_tags(row_title + ' ' + str(row.get('songname') or ''))
                version_cost = len(tags.symmetric_difference(wanted_tags))
                duration_cost = abs(seconds - source_duration) if seconds and source_duration else (86400 if not seconds else 0)
                candidates.append((version_cost, duration_cost, dict(row)))
    candidates.sort(key=lambda item: (item[0], item[1]))
    unique = {}
    for _, _, row in candidates:
        unique.setdefault(str(row['mvhash']).casefold(), row)
    # The song search endpoint often exposes only one MV hash (and may return
    # a short or DJ edit).  The dedicated MV endpoint contains the canonical
    # upload and other versions, so collect it when no candidate is usable or
    # every candidate is materially different from the source video.  A query
    # without source duration must remain a single search pass; this matters
    # for callers which provide a single response and do not need duration
    # ranking.
    candidate_durations = [
        _duration_seconds(row.get('duration')) for row in unique.values()
    ]
    needs_canonical = not unique or (
        bool(source_duration) and all(
            not duration or abs(duration - source_duration) > 5.0
            for duration in candidate_durations
        )
    )
    if needs_canonical:
        for query_artist in artists[:4]:
            for page in range(1, max(1, min(3, pages)) + 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise DownloadError('用户已停止 MV 搜索')
                query = urlencode({'format': 'json', 'keyword': f'{_base_title(title)} {query_artist}',
                                   'page': page, 'pagesize': 30})
                request = Request('https://mobileservice.kugou.com/api/v3/search/mv?' + query,
                                  headers={'User-Agent': USER_AGENT})
                try:
                    with urlopen(request, timeout=timeout) as response:
                        payload = json.loads(response.read().decode('utf-8', errors='replace'))
                    rows = ((payload.get('data') or {}).get('info') or [])
                except Exception as exc:
                    errors.append(str(exc))
                    continue
                for mv in rows:
                    if not isinstance(mv, dict):
                        continue
                    mvhash = mv.get('mvhash') or mv.get('hash')
                    row_title = str(mv.get('songname_original') or mv.get('filename') or mv.get('songname') or '')
                    row_artist = str(mv.get('singername') or '')
                    if _looks_like_karaoke(row_title + ' ' + str(mv.get('songname') or '')):
                        continue
                    if not mvhash or _search_key(_base_title(row_title)) != wanted_title:
                        continue
                    names = _artist_keys(row_artist)
                    if not wanted_artists.intersection(names):
                        continue
                    seconds = _duration_seconds(mv.get('duration'))
                    tags = _version_tags(row_title)
                    row = dict(mv, mvhash=str(mvhash), songname_original=row_title,
                               songname=row_title, singername=row_artist)
                    candidates.append((len(tags.symmetric_difference(wanted_tags)),
                                       abs(seconds-source_duration) if seconds and source_duration else 86400,
                                       row))
        candidates.sort(key=lambda item: (item[0], item[1]))
        unique = {}
        for _, _, row in candidates:
            unique.setdefault(str(row['mvhash']).casefold(), row)
    if not unique:
        detail = '；接口错误：' + errors[-1] if errors else ''
        raise DownloadError(f'酷狗没有找到同名同歌手 MV：{title} - {artist}' + detail)
    return list(unique.values())[:max(1, min(12, limit))]


def resolve_mv_candidate(song, *, timeout=30.0):
    """Resolve one candidate lazily so failed details do not hide later MVs."""
    title = str(song.get('songname_original') or song.get('songname') or '')
    artist = str(song.get('singername') or '')
    mvhash = str(song['mvhash'])
    detail_url = 'https://mobileservice.kugou.com/api/v3/mv/detail?' + urlencode({'mvhash': mvhash})
    request = Request(detail_url, headers={'User-Agent': USER_AGENT, 'Accept-Language': 'zh-CN,zh;q=0.9'})
    try:
        with urlopen(request, timeout=timeout) as response:
            detail = json.loads(response.read().decode(response.headers.get_content_charset() or 'utf-8', errors='replace'))
    except Exception as exc:
        raise DownloadError(f'酷狗 MV 详情获取失败：{exc}') from exc
    info = ((detail.get('data') or {}).get('info') or {}) if isinstance(detail, dict) else {}
    media = info.get('mvdata') or {}
    if not media:
        # The mobile endpoint uses a separate detail shape on some regions.
        legacy_url = 'https://m.kugou.com/app/i/mv.php?cmd=100&' + urlencode({'hash': mvhash})
        try:
            with urlopen(Request(legacy_url, headers={'User-Agent': USER_AGENT}), timeout=timeout) as response:
                legacy = json.loads(response.read().decode(response.headers.get_content_charset() or 'utf-8', errors='replace'))
            media = (legacy.get('mvdata') or {}) if isinstance(legacy, dict) else {}
        except Exception as exc:
            raise DownloadError(f'酷狗 MV 播放地址获取失败：{exc}') from exc
    selected = None
    for quality in QUALITY_ORDER:
        item = media.get(quality) or {}
        selected = item.get('downurl') or next(iter(item.get('backupdownurl') or ()), None)
        if selected:
            return KugouVideo(detail_url, _unescape(selected), title=row_title if (row_title := str(song.get('songname_original') or '')) else title,
                              quality=quality, duration_ms=int(_duration_seconds(song.get('duration')) * 1000) or None)
    raise DownloadError(f'酷狗 MV 没有可下载地址：{title} - {artist}')


def search_mv(title: str, artist: str, *, artist_aliases=(), timeout=30.0) -> KugouVideo:
    candidate = search_mv_candidates(title, artist, artist_aliases=artist_aliases,
                                     timeout=timeout, limit=1, pages=1)[0]
    return resolve_mv_candidate(candidate, timeout=timeout)


def search_and_download(title: str, artist: str, target: Path, *, artist_aliases=(),
                        progress_callback: Optional[Callable[[int, Optional[int]], None]] = None) -> KugouVideo:
    """Search Kugou by a song row and download its highest quality MV."""
    source = search_mv(title, artist, artist_aliases=artist_aliases)
    download_file(source.media_url, target, progress_callback=progress_callback)
    return source

