"""Read song identities and numeric popularity from the HVIDEO import sheet."""
from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
import gzip
import json
import os
import re
import unicodedata
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

_NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
       'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
_ALIASES = {
    'song_no': ('song_no', 'song number', '编号', '歌曲编号', 'id'),
    'song_name': ('song_name', 'song name', '歌名', '歌曲名', 'title'),
    'singer_name': ('singer_name', 'singer', 'artist', '歌手', '演唱者'),
    'click_time': ('click_time', '点播次数', '点播量', '点播率'),
    # Optional column. Values are comma/、 separated and are used only for
    # lyric-provider matching; singer_name remains the display name.
    'singer_aliases': ('singer_aliases', 'singer aliases', 'artist aliases', '歌手别名', '歌手匹配名', '匹配歌手'),
}
# Curated provider spellings for the current Indonesian catalog.  These are
# database defaults; an imported ``singer_aliases`` column can add or replace
# them for future rows without changing the displayed singer_name.
_DEFAULT_SINGER_ALIASES = {
    'andmesh kamaleng': ('Andmesh',),
    'ran for your life': ('RAN',),
    'bunga citra lestari': ('BCL',),
    'gigi band': ('GIGI',),
    'peterpan': ('NOAH',),
}

# Compact song identities, aliases and click counts from the supplied top
# catalog. A new cache namespace prevents legacy full-catalog imports from
# overriding this replacement on existing installations; old files are kept.
_BUNDLED_CATALOG = Path(__file__).with_name('data') / 'song_catalog.json.gz'
_USER_CATALOG = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'Hvideo-H265' / 'song_catalog-top40000-20261020.json.gz'
_CATALOG_CACHE = {}
_DEFAULT_ROWS = None
_PINYIN_TABLE = None
_PINYIN_ARTIST_ALIASES = None
_ARTIST_DISPLAY_MAP = None

_ARTIST_DISPLAY_MAP_PATH = Path(__file__).with_name('data') / 'artist_chinese_names.json'

def _clean(value):
    return ' '.join(str(value or '').replace('\ufeff', '').split()).strip()

def clean_song_name(value):
    """Strip catalog footnote digits, retaining ordinary title numbers."""
    return _clean(str(value or '').translate(str.maketrans('', '', '⁰¹²³⁴⁵⁶⁷⁸⁹')))

def display_song_name(value):
    """Return the catalog title without a parenthesized release/version tag."""
    title = clean_song_name(value)
    return re.split(r'\s*[（(]', title, maxsplit=1)[0].strip() or title

def _key(value):
    return re.sub(r'[^a-z0-9\u4e00-\u9fff]+', '_', _clean(value).lower()).strip('_')


def _artist_key(value):
    """Normalize an artist spelling for the curated display-name map."""
    return re.sub(r'[^a-z0-9\u4e00-\u9fff]+', '', unicodedata.normalize('NFKC', _clean(value)).casefold())


def _load_artist_display_map():
    global _ARTIST_DISPLAY_MAP
    if _ARTIST_DISPLAY_MAP is not None:
        return _ARTIST_DISPLAY_MAP
    try:
        with _ARTIST_DISPLAY_MAP_PATH.open('r', encoding='utf-8') as stream:
            data = json.load(stream)
    except (OSError, ValueError, TypeError):
        data = {}
    _ARTIST_DISPLAY_MAP = {
        _artist_key(key): _clean(value)
        for key, value in data.items()
        if _artist_key(key) and _clean(value)
    }
    return _ARTIST_DISPLAY_MAP


def _han_display(value):
    """Return only a trustworthy Chinese part of a mixed artist spelling."""
    text = _clean(value)
    runs = re.findall(r'[\u3400-\u9fff]+', text)
    if not runs:
        return ''
    if sum(len(run) for run in runs) == 1 and re.search(r'[([{（【][^()\[\]{}（）【】]*[\u3400-\u9fff][^()\[\]{}（）【】]*[)\]}）】]', text):
        # ``Lisa(泰)`` uses the Han character as a market/language marker.
        return re.sub(r'\s*[([{（【][^()\[\]{}（）【】]*[\u3400-\u9fff][^()\[\]{}（）【】]*[)\]}）】]', '', text).strip()
    return ''.join(runs)


def normalize_display_singer(value):
    """Return the single singer spelling shown by the UI and written to ASS.

    The catalog may retain Latin spellings and provider aliases, but display
    output must never combine pinyin with a Chinese name. Curated mappings are
    preferred; mixed spellings fall back to their Chinese name part, while
    unverified foreign names remain unchanged rather than being guessed.
    """
    text = _clean(value)
    if not text:
        return ''
    mapped = _load_artist_display_map().get(_artist_key(text))
    if mapped:
        han = _han_display(mapped)
        return han or mapped
    han = _han_display(text)
    if han:
        return han
    return text

def _columns(values):
    normalized = {_key(value): index for index, value in enumerate(values)}
    result = {}
    for field, aliases in _ALIASES.items():
        for alias in aliases:
            if _key(alias) in normalized:
                result[field] = normalized[_key(alias)]
                break
    for number in range(1, 13):
        name = f'singer_name{number}'
        if name in normalized:
            result[name] = normalized[name]
    missing = [field for field in ('song_no', 'song_name', 'singer_name') if field not in result]
    if missing:
        raise ValueError('数据表缺少列：' + '、'.join(missing))
    return result

def _split_singers(value):
    """Split primary/alternate artist names without losing matching data."""
    return [item.strip() for item in re.split(r'[,，、;；/\\|]+', _clean(value)) if item.strip()]


def _split_singer(value):
    return (_split_singers(value) or [''])[0]

def _click_count(value):
    if value is None or not str(value).strip():
        return None
    try:
        number = Decimal(str(value).strip().replace(',', '').replace('，', ''))
        if not number.is_finite() or number < 0 or number != number.to_integral_value():
            raise ValueError
        return int(number)
    except (InvalidOperation, ValueError):
        raise ValueError('点播次数必须为非负整数：' + str(value)) from None


def _sort_by_clicks(rows):
    # Stable ties retain worksheet order; missing values follow real zeroes.
    return sorted(rows, key=lambda row: row.get('click_time', -1), reverse=True)


def _rows(values):
    values = iter(values)
    header = next(values, None)
    if not header:
        raise ValueError('数据表没有数据')
    columns = _columns(header)
    result = []
    for row in values:
        row = list(row) + [''] * max(0, len(header) - len(row))
        song_no = _clean(row[columns['song_no']])
        song_name = clean_song_name(row[columns['song_name']])
        singers = _split_singers(row[columns['singer_name']])
        raw_singer = singers[0] if singers else ''
        singer = normalize_display_singer(raw_singer)
        aliases = singers[1:]
        if raw_singer and raw_singer.casefold() != singer.casefold():
            aliases.insert(0, raw_singer)
        for name, index in columns.items():
            if re.fullmatch(r'singer_name\d+', name):
                aliases.extend(_split_singers(row[index]))
        if 'singer_aliases' in columns:
            aliases.extend(_split_singers(row[columns['singer_aliases']]))
        aliases.extend(_DEFAULT_SINGER_ALIASES.get(raw_singer.casefold(), ()))
        aliases = list(dict.fromkeys(alias for alias in aliases if alias.casefold() != singer.casefold()))
        if song_no and song_name:
            item = {'song_no': song_no, 'song_name': song_name, 'singer_name': singer}
            if aliases:
                item['singer_aliases'] = aliases
            if 'click_time' in columns:
                clicks = _click_count(row[columns['click_time']])
                if clicks is not None:
                    item['click_time'] = clicks
            result.append(item)
    if not result:
        raise ValueError('数据表没有有效歌曲记录')
    return _sort_by_clicks(result)

def read_xlsx(path):
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        shared = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            with archive.open('xl/sharedStrings.xml') as stream:
                context = ET.iterparse(stream, events=('start', 'end'))
                _, root = next(context)
                for event, elem in context:
                    if event == 'end' and elem.tag == '{%s}si' % _NS['m']:
                        shared.append(''.join(item.text or '' for item in elem.iter('{%s}t' % _NS['m'])))
                        root.clear()
        workbook = ET.fromstring(archive.read('xl/workbook.xml'))
        relationships = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        relmap = {item.attrib['Id']: item.attrib['Target'] for item in relationships}
        sheets = workbook.findall('m:sheets/m:sheet', _NS)
        if not sheets:
            raise ValueError('XLSX 没有工作表')
        errors = []
        for sheet in sheets:
            try:
                target = relmap[sheet.attrib['{%s}id' % _NS['r']]].lstrip('/')
                target = target if target.startswith('xl/') else 'xl/' + target.lstrip('/')
                def sheet_values():
                    with archive.open(target) as stream:
                        context = ET.iterparse(stream, events=('start', 'end'))
                        _, root = next(context)
                        for event, row in context:
                            if event != 'end' or row.tag != '{%s}row' % _NS['m']:
                                continue
                            current = {}
                            for cell in row.findall('m:c', _NS):
                                match = re.match(r'([A-Z]+)', cell.attrib.get('r', ''))
                                if not match: continue
                                col = 0
                                for char in match.group(1): col = col * 26 + ord(char) - 64
                                col -= 1
                                value = cell.find('m:v', _NS)
                                text = '' if value is None else value.text or ''
                                if cell.attrib.get('t') == 's' and text: text = shared[int(text)]
                                elif cell.attrib.get('t') == 'inlineStr':
                                    text = ''.join(item.text or '' for item in cell.iter('{%s}t' % _NS['m']))
                                current[col] = text
                            yield [current.get(index, '') for index in range(max(current, default=-1) + 1)]
                            row.clear()
                            root.clear()
                return _rows(sheet_values())
            except (KeyError, ValueError, ET.ParseError) as exc:
                errors.append(str(exc))
        raise ValueError('XLSX 中没有可识别的歌曲数据表：' + '；'.join(errors[-3:]))

def read_csv(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.reader(stream))
    return _rows(rows)

def _load_json_catalog(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        rows = json.load(stream)
    if not isinstance(rows, list):
        raise ValueError('歌曲总库缓存格式无效')
    return _rows([['song_no', 'song_name', 'singer_name', 'singer_aliases', 'click_time']] + [
        [item.get('song_no', ''), item.get('song_name', ''), item.get('singer_name', ''),
         ','.join(item.get('singer_aliases', []) if isinstance(item.get('singer_aliases', []), list)
                  else _split_singers(item.get('singer_aliases', ''))), item.get('click_time')]
        for item in rows if isinstance(item, dict)
    ])


def _load_default_catalog():
    global _DEFAULT_ROWS
    if _DEFAULT_ROWS is not None:
        return _DEFAULT_ROWS
    candidate = _USER_CATALOG if _USER_CATALOG.is_file() else _BUNDLED_CATALOG
    if not candidate.is_file():
        raise ValueError('未找到内置歌曲总库，请先选择一次 Excel 数据表并执行“更新总库”')
    _DEFAULT_ROWS = _load_json_catalog(candidate)
    return _DEFAULT_ROWS


def catalog_paths():
    """Return the bundled and writable user catalog locations for the GUI."""
    return _BUNDLED_CATALOG, _USER_CATALOG


def update_catalog(path):
    """Merge an Excel/CSV sheet into the writable local catalog by song_no."""
    source_rows = read_catalog(path)
    current = list(_load_default_catalog())
    by_number = {row['song_no']: index for index, row in enumerate(current)}
    added = changed = 0
    for row in source_rows:
        index = by_number.get(row['song_no'])
        if index is None:
            by_number[row['song_no']] = len(current)
            current.append(row)
            added += 1
        else:
            # An older three-column update must not erase aliases already
            # saved in the total catalog. Explicit aliases add to that list.
            merged = dict(row)
            if 'click_time' not in merged and 'click_time' in current[index]:
                merged['click_time'] = current[index]['click_time']
            names = list(dict.fromkeys(singer_names(current[index])[1:] + singer_names(row)[1:]))
            names = [name for name in names if name.casefold() != row['singer_name'].casefold()]
            if names:
                merged['singer_aliases'] = names
            if current[index] != merged:
                current[index] = merged
                changed += 1
    current = _sort_by_clicks(current)
    _USER_CATALOG.parent.mkdir(parents=True, exist_ok=True)
    temporary = _USER_CATALOG.with_suffix('.tmp')
    with gzip.open(temporary, 'wt', encoding='utf-8', newline='') as stream:
        json.dump(current, stream, ensure_ascii=False, separators=(',', ':'))
    temporary.replace(_USER_CATALOG)
    global _DEFAULT_ROWS
    _DEFAULT_ROWS = current
    return {'total': len(current), 'added': added, 'changed': changed,
            'source': str(path), 'cache': str(_USER_CATALOG)}


def read_catalog(path=None):
    if path is None or not str(path).strip():
        return _load_default_catalog()
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError('数据表不存在：' + str(path))
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _CATALOG_CACHE.get(key)
    if cached is not None:
        return cached
    if path.suffix.lower() == '.csv': rows = read_csv(path)
    elif path.suffix.lower() in ('.xlsx', '.xlsm'): rows = read_xlsx(path)
    else: raise ValueError('数据表必须为 .xlsx、.xlsm 或 .csv')
    _CATALOG_CACHE[key] = rows
    return rows

def _norm(value):
    return re.sub(r'[^a-z0-9\u4e00-\u9fff]+', '', _clean(value).lower())


def singer_names(row):
    """Return display singer followed by all database matching aliases."""
    values = [row.get('singer_name', '')]
    aliases = row.get('singer_aliases', [])
    if isinstance(aliases, str):
        aliases = _split_singers(aliases)
    values.extend(aliases if isinstance(aliases, (list, tuple)) else [])
    return list(dict.fromkeys(value for value in values if _clean(value)))


def pinyin_artist_aliases(value, rows=None):
    """Resolve a Latin pinyin singer name to Chinese catalog spellings.

    The provider APIs generally index Chinese artist names.  Catalog rows may
    contain values such as ``lin jun jie`` while the matching provider row is
    ``林俊杰``; return only the Chinese name so the strict provider matcher can
    accept it without weakening title/artist filtering.
    """
    text = _clean(value)
    if not text:
        return []
    target = re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKC', text).casefold())
    global _PINYIN_TABLE, _PINYIN_ARTIST_ALIASES
    cached = rows is None
    if _PINYIN_ARTIST_ALIASES is None or not cached:
        if _PINYIN_TABLE is None:
            table_path = Path(__file__).with_name('chinese_pinyin.json.gz')
            try:
                with gzip.open(table_path, 'rt', encoding='utf-8') as stream:
                    _PINYIN_TABLE = json.load(stream)
            except (OSError, ValueError, TypeError):
                _PINYIN_TABLE = {}
        aliases = {}
        source_rows = rows if rows is not None else read_catalog()
        for row in source_rows:
            for name in singer_names(row):
                han_runs = re.findall(r'[\u3400-\u9fff]+', name)
                for han in han_runs:
                    key = ''.join(re.sub(r'\d+$', '', str(_PINYIN_TABLE.get(char, char)))
                                  for char in han).casefold()
                    key = re.sub(r'[^a-z0-9]', '', key)
                    if key:
                        aliases.setdefault(key, han)
        if cached:
            _PINYIN_ARTIST_ALIASES = aliases
    alias = ( _PINYIN_ARTIST_ALIASES if cached else aliases).get(target) if target else None
    if alias:
        return [alias]
    # A common catalog spelling is ``JJ Lin 林俊杰``.  Preserve the exact Han
    # run as a provider alias even though the display field mixes Latin and Han.
    return list(dict.fromkeys(re.findall(r'[\u3400-\u9fff]+', text)))

def match_song(rows, filename, index=None):
    stem = Path(filename).stem
    # Imported MV files commonly use the catalog code as ``YN10063``.  The
    # old numeric-only check missed this prefix, so automatic title/artist
    # lookup (and consequently automatic lyric search) never started.
    stem_key = stem.casefold()
    for row in rows:
        code = _clean(row.get('song_no', ''))
        if code and re.match(r'^' + re.escape(code.casefold()) + r'(?:$|[ _.-])', stem_key):
            return row
    leading = re.match(r'\s*(\d+)', stem)
    if leading:
        number = int(leading.group(1))
        for row in rows:
            if row['song_no'].isdigit() and int(row['song_no']) == number:
                return row
        if 1 <= number <= len(rows) and rows[number - 1]['song_no'].upper().startswith('YN'):
            return rows[number - 1]
    yn_number = re.match(r'\s*yn(\d+)', stem, re.I)
    if yn_number:
        number = int(yn_number.group(1))
        for row in rows:
            code = _clean(row.get('song_no', ''))
            if code.casefold() == f'yn{number}'.casefold():
                return row
            if code.isdigit() and int(code) == number:
                return row
    for row in rows:
        if len(row['song_no']) >= 5 and row['song_no'].lower() in stem.lower(): return row
    normalized = _norm(stem)
    candidates = []
    for row in rows:
        song_title = re.split(r'[（(]', row['song_name'], maxsplit=1)[0]
        title_match = _norm(song_title) and _norm(song_title) in normalized
        singer_match = not row['singer_name'] or any(_norm(name) in normalized for name in singer_names(row))
        if title_match and singer_match:
            candidates.append(row)
    if not candidates:
        # The catalog can contain localized/English singer aliases while the
        # downloaded filename uses a short stage name. A unique title is safe.
        candidates = [row for row in rows if _norm(re.split(r'[（(]', row['song_name'], maxsplit=1)[0]) in normalized]
    if len(candidates) > 1:
        # Prefer the longest title match; e.g. "Dan" must not beat
        # "Pandangan Pertama" merely because it is a substring.
        candidates.sort(key=lambda row: len(_norm(re.split(r'[（(]', row['song_name'], maxsplit=1)[0])), reverse=True)
        if len(candidates) > 1 and len(_norm(re.split(r'[（(]', candidates[0]['song_name'], maxsplit=1)[0])) == len(_norm(re.split(r'[（(]', candidates[1]['song_name'], maxsplit=1)[0])):
            candidates = []
    if len(candidates) == 1: return candidates[0]
    if index is not None and 0 <= index < len(rows): return rows[index]
    return None

def rename_mv_files(folder, sheet, *, apply=False):
    folder = Path(folder).resolve()
    rows = read_catalog(sheet)
    files = sorted((path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in ('.mp4', '.mkv', '.mov', '.m4v', '.ts')), key=lambda p: p.name.lower())
    jobs, used = [], set()
    for index, source in enumerate(files):
        row = match_song(rows, source.name, index)
        if row is None: raise ValueError('无法匹配文件：' + source.name)
        target = folder / (row['song_no'] + source.suffix.lower())
        if target in used or (target.exists() and target != source): raise ValueError('目标文件名冲突：' + str(target))
        used.add(target); jobs.append((source, target, row))
    if apply:
        temporary = []
        for index, (source, target, _) in enumerate(jobs):
            temp = folder / ('.rename-song-' + str(index) + source.suffix.lower())
            source.rename(temp); temporary.append((temp, target))
        for temp, target in temporary: temp.rename(target)
    return jobs
