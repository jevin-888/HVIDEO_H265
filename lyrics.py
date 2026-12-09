"""Qwen worker contract, editable lyric projects and lossless two-track MKV."""
from dataclasses import dataclass, field, asdict, replace
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unicodedata
from lyrics_log import LyricsTaskLog, logged_operation
from lyrics_reference import clean_reference_lines
from firered_lyrics import ASR_MODELS, FIRERED_FILES, FIRERED_PUNC_FILES
from video_restoration import ProcessGroup, RestorationCancelled
from lyrics_languages import (QWEN_LANGUAGE_CODES,
                              QWEN_LANGUAGE_NAMES, MMS_LANGUAGE_ADAPTERS, alignment_backend,
                              subtitle_language_code)
from accompaniment import stable_audio_filter
from song_catalog import normalize_display_singer

SCHEMA = 1
_sidecar_launch_lock = threading.RLock()


def _sidecar_environment():
    """Keep the standalone runtime independent of PyInstaller's loader."""
    environment = os.environ.copy()
    for name in tuple(environment):
        if name.upper() in ('PYTHONHOME', 'PYTHONPATH') or name.startswith('_PYI_') or name == '_MEIPASS2':
            environment.pop(name)
    environment['PYTHONUTF8'] = '1'
    environment['PYTHONIOENCODING'] = 'utf-8'
    bundle = getattr(sys, '_MEIPASS', None)
    if bundle:
        root = Path(bundle).resolve()
        environment['PATH'] = os.pathsep.join(entry for entry in environment.get('PATH', '').split(os.pathsep)
            if entry and not Path(entry).resolve().is_relative_to(root))
    return environment


@contextmanager
def _sidecar_dll_search():
    """Reset inherited Windows DLL search only while creating the child."""
    if os.name != 'nt' or not getattr(sys, 'frozen', False):
        yield
        return
    import ctypes
    with _sidecar_launch_lock:
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        get_directory = kernel.GetDllDirectoryW
        get_directory.argtypes = [ctypes.c_uint32, ctypes.c_wchar_p]
        get_directory.restype = ctypes.c_uint32
        set_directory = kernel.SetDllDirectoryW
        set_directory.argtypes = [ctypes.c_wchar_p]
        set_directory.restype = ctypes.c_int
        length = get_directory(0, None)
        buffer = ctypes.create_unicode_buffer(length + 1)
        get_directory(len(buffer), buffer)
        original = buffer.value or None
        if not set_directory(None):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            if not set_directory(original):
                raise ctypes.WinError(ctypes.get_last_error())

def check_cancel(event):
    if event is not None and event.is_set():
        raise RestorationCancelled('已停止歌词处理')

@dataclass(frozen=True)
class LyricsOptions:
    engine: str = 'auto'
    runtime_dir: str = ''
    model_dir: str = ''
    max_line_chars: int = 36
    title: str = ''
    artist: str = ''
    producer: str = '火山视觉'
    asr_language: str = 'id'
    vocal_separation: str = 'auto'
    asr_model: str = 'qwen'

    def validate(self):
        if self.asr_model not in ASR_MODELS.values():
            raise ValueError('未知歌词识别模型')
        if self.asr_model == 'firered' and self.asr_language not in ('auto', 'zh', 'yue', 'en'):
            raise ValueError('FireRed 测试版支持自动、中文、粤语和英文，请调整识别语言')
        if self.asr_language not in QWEN_LANGUAGE_CODES:
            raise ValueError('识别语言必须选择 Qwen3-ASR 支持的语言')
        if self.vocal_separation not in ('auto', 'on', 'off'):
            raise ValueError('人声前处理必须为 auto、on 或 off')
        if self.engine not in ('auto', 'cpu', 'gpu'):
            raise ValueError('无效的歌词 AI 引擎')
        if self.asr_model != 'firered' and not 12 <= self.max_line_chars <= 60:
            raise ValueError('每行长度必须为 12–60')
        if any('\n' in s or '\r' in s for s in (self.title, self.artist, self.producer)):
            raise ValueError('歌名和歌手必须为单行')

@dataclass
class Word:
    text: str
    start: float
    end: float
    score: float = 0.0

@dataclass
class Cue:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    characters: list[Word] = field(default_factory=list)
    # Singer/section marker from the reference lyric, retained as metadata.
    role: str = ''

@dataclass
class LyricProject:
    source: str
    duration: float
    cues: list[Cue]
    language: str = 'Indonesian'
    schema: int = SCHEMA
    timing: str = 'ctc-word'
    engine: str = ''
    lyric_verification: dict = field(default_factory=dict)

    def validate(self, require_words=False):
        if self.schema != SCHEMA or self.language not in tuple(QWEN_LANGUAGE_NAMES.values()):
            raise ValueError('歌词工程版本或语种不匹配')
        if not math.isfinite(self.duration) or self.duration <= 0 or not self.cues:
            raise ValueError('工程没有有效时长/歌词')
        previous = 0.0
        for cue in self.cues:
            if (not all(math.isfinite(t) for t in (cue.start, cue.end)) or
                    cue.start < previous - .005 or cue.end <= cue.start or cue.end > self.duration + .1 or
                    not cue.text.strip() or any(ord(c) < 32 and c not in '\n\t' for c in cue.text)):
                raise ValueError('歌词需按时间排列，不能重叠、为空或超出视频时长')
            if require_words and len(cue.text) > 120 and self.engine != 'FireRedASR2-AED':
                raise ValueError('单行歌词超过 120 个字符，请导入 LRC/TXT 行参考并重新对齐')
            previous = cue.end
            if require_words and not cue.words:
                raise ValueError('校正后的歌词尚未对齐，请先点击“重新对齐”')
            if cue.words:
                joined_words = ' '.join(w.text for w in cue.words)
                if joined_words != ' '.join(cue.text.split()) and ''.join(joined_words.split()).casefold() != ''.join(cue.text.split()).casefold():
                    raise ValueError('逐词时间与校正文字不一致，请重新对齐')
                last = cue.start
                for word in cue.words:
                    if (not all(math.isfinite(t) for t in (word.start, word.end, word.score)) or
                            word.start < last - .005 or word.end <= word.start or word.start < cue.start - .01 or word.end > cue.end + .01):
                        raise ValueError('逐词时间无效，请重新对齐')
                    last = word.end
            if cue.characters:
                visible = ''.join(char.text for char in cue.characters)
                if visible.lower() != ''.join(cue.text.split()).lower():
                    raise ValueError('逐字时间与歌词文字不一致，请重新对齐')
                last = cue.start
                for char in cue.characters:
                    if (not all(math.isfinite(t) for t in (char.start, char.end, char.score)) or
                            char.start < last - .005 or char.end <= char.start or
                            char.start < cue.start - .01 or char.end > cue.end + .01):
                        raise ValueError('逐字时间无效，请重新对齐')
                    last = char.end

    @classmethod
    def from_dict(cls, data):
        try:
            cues = [Cue(float(c['start']), float(c['end']), str(c['text']),
                        [Word(str(w['text']), float(w['start']), float(w['end']), float(w.get('score', 0))) for w in c.get('words', [])],
                        [Word(str(w['text']), float(w['start']), float(w['end']), float(w.get('score', 0))) for w in c.get('characters', [])],
                        str(c.get('role', ''))) for c in data['cues']]
            project = cls(str(data['source']), float(data['duration']), cues, str(data['language']), int(data['schema']), str(data.get('timing', 'edited')), str(data.get('engine', '')), dict(data.get('lyric_verification') or {}))
            project.validate()
            return project
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('无效歌词工程：' + str(exc)) from exc

def load_project(path):
    return LyricProject.from_dict(json.loads(Path(path).read_text(encoding='utf-8-sig')))


def verification_summary(report):
    if (report or {}).get('recognizer') == 'FireRedASR2-AED':
        return ('FireRed 直接识别，未使用 LRC；' +
                f"{len(report.get('native_timing_warnings', []))} 处极短/长时长需复核；请试听检查文字、分行及尾字")
    warning = '；逐字时间需要复核' if report and report.get('alignment_warning') else ''
    offset = float((report or {}).get('timing_offset_seconds') or 0.0)
    if abs(offset) > 1e-9:
        warning += f'；播放时钟校正 {offset:+.3f} 秒'
    audit = (report or {}).get('timing_audit', {})
    tail_checks = audit.get('qwen_tail_checks', [])
    if tail_checks:
        repaired = sum(row.get('status') == 'repaired' for row in tail_checks)
        warning += f'；Qwen 复核异常尾字 {len(tail_checks)} 处，修正 {repaired} 处'
    if audit.get('available'):
        warning += (f"；时间轴检查 {audit['line_count']} 行/{audit['unit_count']} 字"
                    f"，{audit['sensitive_end_lines']} 行末不稳定"
                    f"，{audit.get('unresolved_end_lines', 0)} 行终点待复核"
                    f"，{sum(1 for row in audit.get('lines', []) if row.get('start_candidate') is not None)} 行起点有声学候选；未逐字试听确认")
    if not report or not report.get('available'):
        return '未做独立 Qwen 歌词核对' + warning
    flagged = sum(bool(row.get('needs_review')) for row in report.get('lines', []))
    return (f"Qwen 文本相似度 {report['score']:.0%}，疑似差异 {flagged} 行"
            + ('；请复核参考歌词与实际演唱版本' if report.get('needs_review') else '；仍需试听确认') + warning)


def verification_text(report):
    if not report:
        return '此工程没有独立 Qwen 核对结果，请重新识别/对齐。'
    if report.get('recognizer') == 'FireRedASR2-AED':
        rows = [verification_summary(report), '模型：FireRedASR2-AED',
                '识别音频：'+report.get('audio_preprocess','未记录'),
                '未使用参考歌词。文字、分行及尾音需试听审核；原始回包与时间适配记录分别保留。', '', '识别文本：']
        rows.extend(report.get('recognized_text',[]))
        rows.append('\n需要复核的极短/长时间：')
        rows.extend(f"{u['text']} {u['start']:.3f}–{u['end']:.3f} 秒" for u in report.get('native_timing_warnings',[]))
        adjustments=report.get('vocal_end_adjustments',[])
        if adjustments:
            rows.append('\n人声收尾估计（未改变字起点；未经试听确认）：')
            rows.extend(f"{u['text']}：终点 {u['original_end']:.3f} → {u['end']:.3f} 秒（{u['method']}）"
                        for u in adjustments)
        return '\n'.join(rows)
    rows = [verification_summary(report), '模型：' + report.get('recognizer', ''),
            '识别音频：' + report.get('audio_preprocess', '未记录'),
            f"参考 {report.get('reference_lines', 0)} 行 / Qwen {report.get('recognized_lines', 0)} 行",
            '相似度不是识别准确率；大小写、空格和标点已忽略。']
    if report.get('alignment_warning'):
        rows[4:4] = ['时间轴提示：' + report['alignment_warning']]
    if report.get('reference_repairs'):
        rows[4:4] = ['参考缺字修正（已重新进行声学对齐）：'] + [
            f"第 {r['line_number']} 行：{r['before']} → {r['after']}" for r in report['reference_repairs']]
    if report.get('acoustic_aliases'):
        rows[4:4] = ['对齐字典同音字映射（字幕原字保留）：' + '，'.join(
            f'{char}→{alias}' for char, alias in report['acoustic_aliases'].items())]
    audit = report.get('timing_audit', {})
    if audit.get('available'):
        rows.extend(('', '逐行/逐字时间轴检查（声学估计，未经逐字试听确认）：',
                     'CTC识别峰、滚动终点与实际唱声边界不同；模型一致也不代表准确。'))
        flags_text = {'low_confidence': '低置信度', 'quiet_inside_previous_sweep': '滚动内有停顿',
            'long_gap_inside_word': '词内长间隔，需核对声学定位与歌词',
            'vocal_release_unresolved': '唱声终点不确定，保留CTC峰值',
            'end_threshold_sensitive': '行末随阈值不稳定', 'end_limited_without_quiet': '未找到静音即达上限'}
        for line in audit.get('lines', []):
            rows.append(f"第 {line['line_number']} 行 {line['start']:.3f}–{line['end']:.3f} 秒 · {line['text']}"
                        + ' · 行末估计，待试听')
            if line.get('start_candidate') is not None:
                rows.append(f"起点声学候选 {line['start_candidate']:.3f} 秒（CTC {line['start']:.3f}，"
                            f"差 {line.get('start_candidate_shift', 0.0):+.3f} 秒；仅作复核参考，未自动替换）")
            rows.append(f"行末阈值敏感范围 {line['end_sensitivity']:.3f} 秒；"
                        + '，'.join(flags_text[f] for f in line['flags'] if f in flags_text))
            for word in line.get('words', []):
                rows.append(f"  单词 {word['text'].upper()} {word['start']:.3f}–{word['sweep_end']:.3f} 秒"
                            + f"（CTC峰终点 {word['raw_peak_end']:.3f}；{word['end_method']}）"
                            + (' · 收尾不确定' if word['release_unresolved'] else ' · 声学估计，待试听'))
            for unit in line['units']:
                rows.append(f"  {unit['text'].upper()} {unit['start']:.3f}–{unit['sweep_end']:.3f} 秒"
                    + f"（CTC峰终点 {unit['raw_peak_end']:.3f}；分数 {unit['score']:.4f}）"
                    + ' '.join(flags_text.get(f, f) for f in unit['flags']))
    rows.extend(('', 'Qwen 独立识别文本：'))
    rows.extend(report.get('recognized_text', []))
    rows.extend(('', '参考歌词逐行核对（识别片段已规范化）：'))
    for line in report.get('lines', []):
        rows.extend((f"第 {line['line_number']} 行 · 相似度 {line['score']:.0%}"
                     + (' · 需复核' if line.get('needs_review') else ''),
                     '参考：' + line['reference'], '识别：' + line['recognized_normalized'], ''))
    return '\n'.join(rows)

def save_project(project, path):
    project.validate()
    path = Path(path).resolve()
    if path == Path(project.source).resolve():
        raise ValueError('不能把歌词工程保存到源视频路径')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.h265-project-', dir=path.parent) as name:
        temp = Path(name) / 'project.json'
        temp.write_text(json.dumps(asdict(project), ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(path)

def ass_time(seconds):
    cs = round(seconds * 100)
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f'{h}:{m:02d}:{s:02d}.{cs:02d}'

def ass_escape(text):
    return text.replace('\\', '＼').replace('{', '｛').replace('}', '｝').replace('\r', '').replace('\n', '\\N')

def display_song_title(value):
    """Match the supplied ASS convention: omit catalog version suffixes."""
    title = ' '.join(str(value or '').split()).strip()
    return re.split(r'\s*[（(]', title, maxsplit=1)[0].strip() or title


def _is_latin_word(text):
    """English words use one karaoke span even when character timing exists."""
    letters = [char for char in str(text or '') if char.isalpha()]
    return bool(letters) and all(unicodedata.name(char, '').startswith('LATIN ') for char in letters)


def _lyric_display_text(text):
    """Hide lyric dashes only; keep raw alignment and English apostrophes."""
    return ''.join(char for char in text
                   if unicodedata.category(char) != 'Pd' and char not in '\u00ad\u2212')


def _group_latin_ass_units(items):
    """Join Latin words without inventing acoustic boundaries or crossing spaces."""
    text = ''.join(' ' if item is None else item.text for item in items)
    spans, offset = {}, 0
    for index, item in enumerate(items):
        spans[offset] = index
        offset += 1 if item is None else len(item.text)
    spans[offset] = len(items)
    groups, position = {}, 0
    while position < len(text):
        if not _is_latin_word(text[position]):
            position += 1
            continue
        start = position
        position += 1
        while position < len(text):
            if _is_latin_word(text[position]):
                position += 1
            elif (text[position] in "'’‐‑-" and position + 1 < len(text)
                  and _is_latin_word(text[position + 1])):
                position += 2
            else:
                break
        # Preserve explicit letter spelling, e.g. L-O-V-E, unlike HAPPY-ING.
        spelled = re.split('[-‐‑]', text[start:position])
        if len(spelled) > 1 and all(len(part) == 1 for part in spelled):
            continue
        # Never split a multi-character model unit into invented timestamps.
        if start in spans and position in spans:
            groups[spans[start]] = spans[position]
    result, index = [], 0
    while index < len(items):
        stop = groups.get(index, index + 1)
        group = items[index:stop]
        if len(group) > 1:
            result.append(replace(group[0], text=''.join(item.text for item in group), end=group[-1].end))
        else:
            result.extend(group)
        index = stop
    return result


def build_ass(project, template, options=LyricsOptions()):
    project.validate(require_words=True)
    options.validate()
    display_artist = normalize_display_singer(options.artist)
    header = Path(template).read_text(encoding='utf-8-sig').split('[Events]')[0]
    if 'Script Type: v4.00+' not in header or not re.search(r'^Style:\s*歌词,', header, re.M):
        raise ValueError('ASS 模板必须使用 v4.00+ 且包含“歌词”样式')
    rows = [header.rstrip(), '', '[Events]', 'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text']
    # Match the supplied Sayatoo sample: all three metadata lines share the
    # fixed 0.44-7.63 second window and use the template's exact style names.
    title_start = .44 if project.duration >= .44 else 0.0
    title_end = min(7.63, project.duration)
    if title_end > title_start:
        metadata = (
            ('歌名:', display_song_title(options.title)),
            ('演唱', '演唱:' + display_artist if display_artist else ''),
            ('出品', '出品:' + options.producer if options.producer else ''),
        )
        for style, value in metadata:
            if value:
                rows.append(f'Dialogue: 0,{ass_time(title_start)},{ass_time(title_end)},{style},,0000,0000,0000,,{ass_escape(value)}')
    for cue in project.cues:
        begin, end = round(cue.start * 100), round(cue.end * 100)
        cursor, parts = begin, []
        # Recover only the spaces that occur in the reference line. Chinese
        # character units must never acquire Latin word separators.
        separators, text_position = [], 0
        for word in cue.words:
            space = ''
            while text_position < len(cue.text) and cue.text[text_position].isspace():
                space += ' '; text_position += 1
            separators.append(space)
            for char in word.text:
                while text_position < len(cue.text) and cue.text[text_position].isspace():
                    text_position += 1
                text_position += 1
        if project.engine == 'FireRedASR2-AED':
            items = list(cue.words)
        elif cue.characters:
            # Every character span comes from CTC. Spaces carry no timing.
            items, position = [], 0
            for index, word in enumerate(cue.words):
                if index and separators[index]:
                    items.append(None)
                count = len(''.join(word.text.split()))
                used = 0
                word_items = []
                while used < count:
                    char = cue.characters[position]
                    word_items.append(char)
                    used += len(char.text)
                    position += 1
                if (project.language in ('Chinese', 'Cantonese', 'English', 'Korean', 'Japanese')
                        and _is_latin_word(word.text)
                        and not re.fullmatch(r"[^\W\d_](?:[-‐‑][^\W\d_])+", word.text)):
                    # The reference/LRC word is the display unit for Latin
                    # text.  Character spans remain available in the JSON for
                    # audit, but must not turn "KISSY" into five letters.
                    items.append(word)
                else:
                    # CTC emits short letter peaks. Use the next model onset
                    # for the sweep end so intra-word blank frames do not
                    # stall syllable-based scripts such as Korean.
                    for char_index, char in enumerate(word_items):
                        hi = char.end if project.timing in (
                            'mms-ctc-sweep', 'ctc-vocal-sweep', 'ctc-peaks', 'reviewed-unit') else (
                            word_items[char_index + 1].start if char_index + 1 < len(word_items) else word.end)
                        items.append(replace(char, end=max(char.end, hi)))
        else:
            items = []
            for index, word in enumerate(cue.words):
                if index and separators[index]:
                    items.append(None)
                items.append(word)
        # Mixed tokens (恋爱ing) and character-sized model words need the same
        # English grouping. Preserve the Indonesian syllable/CTC-gap convention.
        if project.engine != 'FireRedASR2-AED' and project.language in ('Chinese', 'Cantonese', 'English', 'Korean', 'Japanese'):
            items = _group_latin_ass_units(items)
        first_lyric_item = True
        for item in items:
            if item is None:
                if not first_lyric_item:
                    parts.append(' ')
                continue
            visible = item.text if project.engine == 'FireRedASR2-AED' else _lyric_display_text(item.text)
            if not visible.strip():
                # Do not consume or reassign a punctuation-only model span.
                # The next onset (or line end) emits the original time as a gap.
                continue
            # A line-start separator belongs to the model/reference text, but
            # an ASS dialogue line must begin with the first lyric word. Keep
            # spaces between later words unchanged.
            if first_lyric_item:
                visible = visible.lstrip()
                first_lyric_item = False
            lo, hi = round(item.start * 100), round(item.end * 100)
            if lo > cursor:
                parts.append('{\\k' + str(lo - cursor) + '}')
            display = visible if project.engine == 'FireRedASR2-AED' else visible.upper()
            parts.append('{\\K' + str(max(0, hi - lo)) + '}' + ass_escape(display))
            cursor = hi
        if end > cursor:
            parts.append('{\\k' + str(end - cursor) + '}')
        # Keep the singer marker in ASS's Name field for players/tools that
        # use it to distinguish male/female/duet lines, and show the same
        # marker before the lyric. It is deliberately outside every karaoke
        # tag, so it does not consume a word/character timestamp.
        role = ass_escape(cue.role) if cue.role else ''
        visible_role = (role + ': ') if role else ''
        rows.append(f'Dialogue: 0,{ass_time(cue.start)},{ass_time(cue.end)},歌词,{role},0000,0000,0360,,{visible_role}{"".join(parts)}')
    return '\r\n'.join(rows) + '\r\n'

def _base_dir():
    return Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path(__file__).parent

def lyrics_paths(options=LyricsOptions()):
    root = _base_dir()
    runtime = Path(options.runtime_dir).expanduser() if options.runtime_dir else root / 'lyrics-runtime'
    models = Path(options.model_dir).expanduser() if options.model_dir else root / 'models' / 'lyrics'
    # Release archives may be extracted as lyrics-runtime/lyrics-runtime.
    # Prefer the normal layout, then accept the nested Python runtime when the
    # outer folder is only a container.
    if not (runtime / 'python.exe').is_file() and (runtime / 'lyrics-runtime' / 'python.exe').is_file():
        runtime = runtime / 'lyrics-runtime'
    return runtime.resolve(), models.resolve()

def lyrics_assets(options=LyricsOptions()):
    """Cheap folder check; runtime imports are checked separately off the UI thread."""
    runtime, models = lyrics_paths(options)
    if options.asr_model == 'firered':
        rows=[]
        for model,required in [('FireRedASR2-AED',FIRERED_FILES),('FireRedPunc',FIRERED_PUNC_FILES)]:
            missing = [name for name in required if not (models/model/name).is_file() or (models/model/name).stat().st_size <= 0]
            rows.append((model, '缺少：'+', '.join(missing) if missing else '文件齐全', not missing))
        return runtime, models, rows
    qwen_specs = {
        'Qwen3-ASR-1.7B': ('config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'),
        'Qwen3-ASR-0.6B': ('config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'),
    }
    rows = []
    qwen_ready = []
    for name, required in qwen_specs.items():
        folder = models / name
        missing = [filename for filename in required if not (folder / filename).is_file()]
        shards = list(folder.glob('model*.safetensors'))
        indexed = []
        index = folder / 'model.safetensors.index.json'
        if index.is_file():
            try:
                indexed = list(dict.fromkeys(json.loads(index.read_text(encoding='utf-8')).get('weight_map', {}).values()))
            except (OSError, ValueError, TypeError):
                indexed = []
        required_shards = indexed or [path.name for path in shards]
        complete = not missing and bool(required_shards) and all((folder / item).is_file() and (folder / item).stat().st_size > 0 for item in required_shards)
        qwen_ready.append((name, complete, missing, shards))
    selected = next((name for name, complete, _, _ in qwen_ready if complete), '')
    if selected:
        rows.append(('Qwen3-ASR', '使用 ' + selected, True))
    else:
        detail = '; '.join(name + ' 缺少基础文件' for name, _, _, _ in qwen_ready)
        rows.append(('Qwen3-ASR', detail, False))
    backend, _ = alignment_backend(options.asr_language)
    specifications = []
    if backend in ('ctc', 'auto'):
        specifications.append(('wav2vec2-large-xlsr-indonesian',
            ('config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json', 'pytorch_model.bin')))
    if backend in ('qwen', 'auto'):
        specifications.append(('Qwen3-ForcedAligner-0.6B',
            ('config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'model.safetensors')))
    if backend in ('mms', 'auto'):
        adapters = tuple(MMS_LANGUAGE_ADAPTERS.values()) if backend == 'auto' else (MMS_LANGUAGE_ADAPTERS[options.asr_language],)
        specifications.append(('mms-1b-all',
            ('config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json', 'model.safetensors') +
            tuple('adapter.' + language + '.safetensors' for language in adapters)))
    for name, required in specifications:
        folder = models / name
        missing = [filename for filename in required if not (folder / filename).is_file()]
        incomplete = [filename for filename in required if filename not in missing and (folder / filename).stat().st_size <= 0]
        state = ('缺少：' + ', '.join(missing)) if missing else ('文件不完整：' + ', '.join(incomplete)) if incomplete else '文件齐全'
        rows.append((name, state, not missing and not incomplete))
    return runtime, models, rows

def lyrics_runtime_status(options, process_options=None):
    runtime, _ = lyrics_paths(options)
    python = runtime / 'python.exe'
    if not python.is_file():
        return False, '运行库缺失：' + str(python)
    imports = ['ctypes','torch','soundfile', 'fireredasr2s.fireredasr2'] if options.asr_model == 'firered' else ['ctypes','torch','qwen_asr','transformers','soundfile']
    script = ("import importlib,json,sys; "
              f"[importlib.import_module(m) for m in {imports!r}]; "
              "print(json.dumps({'python':sys.version.split()[0],'missing':[]}))")
    try:
        with _sidecar_dll_search():
            proc = subprocess.Popen([str(python), '-B', '-c', script], stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace',
                env=_sidecar_environment(), cwd=str(runtime), **(process_options or {}))
        try:
            # Torch/Qwen cold-start can exceed one minute on the first import,
            # especially when the runtime is on a slower HDD.  The check runs
            # in the GUI worker thread, so allow the import to finish instead
            # of incorrectly reporting a missing runtime.
            stdout, stderr = proc.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.communicate(); raise
        if proc.returncode:
            return False, '运行库实际导入失败：' + stderr[-500:]
        report = json.loads(stdout.strip())
        missing = report['missing']
        if missing:
            return False, '运行库缺少：' + ', '.join(missing)
        return True, f"运行库实际导入通过（Python {report['python']}；GPU 需 NVIDIA CUDA）"
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return False, '运行库不可用：' + str(exc)

def lyrics_target(source, output_dir, filename='', *, allow_source_collision=False):
    source = Path(source).expanduser().resolve()
    folder = Path(output_dir).expanduser().resolve() if output_dir.strip() else source.parent
    name = filename.strip() or source.stem + '_lyrics.mkv'
    if Path(name).name != name or any(c in name for c in '<>:"/\\|?*'):
        raise ValueError('输出文件名不能包含目录或特殊字符')
    target = folder / name
    if target.suffix.lower() != '.mkv':
        raise ValueError('输出文件名必须以 .mkv 结尾')
    if target == source and not allow_source_collision:
        raise ValueError('输出不能覆盖源视频')
    return target

def next_lyrics_target(source, output_dir, filename='', *, overwrite=False):
    """Choose a collision-free numbered MKV name, protecting the input."""
    source = Path(source).expanduser().resolve()
    base = lyrics_target(source, output_dir, filename, allow_source_collision=True)
    index = 0
    while True:
        name = base.name if index == 0 else '{}_{}.mkv'.format(base.stem, index)
        candidate = base.parent / name
        # A failed attempt may leave only its diagnostic log.  That log must
        # not force the next attempt into YN10001_1.mkv; LyricsTaskLog already
        # gives repeated logs a distinct suffix without overwriting them.
        sidecars = (candidate, candidate.with_suffix('.ass'), candidate.with_suffix('.lyrics.json'))
        collides = candidate.resolve() == source or (not overwrite and any(path.exists() for path in sidecars))
        if not collides:
            return candidate
        index += 1

class LyricsService:
    def __init__(self, app, task_log=None):
        self.app = app
        self.task_log = task_log
        self.ffmpeg = app.find_binary('ffmpeg')
        self.ffprobe = app.find_binary('ffprobe')

    def probe(self, path):
        result = subprocess.run([self.ffprobe, '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30, **self.app._hidden_process_options())
        if result.returncode:
            if self.task_log:
                self.task_log.write('FFprobe 失败', result.stdout + '\n' + result.stderr)
            raise ValueError('无法读取媒体：' + result.stderr[-1000:])
        return json.loads(result.stdout)

    def inspect(self, source):
        source = Path(source).resolve()
        if not source.is_file():
            raise ValueError('源视频不存在')
        meta = self.probe(source)
        video = next((s for s in meta['streams'] if s['codec_type'] == 'video' and not s.get('disposition', {}).get('attached_pic')), None)
        audio = [s for s in meta['streams'] if s['codec_type'] == 'audio']
        duration = float(meta.get('format', {}).get('duration') or 0)
        if not video or len(audio) != 2 or not math.isfinite(duration) or duration <= 0:
            raise ValueError('需要一个视频流及正好两条音轨：第一条原唱、第二条伴奏')
        video_start=float(video.get('start_time') or 0)
        audio_starts=[float(s.get('start_time') or 0) for s in audio]
        # A non-zero or mismatched stream start is valid in an MKV (for
        # example, a video that begins five seconds after the audio).  The
        # extraction filter normalizes the ASR working audio, while muxing
        # keeps the original stream timestamps with -copyts.  Rejecting this
        # metadata used to prevent ASS generation before recognition began.
        format_start = float(meta.get('format', {}).get('start_time') or 0)
        if self.task_log and (abs(video_start) > .1 or any(abs(t) > .1 for t in audio_starts)
                              or abs(format_start) > .1
                              or any(abs(t-video_start) > .1 for t in audio_starts)):
            self.task_log.write('保留源时间轴',
                f'视频首帧 {video_start:.3f} 秒；音轨起点 {audio_starts}；容器起点 {format_start:.3f} 秒；'
                '歌词按原唱音频时钟生成，封装不重排源时间戳')
        return meta, video, audio, duration

    def run(self, command, directory, cancel_event):
        check_cancel(cancel_event)
        if self.task_log:
            self.task_log.write('子进程命令', subprocess.list2cmdline([str(arg) for arg in command]))
        logfile = directory / 'process.log'
        code = None
        try:
            with logfile.open('wb') as log, ProcessGroup(cancel_event, self.app._hidden_process_options()) as group:
                if Path(command[0]).name.lower() in ('python.exe', 'pythonw.exe'):
                    with _sidecar_dll_search():
                        proc = group.start(command, stdout=log, stderr=log,
                            env=_sidecar_environment(), cwd=str(Path(command[0]).parent))
                else:
                    proc = group.start(command, stdout=log, stderr=log)
                # Read flushed child output while inference is running.  A
                # file-backed pipe avoids blocking the child on a full pipe.
                import codecs
                decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
                with logfile.open('rb') as live:
                    pending = ''
                    while True:
                        try:
                            code = proc.wait(timeout=.25)
                        except subprocess.TimeoutExpired:
                            code = None
                        pending += decoder.decode(live.read(), final=code is not None)
                        lines = pending.split('\n')
                        pending = lines.pop()
                        if self.task_log and lines:
                            self.task_log.write('模型 / 子进程实时输出', '\n'.join(lines))
                        if code is not None:
                            if self.task_log and pending:
                                self.task_log.write('模型 / 子进程实时输出', pending)
                            break
        finally:
            if self.task_log and logfile.is_file():
                self.task_log.write('子进程完整 stdout / stderr', logfile.read_text(encoding='utf-8', errors='replace'))
        if self.task_log and code is not None:
            self.task_log.write('子进程退出码', code)
        check_cancel(cancel_event)
        if code:
            raise ValueError('歌词处理失败：' + logfile.read_text(encoding='utf-8', errors='replace')[-2200:])

    def _prepare_lyric_audio(self, source, audio_stream, duration, options, work,
                             cancel_event=None, progress_callback=None):
        """Create mono 16 kHz speech input, removing the original track's BGM first.

        Qwen ForcedAligner is very sensitive to a loud backing track.  The
        previous implementation fed the mixed original directly to it; on the
        test song that made the first character occupy 10.32 seconds.  Keep
        the source/video/audio export untouched and use MDX only for this
        temporary recognition input.
        """
        import numpy as np
        from accompaniment import MDXInstrumental, resolve_model, SAMPLE_RATE

        mix = work / 'lyrics-mix.f32'
        vocal = work / 'lyrics-vocal.f32'
        wave = work / 'original.wav'
        # Resolve the optional separation model before touching the extracted
        # file.  Besides giving the user the actionable model error first,
        # this keeps the worker contract deterministic when ffmpeg is mocked
        # or stops before creating its output.
        use_separation = options.vocal_separation != 'off'
        model_path = resolve_model(self.app) if use_separation else None
        self.run([self.ffmpeg, '-v', 'error', '-y', '-i', str(source),
                  '-map', f'0:{audio_stream["index"]}', '-vn',
                  '-af', stable_audio_filter(SAMPLE_RATE, duration),
                  '-ac', '2', '-ar', str(SAMPLE_RATE), '-f', 'f32le', str(mix)], work, cancel_event)
        expected_samples = round(duration * SAMPLE_RATE)
        actual_samples = mix.stat().st_size // (4 * 2)
        if abs(actual_samples - expected_samples) > max(2, round(SAMPLE_RATE * .01)):
            raise ValueError('原唱临时音频时长不稳定，已停止以避免整体时间偏移')
        if use_separation and model_path is not None:
            if progress_callback: progress_callback(.08, '原唱音轨人声分离，去除伴奏干扰')
            separator = MDXInstrumental(model_path, options.engine, False)
            samples = mix.stat().st_size // (4 * 2)
            instrumental = work / 'lyrics-instrumental.f32'
            weights = work / 'lyrics-separation.weights'
            separator.separate(mix, instrumental, weights, cancel_event,
                (lambda fraction, message: progress_callback(.08 + .55 * fraction, message))
                if progress_callback else None)
            mixed = np.memmap(mix, dtype='<f4', mode='r', shape=(samples, 2))
            backing = np.memmap(instrumental, dtype='<f4', mode='r', shape=(samples, 2))
            residual = np.memmap(vocal, dtype='<f4', mode='w+', shape=(samples, 2))
            try:
                for start in range(0, samples, SAMPLE_RATE * 10):
                    check_cancel(cancel_event)
                    stop = min(samples, start + SAMPLE_RATE * 10)
                    residual[start:stop] = np.clip(mixed[start:stop] - backing[start:stop], -1, 1)
                residual.flush()
            finally:
                for array in (mixed, backing, residual):
                    array._mmap.close()
            input_audio = vocal
            audio_mode = 'MDX vocal residual'
        else:
            input_audio = mix
            audio_mode = 'original mix (vocal separation disabled)'
        if progress_callback: progress_callback(.68, '提取人声识别音频')
        self.run([self.ffmpeg, '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SAMPLE_RATE), '-ac', '2',
                  '-i', str(input_audio), '-af', stable_audio_filter(16000, duration),
                  '-ac', '1', '-ar', '16000', str(wave)], work, cancel_event)
        if input_audio != mix:
            # Keep the original acoustic clock for Chinese CTC. Separation is
            # used for release detection, not to silently move all onsets.
            self.run([self.ffmpeg, '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SAMPLE_RATE), '-ac', '2',
                      '-i', str(mix), '-af', stable_audio_filter(16000, duration),
                      '-ac', '1', '-ar', '16000', str(work / 'alignment-mix.wav')], work, cancel_event)
        return wave, audio_mode

    @logged_operation
    def recognize(self, source, options=LyricsOptions(), *, project=None, reference_lines=None, reference_timed_lines=None, reference_name='', cancel_event=None, progress_callback=None):
        self.app.require_registration()
        options.validate()
        source = Path(source).resolve()
        if options.asr_model == 'firered':
            project, reference_lines, reference_timed_lines, reference_name = None, None, None, ''
            self.task_log.write('识别模型', 'FireRedASR2-AED：直接音频识别，不使用参考歌词')
        if reference_lines:
            original_lines = list(reference_lines)
            reference_lines = clean_reference_lines(original_lines, options.title, [options.artist])
            removed = [line for line in original_lines if line not in reference_lines]
            if removed:
                self.task_log.write('过滤非演唱说明', json.dumps(removed, ensure_ascii=False))
            if not reference_lines:
                raise ValueError('参考歌词过滤后没有有效唱词，请检查 LRC 文件')
            if reference_timed_lines:
                reference_timed_lines = [item for item in reference_timed_lines if item['text'] in reference_lines]
        if progress_callback: progress_callback(0, '检查视频音轨、模型文件和运行库')
        _, _, audio, duration = self.inspect(source)
        if project:
            project.validate()
            if Path(project.source).resolve() != source or abs(project.duration - duration) > .1:
                raise ValueError('歌词工程不属于所选视频')
        runtime, models, assets = lyrics_assets(options)
        python = runtime / 'python.exe'
        worker = self.app.find_resource('lyrics_worker.py')
        if not python.is_file() or not worker:
            raise ValueError('歌词运行库缺失，请把发布版 lyrics-runtime 和 models 文件夹放在 EXE 旁')
        if not all(ready for _, _, ready in assets):
            raise ValueError('；'.join(name + '：' + status for name, status, ready in assets if not ready))
        ready, runtime_status = lyrics_runtime_status(options, self.app._hidden_process_options())
        if not ready:
            raise ValueError(runtime_status)
        with tempfile.TemporaryDirectory(prefix='.h265-asr-') as name:
            work = Path(name)
            wave, audio_mode = self._prepare_lyric_audio(source, audio[0], duration, options, work,
                                                         cancel_event, progress_callback)
            request = {'schema': SCHEMA, 'mode': 'align' if (project or reference_lines) else 'transcribe', 'source': str(source), 'audio': str(wave), 'duration': duration, 'engine': options.engine, 'model_dir': str(models.resolve()), 'max_line_chars': options.max_line_chars, 'project': asdict(project) if project else None, 'reference_lines': reference_lines, 'reference_timed_lines': reference_timed_lines, 'reference_name': reference_name, 'asr_language': options.asr_language, 'audio_preprocess': audio_mode}
            request['asr_model'] = options.asr_model
            request.update(title=options.title, artist=options.artist)
            if (work / 'alignment-mix.wav').is_file():
                request['alignment_audio'] = str(work / 'alignment-mix.wav')
            request_path, result_path = work / 'request.json', work / 'result.json'
            request_path.write_text(json.dumps(request, ensure_ascii=False), encoding='utf-8')
            self.task_log.write('识别/对齐请求', json.dumps(request, ensure_ascii=False, indent=2))
            if progress_callback: progress_callback(.70, 'FireRed 识别与时间优化（保留唱词，不搜索网络歌词）' if options.asr_model == 'firered' else 'Qwen 音频识别、参考歌词核对与逐字对齐（首次加载较慢）')
            self.run([str(python), '-B', str(worker), '--request', str(request_path), '--output', str(result_path)], work, cancel_event)
            output = load_project(result_path)
            self.task_log.write('识别/对齐结果', f'模型：{output.engine}\n语种：{output.language}\n歌词行数：{len(output.cues)}\n'
                                + verification_summary(output.lyric_verification))
            if output.lyric_verification.get('acoustic_aliases'):
                self.task_log.write('同音声学映射（字幕原字保留）', json.dumps(
                    output.lyric_verification['acoustic_aliases'], ensure_ascii=False))
            output.validate(require_words=True)
            if Path(output.source).resolve() != source or abs(output.duration - duration) > .1:
                raise ValueError('识别结果时间轴与源视频不匹配')
        if progress_callback: progress_callback(1, '识别/对齐完成 · ' + verification_summary(output.lyric_verification))
        output.lyric_verification.setdefault('audio_preprocess', audio_mode)
        return output

    @logged_operation
    def export(self, source, target, *, project=None, ass_path=None, options=LyricsOptions(), overwrite=False, cancel_event=None, progress_callback=None):
        self.app.require_registration()
        options.validate()
        source, target = Path(source).resolve(), Path(target).resolve()
        meta, video, audio, duration = self.inspect(source)
        if target.suffix.lower() != '.mkv' or target == source:
            raise ValueError('请另存为 MKV，不能覆盖源视频')
        if (project is None) == (ass_path is None):
            raise ValueError('必须且只能提供歌词工程或现成 ASS')
        if project:
            project.validate(require_words=True)
            if Path(project.source).resolve() != source or abs(project.duration - duration) > .1:
                raise ValueError('歌词工程与源视频不匹配')
        outputs = [target]
        if project:
            outputs += [target.with_suffix('.ass'), target.with_suffix('.lyrics.json')]
        protected = {source}
        if ass_path: protected.add(Path(ass_path).resolve())
        if any(p in protected for p in outputs):
            raise ValueError('输出路径与输入冲突')
        if not overwrite and any(p.exists() for p in outputs):
            raise FileExistsError('已有结果，请另选文件名或明确覆盖')
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.h265-lyrics-', dir=target.parent) as name:
            work = Path(name)
            ass = work / 'lyrics.ass'
            if project:
                template = self.app.find_resource('lyrics_template.ass')
                if not template: raise ValueError('ASS 模板缺失')
                ass.write_text(build_ass(project, template, options), encoding='utf-8-sig', newline='')
                save_project(project, work / 'lyrics.json')
            else:
                text = Path(ass_path).read_text(encoding='utf-8-sig')
                if '[Events]' not in text or not re.search(r'^Dialogue:', text, re.M):
                    raise ValueError('ASS 没有可用歌词事件')
                ass.write_text(text, encoding='utf-8-sig')
            if progress_callback: progress_callback(.2, '复制视频和两条音轨，封装 ASS 字幕')
            mux = work / 'result.mkv'
            language_code = subtitle_language_code(project.language) if project else 'und'
            language_title = project.language + ' Lyrics' if project else 'Lyrics'
            self.run([self.ffmpeg, '-v', 'error', '-y', '-copyts', '-i', str(source), '-f', 'ass', '-i', str(ass), '-map', f'0:{video["index"]}', '-map', f'0:{audio[0]["index"]}', '-map', f'0:{audio[1]["index"]}', '-map', '1:s:0', '-map_metadata', '0', '-map_chapters', '0', '-c', 'copy', '-avoid_negative_ts', 'disabled', '-metadata:s:a:0', 'title=Original', '-metadata:s:a:1', 'title=Instrumental', '-disposition:a:0', 'default', '-disposition:a:1', '0', '-metadata:s:s:0', f'language={language_code}', '-metadata:s:s:0', f'title={language_title}', '-disposition:s:0', 'default', str(mux)], work, cancel_event)
            result = self.probe(mux)
            videos = [s for s in result['streams'] if s['codec_type'] == 'video']
            audios = [s for s in result['streams'] if s['codec_type'] == 'audio']
            subs = [s for s in result['streams'] if s['codec_type'] == 'subtitle']
            if (len(videos) != 1 or len(audios) != 2 or len(subs) != 1 or subs[0]['codec_name'] != 'ass' or
                    videos[0]['codec_name'] != video['codec_name'] or (videos[0].get('width'), videos[0].get('height')) != (video.get('width'), video.get('height')) or
                    [s['codec_name'] for s in audios] != [s['codec_name'] for s in audio] or abs(float(result.get('format', {}).get('duration') or 0) - duration) > .3):
                raise ValueError('MKV 音轨/字幕/时长校验失败，未替换结果')
            for before,after in zip([video]+audio,videos+audios):
                if abs(float(before.get('start_time') or 0)-float(after.get('start_time') or 0))>.05:
                    raise ValueError('MKV 封装改变了源音画起点，未替换结果')
            check_cancel(cancel_event)
            staged = [mux] + ([ass, work / 'lyrics.json'] if project else [])
            backups, published = [], []
            try:
                for index, (temp, destination) in enumerate(zip(staged, outputs)):
                    if destination.exists():
                        if not overwrite: raise FileExistsError(f'结果已存在：{destination}')
                        backup = work / f'backup-{index}'
                        destination.replace(backup); backups.append((backup, destination))
                    temp.replace(destination); published.append(destination)
            except Exception:
                for p in reversed(published): p.unlink(missing_ok=True)
                for backup, destination in reversed(backups): backup.replace(destination)
                raise
        if progress_callback: progress_callback(1, '完成 · 视频/原唱/伴奏/ASS；保留独立歌词工程')
        return target


