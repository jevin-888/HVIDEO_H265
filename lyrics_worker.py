"""Sidecar worker with flushed stage diagnostics and validated lyric JSON."""
import argparse
from dataclasses import asdict, dataclass, field
import difflib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata
import gzip
# PyInstaller one-file puts the worker beside Python 3.14 extension modules
# while the sidecar is Python 3.12. Import the small language table first,
# then remove that bundle directory so ctypes/torch cannot load the wrong ABI.
_resource_dir = Path(__file__).resolve().parent
if str(_resource_dir) not in sys.path:
    sys.path.insert(0, str(_resource_dir))
from lyrics_languages import (QWEN_FORCED_ALIGNER_LANGUAGES, MMS_LANGUAGE_ADAPTERS,
                              MMS_CHINESE_ACOUSTIC_ALIASES, QWEN_LANGUAGE_NAMES, qwen_language_name)
if sys.flags.isolated:
    sys.path[:] = [entry for entry in sys.path
                   if not entry or Path(entry).resolve() != _resource_dir]

SCHEMA = 1

# Playback calibration for the Indonesian CTC path.  The generated ASS and
# the reference video are otherwise internally consistent, but the user's
# calibrated player starts every lyric cue about 540 ms later than the raw
# acoustic clock.  Keep this in one place so sentence, word, and character
# timestamps move together and can be audited in the project JSON.
DEFAULT_ID_TIMING_OFFSET_SECONDS = 0.54

# Public karaoke LRC sources sometimes prefix a line with a singer/part
# marker (for example ``合:``, ``男:`` or ``女:``). These markers are
# annotations, not sung characters, so they must not enter acoustic alignment.
_LYRIC_ROLE_PREFIXES = frozenset({
    '合', '合唱', '男', '女', '男声', '女声', '男生', '女生',
    '男女', '男女合唱', '主唱', '和声', '副歌', '主歌',
})


def _strip_lyric_role_prefix(line):
    """Remove a known speaker marker while retaining the lyric text."""
    value = str(line or '').strip()
    match = re.match(r'^([^:：]{1,8})\s*[:：]\s*(.*)$', value)
    if not match or match.group(1).strip().casefold() not in {item.casefold() for item in _LYRIC_ROLE_PREFIXES}:
        return value, ''
    return match.group(2).strip(), match.group(1).strip()


def _clean_reference_lines(lines):
    """Normalize reference lines and remove non-sung role annotations."""
    cleaned, roles = [], []
    for raw in lines or []:
        value, label = _strip_lyric_role_prefix(raw)
        if not value:
            raise ValueError(f'歌词行只有演唱标记 {label!r}，没有可对齐的歌词')
        cleaned.append(value)
        roles.append(label)
    labels = [label for label in roles if label]
    if labels:
        print('已忽略歌词行演唱标记（仅用于显示分类，不参与逐字对齐）：' +
              json.dumps(dict.fromkeys(labels), ensure_ascii=False), flush=True)
    return cleaned, roles


_CHINESE_PINYIN = None


def _chinese_pinyin_table():
    """Load the bundled Unicode Han reading table without another runtime package."""
    global _CHINESE_PINYIN
    if _CHINESE_PINYIN is not None:
        return _CHINESE_PINYIN
    candidates = [Path(__file__).with_name('chinese_pinyin.json.gz'),
                  Path(__file__).parent / 'data' / 'chinese_pinyin.json.gz']
    for path in candidates:
        try:
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                value = json.load(stream)
            if isinstance(value, dict):
                _CHINESE_PINYIN = value
                return value
        except (OSError, ValueError, TypeError):
            continue
    _CHINESE_PINYIN = {}
    return _CHINESE_PINYIN


def _chinese_acoustic_aliases(vocab, aliases):
    """Add deterministic same-reading aliases for missing Han characters."""
    readings = _chinese_pinyin_table()
    by_reading = {}
    for token in vocab:
        if len(token) == 1 and unicodedata.category(token).startswith('Lo'):
            reading = readings.get(token)
            if reading:
                by_reading.setdefault(reading, token)
    result = dict(aliases)
    for char in tuple(readings):
        if char in vocab or char in result:
            continue
        replacement = by_reading.get(readings[char])
        if replacement:
            result[char] = replacement
    return result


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
    words: list[Word]
    characters: list[Word] = field(default_factory=list)
    # Singer/section marker from the reference line (e.g. 合、男、女).
    # It is metadata only and must never be sent to the acoustic aligner.
    role: str = ''


def apply_timing_offset(cues, offset, duration):
    """Shift a complete lyric timeline while preserving karaoke durations.

    All nested units use the same offset as their cue.  The final cue is
    clipped to the video duration so the correction cannot create timestamps
    beyond the MKV.  This is deliberately a pure transform for unit testing.
    """
    offset = float(offset)
    duration = float(duration)
    if not math.isfinite(offset) or not math.isfinite(duration) or duration <= 0:
        raise ValueError('歌词时间修正参数无效')
    result = []
    for cue in cues:
        # Keep a minimum positive span even when a correction pushes the last
        # cue past EOF; validation must never see an end beyond duration.
        start = max(0.0, min(max(0.0, duration - 0.001), float(cue.start) + offset))
        end = max(start + 0.001, min(duration, float(cue.end) + offset))
        end = min(duration, end)
        def shift_unit(unit):
            unit_start = max(start, min(max(start, end - 0.001), float(unit.start) + offset))
            unit_end = min(end, max(unit_start + 0.001, float(unit.end) + offset))
            return Word(unit.text, unit_start, unit_end, unit.score)
        words = [shift_unit(unit) for unit in cue.words]
        characters = [shift_unit(unit) for unit in cue.characters]
        result.append(Cue(start, end, cue.text, words, characters, cue.role))
    return result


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
        if (self.schema != SCHEMA or self.language not in tuple(QWEN_LANGUAGE_NAMES.values()) or
                not math.isfinite(self.duration) or self.duration <= 0 or not self.cues):
            raise ValueError('歌词工程版本、语种或内容无效')
        previous = 0.0
        for cue in self.cues:
            if (not all(math.isfinite(t) for t in (cue.start, cue.end)) or
                    cue.start < previous - .005 or cue.end <= cue.start or
                    cue.end > self.duration + .1 or not cue.text.strip()):
                raise ValueError('歌词时间轴无效')
            if require_words and not cue.words:
                raise ValueError('歌词没有逐词时间')
            if cue.words and ''.join(''.join(w.text.split()) for w in cue.words).casefold() != ''.join(str(c) for c in cue.text.split()).casefold():
                raise ValueError('逐词时间与歌词文字不一致')
            if cue.characters and ''.join(c.text for c in cue.characters).casefold() != ''.join(cue.text.split()).casefold():
                raise ValueError('逐字时间与歌词文字不一致')
            for units in (cue.words, cue.characters):
                last = cue.start
                for unit in units:
                    if (not all(math.isfinite(t) for t in (unit.start, unit.end, unit.score)) or
                            unit.start < last - .005 or unit.end <= unit.start or
                            unit.start < cue.start - .01 or unit.end > cue.end + .01):
                        raise ValueError('模型逐字/逐词时间无效，存在重叠或超出歌词范围；请核对参考歌词')
                    last = unit.end
            previous = cue.end

def _device(torch, engine):
    if engine == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
        return 'cpu'
    if engine in ('auto', 'gpu') and torch.cuda.is_available(): return 'cuda'
    if engine == 'gpu': raise RuntimeError('请求 GPU，但 CUDA 不可用；请改为 auto 或 cpu')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return 'cpu'


def _qwen_model_dir(model_dir):
    """Use the larger recognizer when its local weights are complete.

    Releases made before 1.7B was supported still contain only the 0.6B
    directory, so keep that model as a deterministic fallback.
    """
    required = ('config.json', 'preprocessor_config.json', 'tokenizer_config.json',
                'vocab.json', 'merges.txt')
    for name in ('Qwen3-ASR-1.7B', 'Qwen3-ASR-0.6B'):
        folder = model_dir / name
        if all((folder / item).is_file() for item in required):
            index = folder / 'model.safetensors.index.json'
            shards = list(folder.glob('model*.safetensors'))
            indexed = []
            if index.is_file():
                try:
                    indexed = list(dict.fromkeys(json.loads(index.read_text(encoding='utf-8')).get('weight_map', {}).values()))
                except (OSError, ValueError, TypeError):
                    indexed = []
            required_shards = indexed or [path.name for path in shards]
            if required_shards and all((folder / item).is_file() and (folder / item).stat().st_size > 0 for item in required_shards):
                return folder, name
    raise FileNotFoundError('Qwen3-ASR 模型缺失：需要 Qwen3-ASR-1.7B 或 Qwen3-ASR-0.6B')


def _load_qwen(torch, model_class, model_dir, device):
    qwen_dir, qwen_name = _qwen_model_dir(model_dir)
    kwargs = {'device_map': device, 'dtype': torch.float16 if device == 'cuda' else torch.float32}
    try:
        model = model_class.from_pretrained(str(qwen_dir), **kwargs)
    except (RuntimeError, ValueError, OSError):
        if qwen_name != 'Qwen3-ASR-1.7B':
            raise
        fallback = model_dir / 'Qwen3-ASR-0.6B'
        if not (fallback / 'config.json').is_file():
            raise
        model = model_class.from_pretrained(str(fallback), **kwargs)
        qwen_name = 'Qwen3-ASR-0.6B (fallback)'
    return model, qwen_name


def _qwen_lines(model, audio, sample_rate, context, language='id'):
    # The bundled SDK validates canonical names while the UI uses short codes.
    result = model.transcribe(audio=(audio, sample_rate), context=context,
                              language=qwen_language_name(language))[0]
    return [line.strip() for line in re.split(r'\r?\n+', str(result.text)) if line.strip()]


def _qwen_lines_with_language(model, audio, sample_rate, context, language='id'):
    """Return transcript lines and the resolved short language code."""
    requested = qwen_language_name(language)
    result = model.transcribe(audio=(audio, sample_rate), context=context,
                              language=requested)[0]
    lines = [line.strip() for line in re.split(r'\r?\n+', str(result.text)) if line.strip()]
    if language != 'auto':
        return lines, language
    if not lines:
        return [], ''
    detected = str(getattr(result, 'language', '') or '').strip().casefold()
    reverse = {str(name).casefold(): code for code, name in QWEN_LANGUAGE_NAMES.items() if name}
    code = reverse.get(detected)
    if not code:
        raise ValueError('Qwen 自动检测未返回受支持的语言；请在界面中手动选择识别语言')
    return lines, code


def _recognize_chunks(model, audio, sample_rate, context, language):
    """Recognize known audio windows before loading the alignment model."""
    # Short acoustic windows also keep the ForcedAligner from collapsing
    # dozens of lyric characters onto the end of a long music segment.
    window = int(30 * sample_rate)
    chunks, all_lines, detected_codes = [], [], set()
    for start in range(0, len(audio), window):
        stop = min(start + window, len(audio))
        print(f'Qwen 识别片段 {start // window + 1}/{math.ceil(len(audio) / window)}：{start / sample_rate:.1f}–{stop / sample_rate:.1f} 秒', flush=True)
        rows, code = _qwen_lines_with_language(model, audio[start:stop], sample_rate, context, language)
        print('片段识别文本：' + ' / '.join(rows), flush=True)
        if rows:
            detected_codes.add(code)
        all_lines.extend(rows)
        chunks.append(dict(start=start / sample_rate, end=stop / sample_rate, lines=rows))
    if len(detected_codes) != 1:
        raise ValueError('自动检测得到混合或未知语种；请手动选择歌曲语言')
    return all_lines, detected_codes.pop(), chunks


def _forced_aligner_dir(model_dir):
    folder = Path(model_dir) / 'Qwen3-ForcedAligner-0.6B'
    required = ('config.json', 'preprocessor_config.json', 'tokenizer_config.json',
                'vocab.json', 'merges.txt', 'model.safetensors')
    if all((folder / name).is_file() and (folder / name).stat().st_size > 0 for name in required):
        return folder
    return None


def _chunk_token_boundaries(tokens, chunks):
    """Map independent chunk transcripts onto reference units with exact anchors."""
    normalized = [_normalize_line(token) for token in tokens]
    reference = ''.join(normalized)
    observed = [_normalize_line(' '.join(chunk['lines'])) for chunk in chunks]
    ratio, opcodes = _ordered_text_match(reference, ''.join(observed))
    if ratio < .72:
        raise ValueError('长歌曲独立识别与参考歌词差异过大，无法安全定位分段；请校正歌词')
    blocks = [(a0, b0, a1 - a0) for tag, a0, a1, b0, b1 in opcodes
              if tag == 'equal' and a1 - a0 >= 4]
    edges, count = [0], 0
    for item in normalized:
        count += len(item); edges.append(count)
    cuts, observed_end = [0], 0
    for text in observed[:-1]:
        observed_end += len(text)
        if not text:
            cuts.append(cuts[-1]); continue
        candidates = []
        for a0, b0, size in blocks:
            anchor = min(max(observed_end, b0), b0 + size)
            candidates.append((abs(anchor - observed_end), a0 + anchor - b0))
        if not candidates or min(candidates)[0] > 12:
            raise ValueError('分段边界没有可靠识别锚点；请核对参考歌词或更换演唱版本')
        _, position = min(candidates)
        cut = min(range(len(edges)), key=lambda index: abs(edges[index] - position))
        if cut < cuts[-1]:
            raise ValueError('分段歌词顺序无法对应，请校正参考歌词')
        cuts.append(cut)
    cuts.append(len(tokens))
    return cuts


def _qwen_forced_align(torch, model_dir, audio, sample_rate, lines, language,
                       device, chunks=None, roles=None):
    """Use native model units: CJK characters or script-appropriate words."""
    folder = _forced_aligner_dir(model_dir)
    if folder is None:
        raise FileNotFoundError('缺少 Qwen3-ForcedAligner-0.6B 模型，请放入 models\\lyrics')
    from qwen_asr import Qwen3ForcedAligner
    aligner = Qwen3ForcedAligner.from_pretrained(
        str(folder), device_map=device,
        dtype=torch.float16 if device == 'cuda' else torch.float32)
    lang_name = QWEN_FORCED_ALIGNER_LANGUAGES[language]
    token_lines = []
    for line in lines:
        normalized = unicodedata.normalize('NFC', str(line))
        tokens, _ = aligner.aligner_processor.encode_timestamp(normalized, lang_name)
        if not tokens:
            raise ValueError('存在无法对齐的空歌词行，请校正参考歌词')
        token_lines.append(tokens)
    flat = [token for row in token_lines for token in row]
    if not flat:
        raise ValueError('歌词文字无法映射到 Qwen 对齐字典')
    if not chunks:
        if len(audio) / sample_rate > 180:
            raise ValueError('长歌曲缺少分段独立识别结果，请重新生成')
        chunks = [dict(start=0.0, end=len(audio) / sample_rate, lines=lines)]
    cuts = _chunk_token_boundaries(flat, chunks) if len(chunks) > 1 else [0, len(flat)]
    # Keep complete lyric lines in each alignment call. Cutting a held word
    # across two windows makes both calls try to align a partial phrase to
    # the surrounding singing and can send later units backwards in time.
    line_edges, count = [0], 0
    for tokens in token_lines:
        count += len(tokens)
        line_edges.append(count)
    cuts = [min(line_edges, key=lambda edge: abs(edge - cut)) for cut in cuts]
    items = []
    for index, chunk in enumerate(chunks):
        tokens = flat[cuts[index]:cuts[index + 1]]
        if not tokens:
            continue
        left_line = line_edges.index(cuts[index])
        right_line = line_edges.index(cuts[index + 1])
        context_left = line_edges[max(0, left_line - 2)]
        context_right = line_edges[min(len(line_edges) - 1, right_line + 2)]
        context_tokens = flat[context_left:context_right]
        start = max(0.0, chunk['start'] - 6.0)
        end = min(len(audio) / sample_rate, chunk['end'] + 6.0)
        result = list(aligner.align(audio=(audio[round(start * sample_rate):round(end * sample_rate)], sample_rate),
                                    text=' '.join(context_tokens), language=lang_name)[0])
        if [str(item.text) for item in result] != context_tokens:
            raise ValueError('Qwen 对齐返回文字与输入歌词单位不一致，请校正歌词')
        # The margins contain adjacent singing. Include its text in alignment,
        # then retain only this window's complete lines, so extra audio cannot
        # force the first requested lyric word onto the start of the margin.
        result = result[cuts[index] - context_left:cuts[index + 1] - context_left]
        # A zero-width unit does not provide a usable singing duration.
        # Do not invent a 10 ms sweep merely to make validation pass.
        limit = end - start
        raw_times = [(float(item.start_time), float(item.end_time)) for item in result]
        repaired_times = []
        previous = 0.0
        for item_index, (lo, hi) in enumerate(raw_times):
            if (not all(math.isfinite(value) for value in (lo, hi)) or
                    lo < -.1 or hi > limit + .1 or hi < lo):
                raise ValueError(f'Qwen 返回无效时间戳，请核对歌词与实际演唱版本（片段 {index + 1}，单位 {item_index + 1}，{lo:.3f}-{hi:.3f}，允许 0-{limit:.3f} 秒）')
            lo = max(previous, 0.0, lo)
            if lo - raw_times[item_index][0] > .08:
                raise ValueError(f'Qwen 时间戳重叠超过一个时间格（片段 {index + 1}，单位 {item_index + 1}），请核对歌词')
            hi = min(limit, max(hi, lo))
            if hi <= lo:
                raise ValueError(f'Qwen 返回零时长时间戳（片段 {index + 1}，单位 {item_index + 1}），不能生成准确滚动；请使用支持该语种的 CTC 对齐或校正时间轴')
            repaired_times.append((lo, hi))
            previous = hi
        window_items = [Word(str(item.text), lo + start, hi + start)
                        for item, (lo, hi) in zip(result, repaired_times)]
        if items and window_items and window_items[0].start < items[-1].end:
            # Separate inference windows can disagree by one 80 ms bin plus
            # the 10 ms interval used to render zero-width units. Trim only
            # that tiny overlap; larger conflicts remain errors.
            boundary = window_items[0].start
            if items[-1].end - boundary > .090001 or boundary <= items[-1].start:
                raise ValueError(f'相邻歌词片段时间重叠（片段 {index + 1}），请核对参考歌词与演唱版本')
            items[-1].end = boundary
        items.extend(window_items)
    cues, offset = [], 0
    for line_index, tokens in enumerate(token_lines):
        words = items[offset:offset + len(tokens)]
        offset += len(tokens)
        display_text = ''.join(tokens) if language in ('zh', 'yue', 'ja') else ' '.join(tokens)
        cues.append(Cue(words[0].start, words[-1].end, display_text, words,
                        words if language in ('zh', 'yue') else [],
                        (roles[line_index] if roles and line_index < len(roles) else '')))
    if not cues:
        raise ValueError('Qwen 逐字对齐没有返回有效歌词')
    return cues, f'Qwen3-ForcedAligner-0.6B ({lang_name})', 'qwen-forced-unit', lang_name


def _mms_model_files(model_dir, adapter):
    folder = Path(model_dir) / 'mms-1b-all'
    required = ('config.json', 'preprocessor_config.json', 'tokenizer_config.json',
                'vocab.json', 'model.safetensors', 'adapter.' + adapter + '.safetensors')
    if all((folder / name).is_file() and (folder / name).stat().st_size > 0 for name in required):
        return folder
    return None


_CJK_CLAUSE_STARTS = ('带给', '因为', '所以', '如果', '可是', '但是', '然而', '虽然', '却', '但', '让', '使')
def _split_long_chinese_cues(cues, max_chars=12):
    """Reflow display rows without modifying any acoustic character times.

    Keep reference word boundaries and prefer a measured phrase pause over
    balanced character counts. An interjection at a provider line break is
    carried forward, so it cannot become a delayed one-character row.
    """
    groups = []
    pending = []
    for cue in cues:
        chars = list(cue.characters or [])
        if not chars or not all('\u3400' <= char <= '\u9fff' for u in chars for char in u.text):
            if pending:
                groups.append((pending, cue.role, set()))
                pending = []
            groups.append((None, cue, set()))
            continue
        boundaries, count = set(), len(pending)
        for word in cue.words[:-1]:
            count += len(''.join(word.text.split()))
            boundaries.add(count)
        chars = pending + chars
        pending = []
        # LRC often writes the introductory "啊" at the end of the previous
        # row or on its own. Keep the unit, but show it with the next phrase.
        if chars[-1].text in ('啊', '哦', '噢'):
            pending = [chars.pop()]
        if chars:
            groups.append((chars, cue.role, boundaries))
    if pending:
        # No following phrase: keep the final interjection with its own row.
        if groups and groups[-1][0] is not None:
            groups[-1][0].extend(pending)
        else:
            groups.append((pending, '', set()))

    result = []
    for chars, role, boundaries in groups:
        if chars is None:
            result.append(role)
            continue
        parts, offset = [], 0
        while len(chars) - offset > max_chars:
            remaining = chars[offset:]
            text = ''.join(unit.text for unit in remaining)
            # Three-character phrases are valid; a fixed minimum of five
            # incorrectly joined "不要问我" to the next sung phrase.
            candidates = range(3, min(max_chars, len(remaining) - 3) + 1)
            word_cuts = [i for i in candidates if offset + i in boundaries]
            phrase_cuts = [i for i in candidates if text[i:].startswith(_CJK_CLAUSE_STARTS)]
            pause_cut = max(candidates, key=lambda i: remaining[i].start - remaining[i - 1].end)
            if word_cuts:
                split = max(word_cuts, key=lambda i: remaining[i].start - remaining[i - 1].end)
            elif remaining[pause_cut].start - remaining[pause_cut - 1].end >= .60:
                split = pause_cut
            elif phrase_cuts:
                split = min(phrase_cuts, key=lambda i: abs(i - len(remaining) / 2))
            else:
                split = min(max_chars, max(3, round(len(remaining) / 2)))
            parts.append(remaining[:split])
            offset += split
        parts.append(chars[offset:])
        for part in parts:
            text = ''.join(unit.text for unit in part)
            word = Word(text, part[0].start, part[-1].end,
                        min(unit.score for unit in part))
            result.append(Cue(part[0].start, part[-1].end, text, [word], part, role))
    return result


def _mms_ctc_align(torch, model_dir, audio, sample_rate, lines, language, device, vocal_audio=False,
                   timing_report=None, roles=None, timed_lines=None, release_audio=None):
    """Character CTC alignment for languages outside Qwen ForcedAligner."""
    adapter = MMS_LANGUAGE_ADAPTERS.get(language)
    if not adapter:
        raise ValueError('当前语言没有可用的逐字对齐适配器：' + language)
    folder = _mms_model_files(model_dir, adapter)
    if folder is None:
        raise FileNotFoundError(f'缺少 MMS {adapter} 对齐模型，请把 mms-1b-all 补充包解压到 models\\lyrics')
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    processor = AutoProcessor.from_pretrained(str(folder), local_files_only=True)
    processor.tokenizer.set_target_lang(adapter)
    # Load the shared head first, then replace it with the selected adapter.
    # Passing target_lang to from_pretrained loads its smaller head too early
    # in newer Transformers and conflicts with the shared 154-label weights.
    vocab = processor.tokenizer.get_vocab()
    blank = processor.tokenizer.pad_token_id
    if blank is None:
        blank = vocab.get('<pad>', 0)
    separator = '|' if '|' in vocab else None
    # The simplified Chinese MMS head omits uncommon characters used in
    # the reference song. These aliases only select the acoustic class; the
    # original lyric character is retained in the subtitle output.
    aliases = (_chinese_acoustic_aliases(vocab, MMS_CHINESE_ACOUSTIC_ALIASES)
               if language == 'zh' else {})
    used_aliases = {}
    chars, display_chars, plans = [], [], []
    for line in lines:
        words = []
        for raw in unicodedata.normalize('NFC', str(line)).lower().split():
            clean = []
            for char in raw:
                model_char = aliases.get(char, char) if char not in vocab else char
                if model_char in vocab and vocab[model_char] != blank:
                    clean.append((char, model_char))
                    if model_char != char:
                        used_aliases[char] = model_char
                elif unicodedata.category(char)[0] in 'LNM':
                    raise ValueError(f'MMS {adapter} 字典不支持歌词字符 {char!r}，请检查语种和歌词；请补充同音声学映射')
            if clean:
                words.append(clean)
        if not words:
            raise ValueError('存在没有有效文字的歌词行，请校正参考歌词')
        plan = []
        for word in words:
            if chars and separator:
                chars.append(separator)
                display_chars.append(separator)
            first = len(chars)
            chars.extend(model_char for _, model_char in word)
            display_chars.extend(display_char for display_char, _ in word)
            plan.append((''.join(display_char for display_char, _ in word), first, len(chars)))
        plans.append(plan)
    if not chars:
        raise ValueError(f'{language} 歌词文字不在 MMS {adapter} 字典中')
    if used_aliases:
        print('中文同音声学映射（字幕保留原字）：' + json.dumps(used_aliases, ensure_ascii=False), flush=True)
    if timing_report is not None:
        timing_report['acoustic_aliases'] = used_aliases
    # Validate the full lyric dictionary before loading/inferencing the large
    # CTC model. Unsupported text must fail before a costly audio forward pass.
    aligner = Wav2Vec2ForCTC.from_pretrained(str(folder),
                                            local_files_only=True, use_safetensors=True)
    aligner.load_adapter(adapter, local_files_only=True, use_safetensors=True)
    aligner = aligner.to(device).eval()
    logits, frame_times = _ctc_emissions(torch, processor, aligner, audio, sample_rate, device)
    ids = [vocab.get(char, blank) for char in chars]
    # LRC clocks describe another recording/version and are not phoneme
    # boundaries. Restore the global acoustic path used in 1.6.43; never
    # squeeze a character into the interval before the next provider cue.
    windows = None
    if timed_lines:
        from bisect import bisect_left
        intro_end = max(0.0, float(timed_lines[0].get('start', 0.0)) - 1.0)
        first_frame = bisect_left([lo for lo, hi in frame_times], intro_end)
        windows = [(first_frame, len(frame_times))] * len(ids)
    spans = ctc_spans(logits, ids, blank, label_windows=windows)
    if timing_report is not None:
        timing_report['provider_clock_used'] = False
    all_chars = {}
    for index, char in enumerate(display_chars):
        if char == separator:
            continue
        lo, hi = spans[index]
        model_char = chars[index]
        all_chars[index] = Word(char, frame_times[lo][0], frame_times[hi][1],
                                float(logits[lo:hi + 1, vocab[model_char]].exp().mean()))
    cues = []
    for line_index, plan in enumerate(plans):
        words, characters = [], []
        for text, first, stop in plan:
            part = [all_chars[index] for index in range(first, stop)]
            characters.extend(_merge_marks(part))
            words.append(Word(text, part[0].start, part[-1].end, min(x.score for x in part)))
        cue_start = words[0].start
        cue_end = words[-1].end
        cues.append(Cue(cue_start, cue_end, ' '.join(w.text for w in words), words, characters,
                        (roles[line_index] if roles and line_index < len(roles) else '')))
    if not cues:
        raise ValueError(f'MMS {adapter} 没有返回有效逐字时间')
    if language == 'zh':
        if vocal_audio:
            del aligner
            if device == 'cuda':
                torch.cuda.empty_cache()
            tail_checks = _refine_chinese_tail_outliers(
                cues, release_audio if release_audio is not None else audio, sample_rate,
                model_dir, device, torch)
            if timing_report is not None:
                timing_report['qwen_tail_checks'] = tail_checks
        cues = _split_long_chinese_cues(cues)
    # Measure releases on separated vocals only. Mixed-track RMS follows the
    # backing music and cannot supply a sung vowel release.
    if vocal_audio:
        report = _extend_vocal_line_ends(cues, release_audio if release_audio is not None else audio, sample_rate)
        report['audio_source'] = 'MDX vocal residual' if vocal_audio else 'original mix'
        if timing_report is not None:
            timing_report.update(report)
    return cues, f'MMS-1B ({adapter})', ('mms-ctc-sweep' if vocal_audio else 'mms-ctc-char'), qwen_language_name(language)


def _refine_chinese_tail_outliers(cues, audio, sample_rate, model_dir, device, torch):
    """Recheck a low-confidence tail stranded beyond a measured vocal pause.

    Qwen aligns only the affected phrase. Earlier units and the next line are
    never shifted. No synthetic duration is assigned when evidence disagrees.
    """
    import numpy as np
    hop = max(1, round(sample_rate * .02))
    rms = np.array([np.sqrt(np.mean(np.asarray(audio[i:i + hop], dtype=np.float64) ** 2))
                    for i in range(0, len(audio), hop)])
    step = hop / sample_rate
    checks, aligner = [], None
    for index, cue in enumerate(cues):
        units = cue.characters
        if len(units) < 2:
            continue
        last, previous = units[-1], units[-2]
        if last.score >= .10 or last.start - previous.end < 1.5:
            continue
        row = dict(line_number=index + 1, text=cue.text, old_start=last.start,
                   old_end=last.end, status='unresolved')
        checks.append(row)
        begin = max(0, int(previous.start / step))
        stop = min(len(rms), int(last.start / step))
        threshold = max(.002, float(np.max(rms[begin:min(stop, begin + 100)], initial=0)) * .12)
        quiet, boundary = 0, None
        for frame in range(begin, stop):
            quiet = quiet + 1 if rms[frame] < threshold else 0
            if quiet >= 18:
                boundary = (frame - quiet + 1) * step
                break
        if boundary is None or boundary <= previous.end or last.start - boundary < .5:
            row['reason'] = 'no-separated-vocal-pause-before-outlier'
            continue
        lower = max(0, cue.start - .25, cues[index - 1].end if index else 0)
        upper = min(len(audio) / sample_rate, boundary + .25,
                    cues[index + 1].start if index + 1 < len(cues) else len(audio) / sample_rate)
        row['audio_window'] = [lower, upper]
        try:
            if aligner is None:
                folder = _forced_aligner_dir(model_dir)
                if folder is None:
                    row['reason'] = 'qwen-forced-aligner-model-missing'
                    continue
                from qwen_asr import Qwen3ForcedAligner
                aligner = Qwen3ForcedAligner.from_pretrained(str(folder), device_map=device,
                    dtype=torch.float16 if device == 'cuda' else torch.float32)
            result = list(aligner.align(
                audio=(audio[round(lower * sample_rate):round(upper * sample_rate)], sample_rate),
                text=cue.text, language='Chinese')[0])
            if [str(u.text) for u in result] != [u.text for u in units]:
                row['reason'] = 'qwen-unit-text-mismatch'
                continue
            start = lower + float(result[-1].start_time)
            end = lower + float(result[-1].end_time)
            row['candidate_start'], row['candidate_end'] = start, end
            if (not all(math.isfinite(v) for v in (start, end)) or
                    not previous.end <= start < end <= upper or start >= boundary or
                    any(abs(lower + float(q.start_time) - old.start) > .6
                        for q, old in zip(result[:-1], units[:-1]))):
                row['reason'] = 'qwen-time-or-context-disagreement'
                continue
            last.start, last.end = start, end
            cue.words[-1].end = cue.end = end
            if len(''.join(cue.words[-1].text.split())) == len(last.text):
                cue.words[-1].start = start
            row['status'] = 'repaired'
            print(f'Qwen 尾字复核：{cue.text}；{row["old_start"]:.2f} → {start:.2f}–{end:.2f} 秒', flush=True)
        except Exception as exc:
            row['reason'] = str(exc)
    return checks


def _refine_vocal_starts(cues, audio, sample_rate):
    """Measure conservative vocal onset candidates beside CTC starts.

    CTC emission spans are quantized to the model frame clock.  On a separated
    vocal track the first emission can arrive after the actual consonant onset,
    especially when the first frame has weak energy.  Search only backwards,
    require two consecutive active frames, and never cross the previous unit's
    end.  This keeps accompaniment transients from moving a subtitle early.
    """
    import numpy as np
    hop = max(1, round(.02 * sample_rate))
    values = np.asarray(audio, dtype=np.float64)
    if values.ndim > 1:
        values = values.mean(axis=1)
    energies = np.sqrt(np.convolve(values * values, np.ones(hop) / hop, 'valid')[::hop])
    frame_sec = hop / sample_rate
    rows = []
    previous_end = 0.0
    for line_number, cue in enumerate(cues, 1):
        units = cue.characters or cue.words
        targets = []
        if cue.characters:
            offset = 0
            for word in cue.words:
                count = len(''.join(word.text.split()))
                if count and offset < len(cue.characters):
                    targets.append((offset, word, cue.characters[offset]))
                offset += count
        else:
            targets = [(index, word, word) for index, word in enumerate(cue.words)]
        line_row = dict(line_number=line_number, text=cue.text,
                        raw_start=cue.start, start=cue.start,
                        start_shift=0.0, start_method='ctc_peak',
                        start_candidate=None, start_candidate_shift=0.0,
                        start_candidates=[], start_reviewed=False)
        if not units:
            rows.append(line_row)
            continue
        word_boundary = previous_end
        for word_index, (unit_index, word, unit) in enumerate(targets):
            if unit.score < .05:
                continue
            raw = float(unit.start)
            left = max(word_boundary + .02, raw - .24)
            right = min(len(energies) * frame_sec, raw + .04)
            lo = max(0, int(math.floor(left / frame_sec)))
            hi = min(len(energies) - 1, int(math.ceil(right / frame_sec)))
            if hi <= lo:
                continue
            before = energies[max(0, lo - 12):max(1, lo - 2)]
            local = energies[lo:min(len(energies), hi + 14)]
            baseline = float(np.median(before)) if len(before) else float(np.percentile(energies, 15))
            peak = float(np.max(local)) if len(local) else 0.0
            threshold = max(.008, baseline * 2.0, peak * .12)
            candidates = []
            for frame in range(lo, hi):
                active = int(np.count_nonzero(energies[frame:min(len(energies), frame + 4)] >= threshold))
                if active >= 2:
                    candidates.append(frame)
            word_candidates = [round(frame * frame_sec, 4) for frame in candidates]
            line_row.setdefault('word_starts', []).append(dict(
                word_number=word_index + 1, text=word.text, raw_start=raw,
                candidates=word_candidates))
            if word_index == 0:
                line_row['start_candidates'] = word_candidates
            if not candidates:
                word_boundary = max(word_boundary, word.end)
                continue
            onset = candidates[0] * frame_sec
            # Do not move an already well-supported CTC onset by frame jitter.
            if onset >= raw - .02:
                continue
            onset = max(word_boundary + .02, onset)
            if onset >= raw - .02:
                continue
            # Keep CTC starts as the production boundary.  The envelope is
            # deliberately reported as a candidate until a listening review
            # confirms that the residual contains voice rather than a bleed.
            if word_index == 0:
                line_row.update(start_candidate=round(onset, 4),
                                start_candidate_shift=round(onset - raw, 4),
                                start_method='vocal_onset_candidate')
            word_boundary = max(word_boundary, word.end)
        previous_end = cue.end
        rows.append(line_row)
    return rows


def _extend_vocal_line_ends(cues, audio, sample_rate):
    """Refine vocal starts, materialize estimated sweeps, and audit them.

    RMS is a diagnostic, not singing ground truth. Sustained quiet intervals
    stop an interior sweep; uncertain releases remain explicitly unreviewed.
    Only call on separated vocals. Start changes are limited to measured,
    backwards vocal onsets and are retained in the timing audit.
    """
    import numpy as np
    start_rows = _refine_vocal_starts(cues, audio, sample_rate)
    hop = max(1, round(.02 * sample_rate))
    energies = [float(np.sqrt(np.mean(np.asarray(audio[start:start + hop], dtype=np.float64) ** 2)))
                for start in range(0, len(audio), hop)]
    frame_sec = hop / sample_rate
    rows = []
    def release(unit, limit, ratio=.15):
        begin = max(0, int(unit.start / frame_sec))
        peak_end = min(len(energies), int((unit.end + .30) / frame_sec) + 1)
        threshold = max(.001, max(energies[begin:peak_end], default=0) * ratio)
        quiet, active_end = 0, unit.end
        for frame in range(max(begin, int(unit.end / frame_sec)),
                           min(len(energies), int(limit / frame_sec))):
            if energies[frame] >= threshold:
                active_end = min(limit, (frame + 1) * frame_sec)
                quiet = 0
            else:
                quiet += 1
                if quiet >= 6:
                    return max(unit.end, active_end), True
        return max(unit.end, active_end), False
    for index, cue in enumerate(cues):
        last = cue.characters[-1] if cue.characters else cue.words[-1]
        raw_units = [Word(u.text, u.start, u.end, u.score) for u in (cue.characters or cue.words)]
        raw_line_end = raw_units[-1].end
        limit = len(audio) / sample_rate
        if index + 1 < len(cues):
            # The next lyric cue is the hard visual boundary. Do not subtract
            # an arbitrary safety gap here: it can turn a one-frame CTC tail
            # into a zero-length final karaoke span. The next cue itself is
            # left unchanged, so releases can reach its start but never cross
            # it.
            limit = min(limit, cues[index + 1].start)
        releases = {str(ratio): release(raw_units[-1], limit, ratio)
                    for ratio in (.10, .15, .25, .40)}
        candidates = {key: value[0] for key, value in releases.items()}
        confirmed = [end for end, quiet in releases.values() if quiet]
        sensitivity = max(candidates.values()) - min(candidates.values())
        found_quiet = bool(confirmed)
        # Use the earliest sustained quiet boundary supported by the vocal
        # signal; weaker thresholds include reverb. Sensitivity remains a
        # review flag, not a reason to replace a real held vowel by 0.30 s.
        onset_gaps = [b.start - a.start for a, b in zip(raw_units, raw_units[1:])]
        adjacent_boundary = (index + 1 < len(cues) and onset_gaps and
                             limit - last.start <= max(onset_gaps) + .02)
        unresolved = not found_quiet or sensitivity > .3
        if found_quiet:
            last.end = min(confirmed)
        elif adjacent_boundary:
            last.end = max(raw_units[-1].end, limit)
        else:
            last.end = raw_units[-1].end
        tail_method = ('vocal_release_conservative' if found_quiet else
                       'adjacent_acoustic_boundary' if adjacent_boundary else 'raw_peak_unresolved_release')
        cue.words[-1].end = cue.end = last.end
        details, word_details, char_offset = [], [], 0
        for word_index, word in enumerate(cue.words):
            count = len(''.join(word.text.split()))
            parts = []
            used = 0
            while cue.characters and used < count:
                parts.append(cue.characters[char_offset])
                used += len(cue.characters[char_offset].text)
                char_offset += 1
            # An internal word's last CTC peak is a label emission, not its
            # acoustic release. Audit the tail up to the following word;
            # otherwise every internal word stops while its vowel is held.
            word_raw_end = raw_units[char_offset - 1].end if parts else word.end
            word_end_method = tail_method if word_index + 1 == len(cue.words) else 'raw_ctc_peak'
            word_unresolved = unresolved if word_index + 1 == len(cue.words) else False
            word_candidates = candidates if word_index + 1 == len(cue.words) else {}
            if parts and word_index + 1 < len(cue.words):
                raw_last = raw_units[char_offset - 1]
                word_limit = cue.words[word_index + 1].start
                word_candidates = {str(ratio): release(raw_last, word_limit, ratio)[0]
                                   for ratio in (.10, .15, .25, .40)}
                word_end, quiet = release(raw_last, word_limit)
                word_sensitive = max(word_candidates.values()) - min(word_candidates.values())
                word_unresolved = word_sensitive > .3 and word_end - raw_last.end > 1.0
                word.end = raw_last.end if word_unresolved else word_end
                word_end_method = ('raw_peak_unresolved_release' if word_unresolved else
                                   'vocal_release_estimate' if quiet else 'next_word_limit_estimate')
            for char_index, unit in enumerate(parts):
                raw = raw_units[char_offset - len(parts) + char_index]
                raw_peak_end = raw.end
                target = parts[char_index + 1].start if char_index + 1 < len(parts) else word.end
                flags = ['low_confidence'] if unit.score < .05 else []
                if unit is last:
                    endpoint = cue.end
                    method = tail_method
                elif char_index + 1 == len(parts):
                    endpoint = word.end
                    method = word_end_method
                else:
                    endpoint, quiet = release(raw, target)
                    if quiet and endpoint < target - .06:
                        flags.append('quiet_inside_previous_sweep')
                        method = 'quiet_boundary_estimate'
                    else:
                        endpoint = max(raw.end, target)
                        method = 'next_ctc_onset_estimate'
                unit.end = endpoint
                details.append(dict(unit_number=len(details) + 1, text=unit.text,
                    start=unit.start, raw_peak_end=raw_peak_end, sweep_end=endpoint,
                    score=unit.score, end_method=method, flags=flags))
            if parts:
                word.end = parts[-1].end
            word_details.append(dict(word_number=word_index + 1, text=word.text,
                start=word.start, raw_peak_end=word_raw_end, sweep_end=word.end,
                score=word.score, end_method=word_end_method,
                end_candidates=word_candidates, release_unresolved=word_unresolved,
                listening_reviewed=False))
        flags = ['vocal_end_estimated']
        if unresolved:
            flags = ['vocal_release_unresolved']
        if sensitivity > .3: flags.append('end_threshold_sensitive')
        if not found_quiet: flags.append('end_limited_without_quiet')
        if any('low_confidence' in u['flags'] for u in details): flags.append('low_confidence_units')
        if any('quiet_inside_previous_sweep' in u['flags'] for u in details): flags.append('interior_quiet')
        start_row = start_rows[index] if index < len(start_rows) else {}
        rows.append(dict(line_number=index + 1, text=cue.text, start=cue.start, end=cue.end,
            raw_start=start_row.get('raw_start', cue.start), start_shift=start_row.get('start_shift', 0.0),
            start_method=start_row.get('start_method', 'ctc_peak'),
            start_candidate=start_row.get('start_candidate'),
            start_candidate_shift=start_row.get('start_candidate_shift', 0.0),
            start_candidates=start_row.get('start_candidates', []),
            raw_peak_end=raw_line_end, end_candidates=candidates,
            end_sensitivity=sensitivity, flags=flags, units=details, words=word_details,
            listening_reviewed=False))
    return dict(available=True, method='CTC peaks + vocal onset/release diagnostics',
                listening_reviewed=False, precision_verified=False, lines=rows,
                line_count=len(rows), unit_count=sum(len(row['units']) for row in rows),
                low_confidence_units=sum('low_confidence' in u['flags'] for r in rows for u in r['units']),
                unresolved_end_lines=sum('vocal_release_unresolved' in r['flags'] for r in rows),
                interior_quiet_units=sum('quiet_inside_previous_sweep' in u['flags'] for r in rows for u in r['units']),
                sensitive_end_lines=sum('end_threshold_sensitive' in r['flags'] for r in rows))


def _audit_ctc_peaks(cues):
    """Report suspect Indonesian spans without inventing ends from a music mix."""
    rows = []
    for index, cue in enumerate(cues):
        units = []
        offset = 0
        for word in cue.words:
            parts = cue.characters[offset:offset + len(word.text.replace(' ', ''))]
            offset += len(parts)
            for part_index, unit in enumerate(parts):
                flags = ['low_confidence'] if unit.score < .05 else []
                if part_index + 1 < len(parts) and parts[part_index + 1].start - unit.end > 1.0:
                    flags.append('long_gap_inside_word')
                units.append(dict(unit_number=len(units) + 1, text=unit.text, start=unit.start,
                    raw_peak_end=unit.end, sweep_end=unit.end, score=unit.score,
                    end_method='raw_ctc_peak', flags=flags))
        rows.append(dict(line_number=index + 1, text=cue.text, start=cue.start, end=cue.end,
            raw_peak_end=cue.end, end_candidates={}, end_sensitivity=0,
            flags=['raw_peaks_without_vocal_release'], units=units, listening_reviewed=False))
    return dict(available=True, method='CTC raw peaks; mixed-audio release unestimated',
        listening_reviewed=False, precision_verified=False, lines=rows,
        line_count=len(rows), unit_count=sum(len(row['units']) for row in rows),
        low_confidence_units=sum('low_confidence' in u['flags'] for row in rows for u in row['units']),
        long_gap_units=sum('long_gap_inside_word' in u['flags'] for row in rows for u in row['units']),
        interior_quiet_units=0, sensitive_end_lines=0)


def _merge_marks(characters):
    result = []
    for char in characters:
        if result and unicodedata.category(char.text).startswith('M'):
            previous = result[-1]
            result[-1] = Word(previous.text + char.text, previous.start, char.end,
                              min(previous.score, char.score))
        else:
            result.append(char)
    return result


def _ctc_emissions(torch, processor, model, audio, sample_rate, device):
    """Bound GPU memory and retain the model's exact convolution frame clock."""
    if sample_rate != 16000:
        raise ValueError('CTC 对齐需要 16 kHz 音频')
    stride, receptive = 1, 1
    for kernel, step in zip(model.config.conv_kernel, model.config.conv_stride):
        receptive += (kernel - 1) * stride; stride *= step
    # Core windows are aligned to the convolution grid; context protects
    # boundary words. Select each core frame only once.
    core = (int(20 * sample_rate) // stride) * stride
    context = (int(2 * sample_rate) // stride) * stride
    emissions, clock = [], []
    with torch.inference_mode():
        for start in range(0, len(audio), core):
            stop = min(start + core, len(audio))
            print(f'CTC 声学片段 {start // core + 1}/{math.ceil(len(audio) / core)}：{start / sample_rate:.1f}–{stop / sample_rate:.1f} 秒', flush=True)
            left, right = max(0, start - context), min(len(audio), stop + context)
            inputs = processor(audio[left:right], sampling_rate=sample_rate, return_tensors='pt')
            output = model(inputs.input_values.to(device)).logits[0].log_softmax(-1).cpu()
            centers = [left + (receptive - 1) / 2 + i * stride for i in range(output.shape[0])]
            selected = [i for i, center in enumerate(centers) if start <= center < stop]
            if selected:
                emissions.append(output[selected])
                clock.extend((max(0, (centers[i] - stride / 2) / sample_rate),
                              min(len(audio) / sample_rate, (centers[i] + stride / 2) / sample_rate))
                             for i in selected)
    if not emissions:
        raise ValueError('音频过短，无法生成 CTC 时间戳')
    return torch.cat(emissions), clock


def _normalize_line(value):
    return ''.join(char.casefold() for char in str(value) if char.isalnum())


def _ordered_text_match(expected, actual):
    """Minimum edit path, preserving repeated chorus occurrences in order.

    SequenceMatcher greedily anchors a long repeated chorus and can skip
    half a near-identical song after a few ASR insertions. Trace bytes keep
    memory smaller than a Python matrix of costs. Similarity counts exact
    matched units on the optimal edit path, not an accuracy measurement.
    """
    previous = list(range(len(actual) + 1))
    trace = [bytearray([2] * (len(actual) + 1))]
    for i, left in enumerate(expected, 1):
        row = [i]
        directions = bytearray(len(actual) + 1)
        directions[0] = 1
        for j, right in enumerate(actual, 1):
            diagonal = previous[j - 1] + (left != right)
            delete = previous[j] + 1
            insert = row[-1] + 1
            best = min(diagonal, delete, insert)
            row.append(best)
            directions[j] = 0 if diagonal == best else (1 if delete == best else 2)
        trace.append(directions)
        previous = row
    i, j = len(expected), len(actual)
    steps = []
    while i or j:
        move = trace[i][j]
        if i and j and move == 0:
            steps.append(('equal' if expected[i - 1] == actual[j - 1] else 'replace', i - 1, i, j - 1, j))
            i -= 1; j -= 1
        elif i and (not j or move == 1):
            steps.append(('delete', i - 1, i, j, j)); i -= 1
        else:
            steps.append(('insert', i, i, j - 1, j)); j -= 1
    opcodes = []
    for tag, a0, a1, b0, b1 in reversed(steps):
        if opcodes and opcodes[-1][0] == tag:
            old = opcodes[-1]
            opcodes[-1] = (tag, old[1], a1, old[3], b1)
        else:
            opcodes.append((tag, a0, a1, b0, b1))
    matches = sum(a1 - a0 for tag, a0, a1, _, _ in opcodes if tag == 'equal')
    ratio = 2 * matches / max(1, len(expected) + len(actual))
    return ratio, opcodes


def compare_lyrics(reference_lines, recognized_lines):
    reference_lines = [str(line).strip() for line in reference_lines if _normalize_line(line)]
    recognized_lines = [str(line).strip() for line in recognized_lines if _normalize_line(line)]
    expected = [_normalize_line(line) for line in reference_lines]
    actual = [_normalize_line(line) for line in recognized_lines]
    expected_text, actual_text = ''.join(expected), ''.join(actual)
    if not expected_text or not actual_text:
        return {'available': False, 'needs_review': True, 'score': 0.0,
                'reference_lines': len(expected), 'recognized_lines': len(actual),
                'recognized_text': recognized_lines, 'lines': []}
    score, opcodes = _ordered_text_match(expected_text, actual_text)
    # Map one independent transcript onto reference character ranges. Unlike
    # fixed offsets this keeps later lines aligned after an omitted verse.
    details, start = [], 0
    for number, (line, normalized) in enumerate(zip(reference_lines, expected), 1):
        end = start + len(normalized)
        segments = []
        for tag, a0, a1, b0, b1 in opcodes:
            if tag == 'insert':
                if start <= a0 < end or (a0 == end == len(expected_text)):
                    segments.append(actual_text[b0:b1])
                continue
            left, right = max(start, a0), min(end, a1)
            if left >= right or tag == 'delete':
                continue
            if tag == 'equal':
                segments.append(actual_text[b0 + left - a0:b0 + right - a0])
            else:
                lo = b0 + round((left - a0) * (b1 - b0) / (a1 - a0))
                hi = b0 + round((right - a0) * (b1 - b0) / (a1 - a0))
                segments.append(actual_text[lo:hi])
        observed = ''.join(segments)
        line_score, _ = _ordered_text_match(normalized, observed)
        details.append(dict(line_number=number, reference=line, recognized_normalized=observed,
                            score=round(line_score, 4), needs_review=line_score < 1.0))
        start = end
    return {'available': True, 'needs_review': score < .72 or any(row['needs_review'] for row in details),
            'score': round(score, 4), 'major_difference': score < .72, 'reference_lines': len(expected),
            'recognized_lines': len(actual), 'reference_chars': len(expected_text),
            'recognized_chars': len(actual_text),
            'recognized_text': recognized_lines, 'lines': details}


def repair_reference_opening(reference_lines, recognized_lines, *, title='', artist=''):
    """Recover a short missing sung prefix, without replacing LRC spellings.

    Require a close first phrase and a unique exact anchor in the independent
    transcript. No edits to later lines, timestamps, homophones or whole verses.
    Uncertain differences remain visible in compare_lyrics for human review.
    """
    lines = list(reference_lines)
    if not lines or not recognized_lines:
        return lines, []
    expected = _normalize_line(lines[0])
    actual = _normalize_line(recognized_lines[0])
    if len(expected) < 6 or len(actual) < 6:
        return lines, []
    score, ops = _ordered_text_match(expected, actual)
    first = ops[0] if ops else None
    if not first or first[0] != 'insert' or first[1] != 0:
        return lines, []
    prefix = actual[first[3]:first[4]]
    anchor = ops[1] if len(ops) > 1 else None
    if (not 1 <= len(prefix) <= 4 or not re.fullmatch(r'[\u3400-\u9fff]+', prefix)
            or not anchor or anchor[0] != 'equal' or anchor[2]-anchor[1] < 4):
        return lines, []
    observed = actual[len(prefix):len(prefix)+len(expected)]
    local_score, _ = _ordered_text_match(expected, observed)
    exact_anchor = expected[:anchor[2]]
    if local_score < .85 or actual.count(exact_anchor) != 1:
        return lines, []
    if prefix in {_normalize_line(title), _normalize_line(artist)}:
        return lines, []
    raw = str(recognized_lines[0]).strip()
    positions = [i for i,c in enumerate(raw) if c.isalnum()]
    if len(positions) <= len(prefix) or any(not c.isalnum() and not c.isspace()
            for c in raw[:positions[len(prefix)]]):
        return lines, []
    # Reject credit/intro patterns even if their suffix happens to match.
    if any(label in prefix for label in ('作词','作曲','演唱','歌手','出品','编曲','字幕','歌词','谢谢','感谢','观看')):
        return lines, []
    lines[0] = prefix + lines[0]
    return lines, [dict(line_number=1,before=reference_lines[0],after=lines[0],
                       inserted=prefix,recognized=recognized_lines[0],
                       reason='独立识别首句与参考有唯一连续锚点，补回参考缺失的开头；重新进行声学对齐')]


def group_words(words, max_line_chars=36, pause_seconds=0.8):
    """Split aligned words at musical pauses, then enforce the line width."""
    limit = max(12, int(max_line_chars))
    groups = []
    current = []
    for word in words:
        if current:
            gap = max(0.0, float(word.start) - float(current[-1].end))
            length = sum(len(item.text) for item in current) + len(current) - 1
            if gap >= pause_seconds or length + 1 + len(word.text) > limit:
                groups.append(current)
                current = []
        current.append(word)
    if current:
        groups.append(current)
    return [Cue(group[0].start, group[-1].end, ' '.join(w.text for w in group), group) for group in groups if group]


def split_single_transcript(words, characters, max_line_chars=36, pause_seconds=0.8):
    """Split one ASR transcript while preserving its per-character spans."""
    groups = group_words(words, max_line_chars, pause_seconds)
    cues, char_offset = [], 0
    for group in groups:
        char_count = sum(len(''.join(word.text.split())) for word in group.words)
        cue_chars = characters[char_offset:char_offset + char_count]
        if len(cue_chars) != char_count:
            raise ValueError('单行歌词分句时无法保持逐字时间对应')
        cues.append(Cue(group.start, group.end, group.text, group.words, cue_chars))
        char_offset += char_count
    if char_offset != len(characters):
        raise ValueError('单行歌词分句时无法覆盖全部逐字时间')
    return cues


def semantic_groups(words, lines, max_line_chars=36):
    """Apply ASR-provided lyric line breaks to already aligned words.

    Qwen3-ASR can return newlines when prompted for semantic lyric
    segmentation.  Keep those boundaries whenever the number of recognized
    words agrees with the aligned stream; a pause/width fallback handles
    models or recordings that do not emit reliable newlines.
    """
    expected = [line for line in lines if line]
    counts = [len(line) for line in expected]
    # A single returned line means the decoder did not emit semantic breaks;
    # use acoustic pauses/width in that case instead of putting the whole song
    # into one ASS event.
    if len(expected) <= 1 or sum(counts) != len(words):
        return group_words(words, max_line_chars, 0.8)
    result, offset = [], 0
    for count in counts:
        group = words[offset:offset + count]
        offset += count
        if not group:
            continue
        # A model line can be unusually long; preserve its semantic boundary
        # and let ASS wrap only when the configured display width is exceeded.
        result.append(Cue(group[0].start, group[-1].end, ' '.join(w.text for w in group), group))
    return result or group_words(words, max_line_chars)


def transcript_lines(text, vocab):
    """Normalize Qwen text while retaining newline sentence boundaries."""
    rows = []
    for raw in re.split(r'\r?\n+', str(text)):
        tokens = []
        for token in raw.split():
            chars = ''.join(c.lower() for c in token if c.lower() in vocab)
            if chars:
                tokens.append(chars)
        if tokens:
            rows.append(tokens)
    return rows

def ctc_spans(logits, ids, blank, *, label_windows=None, background_after=()):
    """CTC alignment with free background before/after the lyric transcript.

    Untranscribed speech/music in a video outro must not pull the last word
    into the outro merely because that audio is not predicted as CTC blank.
    """
    import torch
    frames, labels = logits.shape[0], len(ids)
    states = 2 * labels + 1
    neg_inf = torch.tensor(float('-inf'))
    extended = torch.full((states,), blank, dtype=torch.long)
    extended[1::2] = torch.tensor(ids, dtype=torch.long)
    trellis = torch.full((frames, states), neg_inf)
    background = logits.max(dim=-1).values
    free_states = [2 * (position + 1) for position in background_after]
    windows = None
    if label_windows is not None:
        if len(label_windows) != labels:
            raise ValueError('CTC 时间窗口数量与歌词单位不一致')
        windows = torch.tensor(label_windows, dtype=torch.long)
    trellis[0, 0] = background[0]
    if states > 1:
        trellis[0, 1] = logits[0, extended[1]]
        if windows is not None and not windows[0, 0] <= 0 < windows[0, 1]:
            trellis[0, 1] = neg_inf
    skip = torch.zeros(states, dtype=torch.bool)
    if states > 2:
        skip[2:] = (extended[2:] != blank) & (extended[2:] != extended[:-2])
    for t in range(1, frames):
        emission = logits[t, extended].clone()
        emission[0] = background[t]
        emission[-1] = background[t]
        if free_states:
            emission[free_states] = background[t]
        if windows is not None:
            permitted = (windows[:, 0] <= t) & (t < windows[:, 1])
            emission[1::2] = torch.where(permitted, emission[1::2], neg_inf)
        previous = trellis[t - 1]
        best = torch.maximum(previous, torch.cat((neg_inf.reshape(1), previous[:-1])))
        if states > 2:
            skip_scores = torch.cat((torch.full((2,), float('-inf')), previous[:-2]))
            best = torch.where(skip, torch.maximum(best, skip_scores), best)
        trellis[t] = best + emission
    state = int(torch.argmax(trellis[-1, states - 2:]).item()) + states - 2
    if not torch.isfinite(trellis[-1, state]):
        raise ValueError('CTC 对齐无法覆盖全部歌词')
    path = []
    for t in range(frames - 1, 0, -1):
        path.append((t, state))
        previous = trellis[t - 1]
        candidates, transitions = [previous[state]], [state]
        if state > 0:
            candidates.append(previous[state - 1]); transitions.append(state - 1)
        if state > 1 and skip[state]:
            candidates.append(previous[state - 2]); transitions.append(state - 2)
        state = transitions[int(torch.argmax(torch.stack(candidates)).item())]
    path.append((0, state))
    spans = {}
    for frame, current_state in reversed(path):
        if current_state % 2:
            position = current_state // 2
            span = spans.setdefault(position, [frame, frame])
            span[1] = frame
    if len(spans) != labels:
        raise ValueError('CTC 对齐无法覆盖全部歌词文字')
    return spans


def _indonesian_ctc_windows(chars, normalized_lines, chunks, frame_clock):
    """Constrain each complete word to its independently recognized audio block.

    Two seconds of margin retain words sung across a 30-second edge. Free
    background between lyric lines prevents instrumental interludes from
    dragging a line's final letters towards the following chorus.
    """
    from bisect import bisect_left
    words = ''.join(chars).split()
    cuts = _chunk_token_boundaries(words, chunks) if len(chunks) > 1 else [0, len(words)]
    centers = [(lo + hi) / 2 for lo, hi in frame_clock]
    word_windows = []
    for index, chunk in enumerate(chunks):
        lo = bisect_left(centers, max(0, chunk['start'] - 2))
        hi = bisect_left(centers, chunk['end'] + 2)
        word_windows.extend([(lo, hi)] * (cuts[index + 1] - cuts[index]))
    windows, word_index = [], 0
    for char in chars:
        windows.append((0, len(frame_clock)) if char == ' ' else word_windows[word_index])
        if char == ' ':
            word_index += 1
    ends, offset = [], 0
    for line in normalized_lines[:-1]:
        offset += len(line)
        # The intervening word delimiter must remain present in the path.
        ends.append(offset)
        offset += 1
    return windows, ends


def main(request_path, output_path):
    request = json.loads(Path(request_path).read_text(encoding='utf-8'))
    if request.get('schema') != SCHEMA: raise ValueError('歌词 worker schema 不匹配')
    import torch
    import soundfile as sf
    model_dir = Path(request['model_dir'])
    audio, sample_rate = sf.read(request['audio'], dtype='float32')
    if getattr(audio, 'ndim', 1) > 1: audio = audio.mean(axis=1)
    device = _device(torch, request.get('engine', 'auto'))
    recognizer = request.get('asr_model', 'qwen')
    if recognizer == 'firered':
        # Explicit resource path: isolated sidecar removes the bundle directory.
        import importlib.util
        spec = importlib.util.spec_from_file_location('firered_lyrics', _resource_dir / 'firered_lyrics.py')
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        data = adapter.recognize_firered(request, audio, sample_rate, device)
        project = LyricProject(data['source'], data['duration'],
            [Cue(c['start'], c['end'], c['text'], [Word(**w) for w in c['words']]) for c in data['cues']],
            language=data['language'], engine=data['engine'], timing=data['timing'],
            lyric_verification=data['lyric_verification'])
        project.validate(require_words=True)
        Path(output_path).write_text(json.dumps(asdict(project),ensure_ascii=False,indent=2),encoding='utf-8')
        return
    if recognizer != 'qwen':
        raise ValueError('未知歌词识别模型：' + str(recognizer))
    from transformers import AutoProcessor, AutoModelForCTC
    from qwen_asr import Qwen3ASRModel
    print(f'歌词 worker：设备={device}；请求语言={request.get("asr_language", "id")}；前处理={request.get("audio_preprocess", "original mix")}', flush=True)
    print(f'运行库：Python {sys.version.split()[0]}；PyTorch {getattr(torch, "__version__", "unknown")}；CUDA {getattr(torch.version, "cuda", "unknown")}', flush=True)
    if device == 'cuda':
        print(f'显卡：{torch.cuda.get_device_name(0)}', flush=True)
    mode = request.get('mode', 'transcribe')
    reference_lines = request.get('reference_lines')
    role_labels = []
    verification = {}
    if mode == 'align':
        if not reference_lines and request.get('project'):
            reference_lines = [cue['text'] for cue in request['project'].get('cues', [])]
            role_labels = [str(cue.get('role', '')) for cue in request['project'].get('cues', [])]
        if not isinstance(reference_lines, list) or not reference_lines:
            raise ValueError('歌词对齐模式需要参考歌词行')
        source_engine = request.get('reference_name', '歌词参考文本')
        print('加载 Qwen 独立识别模型…', flush=True)
        qwen, qwen_name = _load_qwen(torch, Qwen3ASRModel, model_dir, device)
        recognized_lines, detected_language, recognized_chunks = _recognize_chunks(
            qwen, audio, sample_rate,
            '请仅转录音频中实际听到的歌词，按演唱短句换行，不要添加解释。', request.get('asr_language', 'id'))
        if not recognized_lines:
            raise ValueError('Qwen 独立识别未返回歌词，无法核对参考歌词')
        reference_lines, parsed_roles = _clean_reference_lines(reference_lines)
        # Project JSON already carries role metadata.  Reference text is
        # usually stored without the visible prefix, so do not overwrite
        # those labels with the empty values returned by the cleaner.
        if len(role_labels) < len(parsed_roles):
            role_labels.extend([''] * (len(parsed_roles) - len(role_labels)))
        role_labels = [parsed or role_labels[index]
                       for index, parsed in enumerate(parsed_roles)]
        original_verification = compare_lyrics(reference_lines, recognized_lines)
        reference_lines, repairs = repair_reference_opening(reference_lines, recognized_lines,
            title=request.get('title',''), artist=request.get('artist',''))
        verification = compare_lyrics(reference_lines, recognized_lines)
        if repairs:
            verification['reference_repairs'] = repairs
            verification['reference_before_repair'] = original_verification
            verification['needs_review'] = True
            print('参考歌词缺字修正：' + json.dumps(repairs, ensure_ascii=False), flush=True)
            # Provider's first timestamp described the truncated phrase. It
            # cannot exclude the recovered prefix from acoustic alignment.
            request['reference_timed_lines'] = None
        if role_labels:
            verification['reference_role_labels'] = role_labels
        print(f'独立歌词核对：相似度={verification.get("score", 0):.1%}；需复核={verification.get("needs_review", False)}', flush=True)
        verification.update(recognizer=qwen_name, reference_name=source_engine,
                            asr_language=detected_language, audio_track=1,
                            recognized_audio_chunks=recognized_chunks,
                            audio_preprocess=request.get('audio_preprocess', 'original mix'))
        if 'qwen' in locals():
            del qwen
            import gc
            gc.collect()
            if device == 'cuda': torch.cuda.empty_cache()
    else:
        qwen, qwen_name = _load_qwen(torch, Qwen3ASRModel, model_dir, device)
        reference_lines, detected_language, recognized_chunks = _recognize_chunks(qwen, audio, sample_rate,
            '请识别歌曲歌词，并在每一行歌词结束处换行；不要添加解释。',
            request.get('asr_language', 'id'))
        source_engine = qwen_name
        del qwen
        import gc
        gc.collect()
        if device == 'cuda': torch.cuda.empty_cache()
    if mode != 'align':
        reference_lines, parsed_roles = _clean_reference_lines(reference_lines)
        role_labels = [parsed or (role_labels[index] if index < len(role_labels) else '')
                       for index, parsed in enumerate(parsed_roles)]
    if not reference_lines:
        raise ValueError('没有有效歌词行')
    language = detected_language if request.get('asr_language', 'id') == 'auto' else request.get('asr_language', 'id')
    print(f'逐字对齐开始：语言={language}；歌词行数={len(reference_lines)}', flush=True)
    print(f'识别模型：{qwen_name}；检测语言={detected_language}；实际对齐语言={language}；参考行数={len(reference_lines)}', flush=True)
    if language == 'yue':
        cues, align_engine, timing, language_name = _qwen_forced_align(
            torch, model_dir, audio, sample_rate,
            reference_lines, language, device, recognized_chunks, role_labels)
        project = LyricProject(request['source'], float(request['duration']), cues,
            language=language_name, engine=f'{source_engine} + {align_engine}', timing=timing,
            lyric_verification=verification)
        project.validate(require_words=True)
        Path(output_path).write_text(json.dumps(asdict(project), ensure_ascii=False, indent=2), encoding='utf-8')
        return
    if language in MMS_LANGUAGE_ADAPTERS:
        timing_report = {}
        alignment_audio = audio
        if language == 'zh' and request.get('alignment_audio'):
            alignment_audio, alignment_rate = sf.read(request['alignment_audio'], dtype='float32')
            if alignment_rate != sample_rate or len(alignment_audio) != len(audio):
                raise ValueError('原唱对齐音频和人声尾音音频的采样时钟不一致')
            if getattr(alignment_audio, 'ndim', 1) > 1:
                alignment_audio = alignment_audio.mean(axis=1)
        cues, align_engine, timing, language_name = _mms_ctc_align(
            torch, model_dir, alignment_audio, sample_rate, reference_lines, language, device,
            vocal_audio=request.get('audio_preprocess') == 'MDX vocal residual',
            timing_report=timing_report, roles=role_labels,
            timed_lines=request.get('reference_timed_lines'), release_audio=audio)
        acoustic_aliases = timing_report.pop('acoustic_aliases', {})
        if timing_report:
            verification['timing_audit'] = timing_report
        low_confidence = sum(unit.score < .05 for cue in cues for unit in cue.characters)
        if low_confidence:
            verification['alignment_warning'] = (
                f'CTC 有 {low_confidence} 个低置信度文字单位，请试听复核；'
                '模型分数与文本相似度都不是时间戳准确率。')
            verification['alignment_low_confidence_units'] = low_confidence
        if language == 'zh':
            verification['acoustic_aliases'] = acoustic_aliases
        project = LyricProject(request['source'], float(request['duration']), cues,
            language=language_name, engine=f'{source_engine} + {align_engine}', timing=timing,
            lyric_verification=verification)
        project.validate(require_words=True)
        Path(output_path).write_text(json.dumps(asdict(project), ensure_ascii=False, indent=2), encoding='utf-8')
        return
    if language != 'id':
        raise ValueError(f'未安装语言 {language} 的逐字对齐适配器，请安装对应模型补充包')
    align_dir = model_dir / 'wav2vec2-large-xlsr-indonesian'
    processor = AutoProcessor.from_pretrained(str(align_dir))
    print('加载印尼语 CTC 对齐模型…', flush=True)
    aligner = AutoModelForCTC.from_pretrained(str(align_dir)).to(device).eval()
    logits, frame_clock = _ctc_emissions(torch, processor, aligner, audio, sample_rate, device)
    vocab = processor.tokenizer.get_vocab()
    print('CTC 声学推理完成，开始逐字路径计算…', flush=True)
    semantic_lines = []
    normalized_lines = []
    for line in reference_lines:
        line_words = []
        for token in line.split():
            normalized = ''.join(char.lower() for char in token if char.lower() in vocab)
            if normalized:
                line_words.append(normalized)
        if line_words:
            semantic_lines.append(line_words)
            normalized_lines.append(' '.join(line_words))
    if not normalized_lines:
        raise ValueError('歌词文字无法映射到印尼语对齐字典')
    text = ' '.join(normalized_lines)
    blank = processor.tokenizer.pad_token_id
    if blank is None: blank = vocab.get('[PAD]', 0)
    # The Indonesian CTC tokenizer uses `|` for a word separator.  Aligning a
    # literal space to the PAD/blank token makes the first word absorb most of
    # the song, which was the timing error seen in generated YN10001.ass.
    chars = [c for c in text.lower() if c in vocab or c == ' ']
    ids = [vocab.get('|' if c == ' ' else c, blank) for c in chars]
    if not ids or any(c != ' ' and c not in vocab for c in chars):
        raise ValueError('印尼语对齐文本无法映射到 CTC 字典')
    windows, line_ends = _indonesian_ctc_windows(chars, normalized_lines, recognized_chunks, frame_clock)
    print('按 Qwen 独立片段约束 CTC；歌词行间允许间奏背景', flush=True)
    spans = ctc_spans(logits, ids, blank, label_windows=windows, background_after=line_ends)
    frames = logits.shape[0]
    seconds = len(audio) / sample_rate
    words, characters, start = [], [], 0
    for position, token in enumerate(chars):
        if token != ' ':
            lo = frame_clock[spans[position][0]][0]
            hi = frame_clock[spans[position][1]][1]
            confidence = float(logits[spans[position][0]:spans[position][1] + 1, ids[position]].exp().mean())
            characters.append(Word(token, max(0, lo), min(seconds, hi), confidence))
    for end, token in enumerate(chars + [' ']):
        if token == ' ' or end == len(chars):
            word = ''.join(chars[start:end]).strip()
            if word:
                lo = frame_clock[spans.get(start, [0])[0]][0]
                hi = frame_clock[spans.get(max(start, end-1), [frames-1, frames-1])[1]][1]
                word_scores = [unit.score for unit in characters if lo <= unit.start < hi]
                words.append(Word(word, max(0, lo), min(seconds, hi), min(word_scores, default=0.0)))
            start = end + 1
    if mode != 'align' and len(semantic_lines) == 1:
        cues = split_single_transcript(words, characters, request.get('max_line_chars', 36))
        if len(cues) <= 1 and len(words) > request.get('max_line_chars', 36):
            raise ValueError('ASR 未识别出歌词行边界，请导入 LRC/TXT 参考歌词再对齐')
        semantic_lines = []
    else:
        cues = []
    offset, char_offset = 0, 0
    for line in semantic_lines:
        count = len(line)
        group = words[offset:offset + count]
        offset += count
        if group:
            line_text = ' '.join(w.text for w in group)
            char_count = len(line_text.replace(' ', ''))
            line_chars = characters[char_offset:char_offset + char_count]
            char_offset += char_count
            cues.append(Cue(group[0].start, group[-1].end, line_text, group, line_chars,
                            role_labels[len(cues)] if len(cues) < len(role_labels) else ''))
    vocal_audio = request.get('audio_preprocess') == 'MDX vocal residual'
    audit = _extend_vocal_line_ends(cues, audio, sample_rate) if vocal_audio else _audit_ctc_peaks(cues)
    verification['timing_audit'] = audit
    low_confidence = sum(unit.score < .05 for cue in cues for unit in cue.characters)
    if low_confidence or audit.get('long_gap_units') or audit.get('unresolved_end_lines'):
        verification['alignment_warning'] = (f'印尼语 CTC 有 {low_confidence} 个低置信度字母；'
            f'{audit.get("long_gap_units", 0)} 处词内长停顿；'
            f'{audit.get("unresolved_end_lines", 0)} 行唱声终点不确定，已保留 CTC 峰值。请试听校正。')
        verification['alignment_low_confidence_units'] = low_confidence
    # Calibrate the complete Indonesian CTC timeline to the player's measured
    # clock.  Apply this after the acoustic audit so the audit still exposes
    # the raw model boundaries while the exported project/ASS uses the
    # corrected sentence, word, and character timestamps.
    timing_offset = float(request.get('timing_offset', DEFAULT_ID_TIMING_OFFSET_SECONDS))
    if abs(timing_offset) > 1e-9:
        cues = apply_timing_offset(cues, timing_offset, float(request['duration']))
        verification['timing_offset_seconds'] = timing_offset
        print(f'播放时钟校正：所有歌词句/词/字 {timing_offset:+.3f} 秒', flush=True)
    print(f'印尼语对齐完成：{len(cues)} 行；低置信度字母 {low_confidence}', flush=True)
    project = LyricProject(request['source'], float(request['duration']), cues,
        language='Indonesian', engine=f'{source_engine} + Indonesian CTC', timing='ctc-vocal-sweep' if vocal_audio else 'ctc-peaks',
        lyric_verification=verification)
    project.validate(require_words=True)
    Path(output_path).write_text(json.dumps(asdict(project), ensure_ascii=False, indent=2), encoding='utf-8')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--request', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try: main(args.request, args.output)
    except Exception as exc:
        print(str(exc), file=sys.stderr); raise
