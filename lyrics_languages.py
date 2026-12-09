"""Qwen3-ASR language codes shared by the GUI, CLI and worker."""

# The UI uses stable short codes while the bundled Qwen SDK requires these
# canonical language names.  Keep this table in one place so the three entry
# points cannot silently disagree.
QWEN_LANGUAGE_OPTIONS = (
    ("自动检测", "auto", None),
    ("中文（Chinese）", "zh", "Chinese"),
    ("英语（English）", "en", "English"),
    ("粤语（Cantonese）", "yue", "Cantonese"),
    ("阿拉伯语（Arabic）", "ar", "Arabic"),
    ("德语（German）", "de", "German"),
    ("法语（French）", "fr", "French"),
    ("西班牙语（Spanish）", "es", "Spanish"),
    ("葡萄牙语（Portuguese）", "pt", "Portuguese"),
    ("印尼语（id）", "id", "Indonesian"),
    ("意大利语（Italian）", "it", "Italian"),
    ("韩语（Korean）", "ko", "Korean"),
    ("俄语（Russian）", "ru", "Russian"),
    ("泰语（Thai）", "th", "Thai"),
    ("越南语（Vietnamese）", "vi", "Vietnamese"),
    ("日语（Japanese）", "ja", "Japanese"),
    ("土耳其语（Turkish）", "tr", "Turkish"),
    ("印地语（Hindi）", "hi", "Hindi"),
    ("马来语（Malay）", "ms", "Malay"),
    ("荷兰语（Dutch）", "nl", "Dutch"),
    ("瑞典语（Swedish）", "sv", "Swedish"),
    ("丹麦语（Danish）", "da", "Danish"),
    ("芬兰语（Finnish）", "fi", "Finnish"),
    ("波兰语（Polish）", "pl", "Polish"),
    ("捷克语（Czech）", "cs", "Czech"),
    ("菲律宾语（Filipino）", "tl", "Filipino"),
    ("波斯语（Persian）", "fa", "Persian"),
    ("希腊语（Greek）", "el", "Greek"),
    ("罗马尼亚语（Romanian）", "ro", "Romanian"),
    ("匈牙利语（Hungarian）", "hu", "Hungarian"),
    ("马其顿语（Macedonian）", "mk", "Macedonian"),
)

QWEN_LANGUAGE_CODES = tuple(code for _, code, _ in QWEN_LANGUAGE_OPTIONS)
QWEN_LANGUAGE_NAMES = {code: name for _, code, name in QWEN_LANGUAGE_OPTIONS}
QWEN_LANGUAGE_LABELS = {code: label for label, code, _ in QWEN_LANGUAGE_OPTIONS}

# Qwen3-ForcedAligner-0.6B is a separate model from Qwen3-ASR.  These are
# the only language names accepted by the released aligner checkpoint.
QWEN_FORCED_ALIGNER_LANGUAGES = {
    'zh': 'Chinese', 'en': 'English', 'yue': 'Cantonese',
    'fr': 'French', 'de': 'German', 'it': 'Italian',
    'ja': 'Japanese', 'ko': 'Korean', 'pt': 'Portuguese',
    'ru': 'Russian', 'es': 'Spanish',
}

MMS_LANGUAGE_ADAPTERS = {
    'zh': 'cmn-script_simplified',
    'en': 'eng', 'fr': 'fra', 'de': 'deu', 'it': 'ita', 'ja': 'jpn',
    'ko': 'kor', 'pt': 'por', 'ru': 'rus', 'es': 'spa',
    'ar': 'ara', 'th': 'tha', 'vi': 'vie', 'tr': 'tur', 'hi': 'hin',
    'ms': 'zlm', 'nl': 'nld', 'sv': 'swe', 'da': 'dan', 'fi': 'fin',
    'pl': 'pol', 'cs': 'ces', 'tl': 'tgl', 'fa': 'fas', 'el': 'ell',
    'ro': 'ron', 'hu': 'hun', 'mk': 'mkd',
}

# MMS Chinese adapters do not contain every Unicode CJK character. These
# same-pronunciation classes are used only for acoustic CTC alignment; the
# original lyric character remains in the exported ASS/JSON text.
MMS_CHINESE_ACOUSTIC_ALIASES = {
    '掀': '先',
    '遨': '敖',
    '窒': '至',
}

SUBTITLE_LANGUAGE_CODES = dict(zip(
    ('zh', 'en', 'yue', 'ar', 'de', 'fr', 'es', 'pt', 'id', 'it', 'ko', 'ru', 'th', 'vi',
     'ja', 'tr', 'hi', 'ms', 'nl', 'sv', 'da', 'fi', 'pl', 'cs', 'tl', 'fa', 'el', 'ro', 'hu', 'mk'),
    ('zho', 'eng', 'yue', 'ara', 'deu', 'fra', 'spa', 'por', 'ind', 'ita', 'kor', 'rus', 'tha', 'vie',
     'jpn', 'tur', 'hin', 'msa', 'nld', 'swe', 'dan', 'fin', 'pol', 'ces', 'fil', 'fas', 'ell', 'ron', 'hun', 'mkd')))


def subtitle_language_code(name):
    code = next((code for code, language in QWEN_LANGUAGE_NAMES.items() if language == name), '')
    return SUBTITLE_LANGUAGE_CODES.get(code, 'und')

def alignment_backend(code):
    qwen_language_name(code)
    if code == 'auto': return 'auto', ''
    if code == 'id': return 'ctc', 'wav2vec2-large-xlsr-indonesian'
    if code == 'zh':
        return 'mms', 'mms-1b-all (cmn-script_simplified)'
    if code == 'yue':
        return 'qwen', 'Qwen3-ForcedAligner-0.6B'
    return 'mms', 'mms-1b-all'


def qwen_language_name(code):
    """Return the SDK language name, or None for automatic detection."""
    try:
        return QWEN_LANGUAGE_NAMES[code]
    except KeyError as exc:
        raise ValueError(f"Qwen 不支持识别语言代码：{code}") from exc
