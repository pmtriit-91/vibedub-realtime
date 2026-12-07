"""
vibedub/pause_tags.py — Pause Tags (`[nghỉ Ns]`), Markup Cleaner & SDH Emotion Cue Mapper

Vendored and adapted from CIT Voice Studio (`vieneu_utils/pause_tags.py`, Apache-2.0 License).
1. Parses `[nghỉ 2s]`, `[nghỉ 500ms]`, `[pause 1.5s]` into `(segment_text, pause_seconds)` pairs so TTS
   synthesizes each speech segment cleanly and inserts exact zero-filled silence externally.
2. Strips HTML / ASS / Markdown markup (`<i>`, `<b>`, `{\\an8}`, `**text**`, `*text*`, `` `code` ``)
   before TTS without touching VieNeu emotion cues (`[cười]`, `[thở dài]`, `[hắng giọng]`) or `[nghỉ ...]`.
3. Maps multi-language SDH cues (`[laughs]`, `[sighs]`, `[clears throat]`, `(笑い)`, `(ため息)`, `(咳払い)`)
   directly into VieNeu-TTS v3 Turbo native inline vocal cues (`[cười]`, `[thở dài]`, `[hắng giọng]`).
"""

from __future__ import annotations

import re

DEFAULT_PAUSE_S = 1.0
MAX_PAUSE_S = 10.0

_TAG_RE = re.compile(r"\[\s*(?:nghỉ|nghi|pause)(?![^\W\d_])([^\]]*)\]", re.IGNORECASE)
_ARG_RE = re.compile(
    r"^\s*(\d+(?:[.,]\d+)?)\s*(ms|s|giây|giay|sec|seconds?)?\s*$", re.IGNORECASE
)

_HTML_ASS_RE = re.compile(r"<(?!\|emotion_\d+\|>)[^>]+>|\{\\[^}]+\}")
_MD_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*|__([^_]+)__")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)|(?<!\w)_([^_\n]+)_(?!\w)")
_MD_CODE_RE = re.compile(r"`([^`]+)`")

# SDH vocal action cues across EN / JA / ZH / RU -> VieNeu v3 Turbo native cues
_SDH_CUE_RULES: list[tuple[re.Pattern, str]] = [
    (
        re.compile(
            r"[\[\(（【]\s*(?:laughs?|laughing|laughter|chuckles?|giggles?|snickers?|cackles?|ha\s*ha|"
            r"笑い|笑う|笑|くすくす|ふふ|ハハ|大笑|轻笑|笑声|сме[её]тся|смех|хихикает)\s*[\]\)）】]",
            re.IGNORECASE,
        ),
        "[cười]",
    ),
    (
        re.compile(
            r"[\[\(（【]\s*(?:sighs?|sighing|exhales?|groans?|deep\s+breath|"
            r"ため息|溜息|はぁ|叹气|叹了口气|вздыхает|вздох)\s*[\]\)）】]",
            re.IGNORECASE,
        ),
        "[thở dài]",
    ),
    (
        re.compile(
            r"[\[\(（【]\s*(?:clears?\s+throat|clearing\s+throat|coughs?|coughing|ahem|"
            r"咳払い|せき払い|咳|清嗓子|咳嗽|кашляет|прочищает\s+горло|кхе)\s*[\]\)）】]",
            re.IGNORECASE,
        ),
        "[hắng giọng]",
    ),
]


def parse_pause(arg: str) -> float:
    """Parse argument after `nghỉ`/`pause` into clamped seconds. Invalid syntax -> 0.0."""
    if not arg.strip():
        return DEFAULT_PAUSE_S
    m = _ARG_RE.match(arg)
    if not m:
        return 0.0
    value = float(m.group(1).replace(",", "."))
    if (m.group(2) or "").lower() == "ms":
        value /= 1000.0
    return min(max(value, 0.0), MAX_PAUSE_S)


def has_pause_tags(text: str) -> bool:
    return bool(text) and _TAG_RE.search(text) is not None


def split_pauses(text: str) -> list[tuple[str, float]]:
    """Split `text` into `[(segment_text, pause_after_s), ...]`. No tags -> `[(text, 0.0)]`."""
    if not text:
        return [("", 0.0)]
    out: list[tuple[str, float]] = []
    pos = 0
    for m in _TAG_RE.finditer(text):
        seg = text[pos : m.start()].strip()
        pause = parse_pause(m.group(1))
        if not seg and out:
            prev_seg, prev_pause = out[-1]
            out[-1] = (prev_seg, min(prev_pause + pause, MAX_PAUSE_S))
        else:
            out.append((seg, pause))
        pos = m.end()
    tail = text[pos:].strip()
    if tail or not out:
        out.append((tail, 0.0))
    return out


def extract_sdh_inline_cue(raw_text: str) -> tuple[str, str]:
    """
    Extract SDH vocal cues (`[laughs]`, `(笑い)`, `[sighs]`, `(ため息)`, `[clears throat]`, `(咳払い)`)
    from subtitle text and return `(cleaned_text_without_sdh_tag, mapped_vieneu_cue)`.
    """
    if not raw_text:
        return "", ""
    detected_cue = ""
    cleaned = raw_text
    for rx, cue_tok in _SDH_CUE_RULES:
        if rx.search(cleaned):
            if not detected_cue:
                detected_cue = cue_tok
            cleaned = rx.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, detected_cue


def clean_tts_markup(text: str) -> str:
    """
    Strip HTML tags (`<i>`, `<b>`, `<font>`), ASS overrides (`{\\an8}`), and Markdown (`**bold**`, `*italic*`, `` `code` ``)
    before sending text to TTS while preserving VieNeu cues (`[cười]`, `[thở dài]`, `[hắng giọng]`, `[nghỉ Ns]`, `<|emotion_k|>`).
    """
    if not text:
        return ""
    s = (
        text.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
    )
    s = _HTML_ASS_RE.sub("", s)
    s = _MD_CODE_RE.sub(r"\1", s)
    s = _MD_BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", s)
    s = _MD_ITALIC_RE.sub(lambda m: m.group(1) or m.group(2) or "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
