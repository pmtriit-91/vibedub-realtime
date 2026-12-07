# vibedub/lookahead_engine.py — DB-First VOD Zero-Delay Backbone, Global Cast Clustering, FLAC State-Machine & PTS Scheduler (v5.0)
from __future__ import annotations

import asyncio
import base64
import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Awaitable, Callable, Optional

import numpy as np

from .asr import ASRResult
from .audio_analysis import AcousticProfile, analyze_utterance
from .config import EMOTION_LABELS_VI
from .dub_cache import (
    DubCache,
    VODCastRecord,
    VODMediaRecord,
    VODSegmentRecord,
    build_segment_key,
    encode_ref_codes_blob,
    normalize_media_key,
    quantize_speed_bucket,
)
from .pause_tags import extract_sdh_inline_cue
from .pipeline import DubbedUtterance, RealtimeDubPipeline
from .rate_estimator import compute_slot_budget, condense_vietnamese_for_slot
from .source_router import SourceKind, SourceRouter
from .speaker_tracker import (
    MediaCastRegistry,
    SpeakerMatch,
    VODCastSegmentInput,
    cluster_vod_cast,
    load_vod_cast_profiles,
)
from .term_ledger import (
    TranslationContextAnalysis,
    analyze_translation_context,
    compute_segment_context_hash,
    deserialize_term_ledger,
    serialize_term_ledger,
)
from .translator import BatchTurnInput, TranslationResult
from .tts_engine import encode_flac_bytes, flac_to_wav_bytes, wav_to_flac_bytes
from .vad import StreamingVADSegmenter
from .vod_extractor import (
    ExtractedCue,
    YouTubeExtractResult,
    detect_native_vietnamese_media,
    extract_youtube_video_id,
    fetch_youtube_audio_slice_pcm16k,
    fetch_youtube_innertube_bundle,
    is_music_lyric_text,
    mark_op_ed_music_cues,
    parse_caption_payload_to_extracted_cues,
    strip_fake_ts_header,
)


class PriorityLevel(IntEnum):
    P0_URGENT = 0      # Playhead .. Playhead + 20s (blocks Readiness Gate)
    P1_NEAR = 1        # Playhead + 20s .. Playhead + 60s
    P2_BACKGROUND = 2  # Rest of video background prefetch


@dataclass
class SubCue:
    pts_start: float
    pts_end: float
    text: str
    lang: str = "auto"
    raw_speaker_hint: str = ""
    inline_cue: str = ""
    is_music: bool = False
    is_inner_monologue: bool = False
    seg_index: int = -1


@dataclass
class LookaheadSpan:
    pts_start: float
    pts_end: float
    audio_16k: np.ndarray
    preset_text: str = ""
    preset_lang: str = "auto"
    raw_speaker_hint: str = ""
    inline_cue: str = ""
    is_music: bool = False
    is_inner_monologue: bool = False
    seg_index: int = -1


@dataclass
class ScheduledDubSegment:
    seg_id: str
    source_id: str
    source_kind: SourceKind
    play_epoch: int
    pts_start: float
    pts_end: float
    wav_bytes: bytes
    sample_rate: int
    duration_s: float
    utterance: DubbedUtterance
    cache_hit: bool = False
    created_mono: float = field(default_factory=time.monotonic)
    flac_bytes: bytes = b""
    session_id: str = ""
    is_music_passthrough: bool = False
    is_native_vi_passthrough: bool = False
    seg_index: int = -1
    media_key: str = ""

    def to_wire_dict(self, include_audio_b64: bool = True, prefer_flac: bool = False) -> dict:
        meta = self.utterance.to_meta_dict()
        audio_fmt = "flac" if (self.flac_bytes and (prefer_flac or not include_audio_b64)) else "wav"
        meta.update(
            {
                "type": "scheduled_dub",
                "seg_id": self.seg_id,
                "source_id": self.source_id,
                "source_kind": self.source_kind.name,
                "play_epoch": self.play_epoch,
                "pts_start": round(self.pts_start, 3),
                "pts_end": round(self.pts_end, 3),
                "sample_rate": self.sample_rate,
                "cache_hit": self.cache_hit,
                "session_id": self.session_id,
                "media_key": self.media_key,
                "is_music_passthrough": self.is_music_passthrough,
                "is_native_vi_passthrough": self.is_native_vi_passthrough,
                "audio_format": audio_fmt if (self.flac_bytes or self.wav_bytes) else "none",
            }
        )
        if include_audio_b64:
            if prefer_flac and self.flac_bytes:
                meta["audio_b64"] = base64.b64encode(self.flac_bytes).decode("ascii")
            elif self.wav_bytes:
                meta["wav_b64"] = base64.b64encode(self.wav_bytes).decode("ascii")
        return meta

    def binary_audio_payload(self) -> bytes:
        if self.flac_bytes:
            return self.flac_bytes
        if self.wav_bytes:
            return wav_to_flac_bytes(self.wav_bytes) or self.wav_bytes
        return b""


@dataclass
class _LookaheadJob:
    job_id: str
    source_id: str
    play_epoch: int
    window_start_s: float
    window_end_s: float
    task: asyncio.Task
    priority: PriorityLevel = PriorityLevel.P0_URGENT
    cancelled: bool = False
    created_mono: float = field(default_factory=time.monotonic)


_TERMINAL_PUNCT_RE = re.compile(r"[\.\!\?。！？…]+[\"'”’）」』]*\s*$")
_STRONG_CLAUSE_RE = re.compile(r"[;:；：][\"'”’]*\s*$")
_WEAK_COMMA_RE = re.compile(r"[,，、][\"'”’]*\s*$")
_TAG_STRIP_RE = re.compile(r"<[^>]+>|\{\\[^}]+\}")
_INNER_MONOLOGUE_RE = re.compile(
    r"[\(（]\s*(?:心の声|内心|独白|モノローグ|inner\s*thought|thinking|thought)\s*[:：]\s*([^\)）]+)\s*[\)）]",
    re.IGNORECASE,
)
_SPEAKER_PREFIX_RE = re.compile(
    r"^(?:[\[\(]\s*([A-Za-z0-9\u00c0-\u024f\u0400-\u04ff\u3040-\u9fff\s\._-]{1,28})\s*[\]\)]\s*[:：]\s*|([A-Z\u0410-\u042f][A-Za-z0-9\u0400-\u04ff\s]{1,20})\s*:\s+)"
)
_BRACKET_NOISE_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|[♪♫🎵🎶♯♭]+")
_HAS_ALNUM_UNICODE_RE = re.compile(r"\w", re.UNICODE)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_VTT_TS_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[\.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[\.,](\d{3})"
)

# 125+ EN + Russian + CJK incomplete phrase endings (F13 multilingual cue stitcher)
INCOMPLETE_ENDINGS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by", "from",
        "and", "or", "but", "nor", "so", "yet", "is", "are", "was", "were", "be",
        "been", "being", "am", "has", "have", "had", "do", "does", "did", "will",
        "would", "could", "should", "might", "may", "can", "must", "shall",
        "this", "that", "these", "those", "my", "your", "his", "her", "its", "our",
        "their", "some", "any", "no", "every", "each", "not", "very", "really",
        "just", "also", "more", "most", "less", "least", "too", "quite", "rather",
        "who", "whom", "whose", "which", "where", "when", "how", "what", "why",
        "if", "then", "than", "as", "whether",
        # Personal/object pronouns & subordinating conjunctions/prepositions
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "us", "them",
        "there", "here", "because", "since", "until", "till", "unless", "while",
        "though", "although", "even", "about", "above", "across", "after", "against",
        "along", "among", "around", "before", "behind", "below", "beneath", "beside",
        "between", "beyond", "down", "during", "except", "inside", "into", "like",
        "near", "off", "onto", "out", "outside", "over", "past", "through",
        "throughout", "toward", "towards", "under", "underneath", "up", "upon",
        "within", "without", "via", "per", "using", "called", "named",
        # Russian prepositions, conjunctions, particles & pronouns (Cyrillic preserved!)
        "и", "но", "а", "или", "что", "чтобы", "как", "если", "когда",
        "в", "во", "на", "с", "со", "к", "ко", "по", "из", "у", "о", "об",
        "от", "до", "для", "за", "под", "над", "при", "без", "про", "через",
        "не", "ни", "я", "ты", "он", "она", "оно", "мы", "вы", "они",
        "это", "чтоб", "потому", "хотя", "пока", "между", "перед", "после",
    }
)

_CJK_INCOMPLETE_TAILS: tuple[str, ...] = (
    # Japanese unambiguous mid-clause particles / connectors (avoid sentence-final colloquial `の`/`て`!)
    "が", "を", "に", "へ", "と", "で", "から", "まで",
    "けど", "けれど", "のに", "ので",
    # Chinese unambiguous trailing particles / prepositions / conjunctions
    "的", "和", "跟", "在", "把", "被", "给", "对", "向", "从",
    "因为", "所以", "但是", "如果", "虽然", "而且", "或者", "并且",
)

STRONG_CLAUSE_SOFT_CHAR_LIMIT = 85
STRONG_CLAUSE_SOFT_DURATION_LIMIT = 6.5
SENTENCE_SOFT_CHAR_LIMIT = 160
SENTENCE_SOFT_DURATION_LIMIT = 11.0
SENTENCE_HARD_CHAR_LIMIT = 280
SENTENCE_HARD_DURATION_LIMIT = 16.0


def _parse_ts(h: Optional[str], m: str, s: str, ms: str) -> float:
    hh = int(h) if h else 0
    return hh * 3600.0 + int(m) * 60.0 + int(s) + int(ms) / 1000.0


def clean_caption_structured(raw_text: str) -> tuple[str, str, str, bool, bool]:
    """
    v5.0 Structured Caption Cleaner (F13):
    Returns `(clean_text, raw_speaker_hint, inline_cue, is_music, is_inner_monologue)`.
    - Preserves inner monologue `(心の声：...)` / `(内心：...)` instead of deleting it!
    - Extracts SDH cues (`[laughs]`, `(笑い)`, `[sighs]`, `(ため息)`, `[clears throat]`, `(咳払い)`)
      into VieNeu inline cues (`[cười]`, `[thở dài]`, `[hắng giọng]`).
    - Extracts explicit `[Speaker]:` or `NAME:` prefixes into `raw_speaker_hint`.
    - Detects `♪ ... ♪` singing lyrics as `is_music=True` (for `MUSIC_PASSTHROUGH`).
    - Strips non-speech noise tags (`[Music]`, `[Applause]`, `*giggles*`, HTML/ASS tags).
    """
    s = (
        (raw_text or "")
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
    )
    s = _TAG_STRIP_RE.sub("", s).strip()
    if not s:
        return "", "", "", False, False

    is_music = is_music_lyric_text(s)
    is_monologue = False
    if _INNER_MONOLOGUE_RE.search(s):
        is_monologue = True
        s = _INNER_MONOLOGUE_RE.sub(lambda m: m.group(1).strip(), s)

    s, inline_cue = extract_sdh_inline_cue(s)

    speaker_hint = ""
    m_spk = _SPEAKER_PREFIX_RE.match(s)
    if m_spk:
        cand = (m_spk.group(1) or m_spk.group(2) or "").strip()
        if cand and cand.lower() not in ("music", "applause", "laughter", "sigh", "sound", "sfx"):
            speaker_hint = cand
            s = s[m_spk.end() :].strip()

    s = _BRACKET_NOISE_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s or not _HAS_ALNUM_UNICODE_RE.search(s):
        return "", speaker_hint, inline_cue, is_music, is_monologue
    return s, speaker_hint, inline_cue, is_music, is_monologue


def clean_caption_text(raw_text: str) -> str:
    """Clean VTT/JSON3 caption text while preserving inner monologue `(心の声：...)` and stripping noise."""
    text, _spk, _cue, _music, _mono = clean_caption_structured(raw_text)
    return text


def deduplicate_auto_captions(cues: list[SubCue]) -> list[SubCue]:
    """
    Deduplicate rolling YouTube auto-captions:
    1. Prefix buildup (`"we are building"` -> `"we are building an AI agent"` within 6s):
       preserves original `pts_start` and drops the partial buildup cue.
    2. Word-level suffix-prefix overlap (`"welcome to VibeDub"` + `"to VibeDub zero delay"`):
       trims the repeated prefix from the second cue so phrases are never spoken twice.
    """
    if len(cues) <= 1:
        return list(cues)

    work = [
        SubCue(
            pts_start=c.pts_start,
            pts_end=c.pts_end,
            text=c.text.strip(),
            lang=c.lang,
            raw_speaker_hint=c.raw_speaker_hint,
            inline_cue=c.inline_cue,
            is_music=c.is_music,
            is_inner_monologue=c.is_inner_monologue,
        )
        for c in cues
        if c.text.strip()
    ]
    deduped: list[SubCue] = []

    for i, curr in enumerate(work):
        if i + 1 < len(work):
            nxt = work[i + 1]
            curr_alnum = re.sub(r"[^\w]", "", curr.text, flags=re.UNICODE).lower()
            nxt_alnum = re.sub(r"[^\w]", "", nxt.text, flags=re.UNICODE).lower()
            if curr_alnum and nxt_alnum:
                if curr_alnum == nxt_alnum and abs(nxt.pts_start - curr.pts_end) < 1.5:
                    nxt.pts_start = min(curr.pts_start, nxt.pts_start)
                    nxt.pts_end = max(curr.pts_end, nxt.pts_end)
                    continue
                if nxt_alnum.startswith(curr_alnum) and (nxt.pts_start - curr.pts_start) < 6.0:
                    nxt.pts_start = min(curr.pts_start, nxt.pts_start)
                    continue

        if deduped:
            prev = deduped[-1]
            # Trim multi-word suffix/prefix overlap on adjacent rolling cues
            prev_words = prev.text.split()
            curr_words = curr.text.split()
            if len(prev_words) >= 2 and len(curr_words) >= 2 and (curr.pts_start - prev.pts_end) < 1.0:
                max_ov = min(len(prev_words), len(curr_words) - 1, 6)
                overlap_k = 0
                for k in range(max_ov, 1, -1):
                    p_tail = [w.lower().strip(",.!?") for w in prev_words[-k:]]
                    c_head = [w.lower().strip(",.!?") for w in curr_words[:k]]
                    if p_tail == c_head:
                        overlap_k = k
                        break
                if overlap_k > 0:
                    curr = SubCue(
                        pts_start=curr.pts_start,
                        pts_end=curr.pts_end,
                        text=" ".join(curr_words[overlap_k:]).strip(),
                        lang=curr.lang,
                        raw_speaker_hint=curr.raw_speaker_hint,
                        inline_cue=curr.inline_cue,
                        is_music=curr.is_music,
                        is_inner_monologue=curr.is_inner_monologue,
                    )
                    if not curr.text:
                        continue
        deduped.append(curr)

    return deduped


def _last_normalized_word(text: str) -> str:
    tokens = (text or "").strip().split()
    if not tokens:
        return ""
    # Preserve Latin + Cyrillic (`\u0400-\u04ff`) letters so Russian prepositions/conjunctions work (F13)
    return re.sub(r"[^a-z\u0400-\u04ff']", "", tokens[-1].lower())


def _ends_with_incomplete_cjk(text: str) -> bool:
    t = (text or "").strip()
    if not t or not _CJK_CHAR_RE.search(t[-1:]):
        return False
    return any(t.endswith(tail) for tail in _CJK_INCOMPLETE_TAILS)


def should_split_on_speech_gap(accumulated_text: str, gap_s: float) -> bool:
    """
    Grammar-aware speech-gap split guard (EN + RU Cyrillic + CJK):
    - Terminal punctuation (`. ! ? 。 ！ ？ …`) -> split immediately.
    - Weak comma (`,`) or mid-phrase `INCOMPLETE_ENDINGS` (EN/RU) or trailing CJK particle -> block split unless gap >= 3.0s!
    """
    trimmed = (accumulated_text or "").strip()
    if not trimmed:
        return False
    if _TERMINAL_PUNCT_RE.search(trimmed):
        return True
    if _WEAK_COMMA_RE.search(trimmed):
        return gap_s >= 3.0
    last_word = _last_normalized_word(trimmed)
    if last_word and last_word in INCOMPLETE_ENDINGS:
        return gap_s >= 3.0
    if _ends_with_incomplete_cjk(trimmed):
        return gap_s >= 2.2
    # Unpunctuated CJK captions pause naturally between clauses around >= 0.9s
    if _CJK_CHAR_RE.search(trimmed) and gap_s >= 0.90:
        return True
    return gap_s >= 1.50


def _is_orphan_fragment(text: str) -> bool:
    trimmed = (text or "").strip()
    if not trimmed or _TERMINAL_PUNCT_RE.search(trimmed):
        return False
    if trimmed.startswith(("-", "—", "–", "「", "『")):
        return False
    cjk_chars = len(_CJK_CHAR_RE.findall(trimmed))
    if cjk_chars > 0:
        return cjk_chars < 4
    words = trimmed.split()
    if _STRONG_CLAUSE_RE.search(trimmed) and len(words) >= 4:
        return False
    return len(words) < 5 or len(trimmed) < 26


def merge_orphan_fragments(cues: list[SubCue], max_orphan_gap_s: float = 1.5) -> list[SubCue]:
    """Merge `<5`-word unpunctuated orphan fragments into adjacent cues within `1.5s`."""
    if len(cues) <= 1:
        return list(cues)

    work = [
        SubCue(
            pts_start=c.pts_start,
            pts_end=c.pts_end,
            text=c.text,
            lang=c.lang,
            raw_speaker_hint=c.raw_speaker_hint,
            inline_cue=c.inline_cue,
            is_music=c.is_music,
            is_inner_monologue=c.is_inner_monologue,
        )
        for c in cues
    ]
    merged: list[SubCue] = []

    i = 0
    while i < len(work):
        curr = work[i]
        speaker_dash_curr = curr.text.startswith(("-", "—", "–", "「", "『")) or bool(curr.raw_speaker_hint)

        if (
            merged
            and not curr.is_music
            and not merged[-1].is_music
            and not speaker_dash_curr
            and _is_orphan_fragment(curr.text)
            and (curr.pts_start - merged[-1].pts_end) < max_orphan_gap_s
            and (curr.pts_end - merged[-1].pts_start) <= SENTENCE_HARD_DURATION_LIMIT
        ):
            prev = merged[-1]
            sep = "" if (_CJK_CHAR_RE.search(prev.text[-1:]) or _CJK_CHAR_RE.search(curr.text[:1])) else " "
            prev.text = re.sub(r"\s+", " ", f"{prev.text}{sep}{curr.text}").strip()
            prev.pts_end = max(prev.pts_end, curr.pts_end)
            if not prev.inline_cue and curr.inline_cue:
                prev.inline_cue = curr.inline_cue
            i += 1
            continue

        if (
            i + 1 < len(work)
            and not curr.is_music
            and not work[i + 1].is_music
            and _is_orphan_fragment(curr.text)
            and not work[i + 1].text.startswith(("-", "—", "–", "「", "『"))
            and not work[i + 1].raw_speaker_hint
            and (work[i + 1].pts_start - curr.pts_end) < max_orphan_gap_s
            and (work[i + 1].pts_end - curr.pts_start) <= SENTENCE_HARD_DURATION_LIMIT
        ):
            nxt = work[i + 1]
            sep = "" if (_CJK_CHAR_RE.search(curr.text[-1:]) or _CJK_CHAR_RE.search(nxt.text[:1])) else " "
            nxt.text = re.sub(r"\s+", " ", f"{curr.text}{sep}{nxt.text}").strip()
            nxt.pts_start = min(curr.pts_start, nxt.pts_start)
            if not nxt.inline_cue and curr.inline_cue:
                nxt.inline_cue = curr.inline_cue
            i += 1
            continue

        merged.append(curr)
        i += 1

    return merged


def parse_vtt_or_srt(raw_sub: str, default_lang: str = "auto") -> list[SubCue]:
    """Parse WebVTT or SRT subtitle text into clean deduplicated `SubCue` items."""
    cues: list[SubCue] = []
    is_auto_caption = ("<" in raw_sub) and bool(re.search(r"<\d{2}:\d{2}:\d{2}", raw_sub))
    blocks = re.split(r"\r?\n\r?\n+", raw_sub.strip())
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines or lines[0].upper().startswith(("WEBVTT", "NOTE", "STYLE")):
            continue
        ts_idx = -1
        ts_match = None
        for idx, ln in enumerate(lines[:3]):
            m = _VTT_TS_RE.search(ln)
            if m:
                ts_idx = idx
                ts_match = m
                break
        if ts_match is None:
            continue
        pts_start = _parse_ts(ts_match.group(1), ts_match.group(2), ts_match.group(3), ts_match.group(4))
        pts_end = _parse_ts(ts_match.group(5), ts_match.group(6), ts_match.group(7), ts_match.group(8))
        raw_lines = lines[ts_idx + 1 :]
        if is_auto_caption and len(raw_lines) > 1:
            # YouTube auto-caption VTT repeats previous line on top and puts newly spoken line at bottom
            raw_text = raw_lines[-1]
        else:
            raw_text = " ".join(raw_lines)
        text, spk_hint, inline_cue, is_music, is_mono = clean_caption_structured(raw_text)
        if not text or pts_end <= pts_start + 0.05:
            continue
        if cues and text.startswith(cues[-1].text) and len(text) > len(cues[-1].text):
            delta = text[len(cues[-1].text) :].strip()
            if delta:
                text = delta
        elif cues and text == cues[-1].text and abs(pts_start - cues[-1].pts_end) < 0.25:
            cues[-1].pts_end = max(cues[-1].pts_end, pts_end)
            continue
        cues.append(
            SubCue(
                pts_start=pts_start,
                pts_end=pts_end,
                text=text,
                lang=default_lang,
                raw_speaker_hint=spk_hint,
                inline_cue=inline_cue,
                is_music=is_music,
                is_inner_monologue=is_mono,
            )
        )
    return deduplicate_auto_captions(cues)


def parse_youtube_json3(raw_json: str | dict, default_lang: str = "auto") -> list[SubCue]:
    """Parse YouTube `timedtext?fmt=json3` events into clean deduplicated `SubCue` items."""
    data = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    events = data.get("events") or []
    cues: list[SubCue] = []
    for idx, ev in enumerate(events):
        segs = ev.get("segs")
        if not segs:
            continue
        raw_text = "".join((s.get("utf8") or "") for s in segs).replace("\n", " ")
        text, spk_hint, inline_cue, is_music, is_mono = clean_caption_structured(raw_text)
        if not text:
            continue
        t_start = float(ev.get("tStartMs", 0)) / 1000.0
        dur = float(ev.get("dDurationMs", 2000)) / 1000.0
        t_end = t_start + dur
        if idx + 1 < len(events) and "tStartMs" in events[idx + 1]:
            next_start = float(events[idx + 1]["tStartMs"]) / 1000.0
            if next_start > t_start + 0.12:
                t_end = min(t_end, next_start)
        cues.append(
            SubCue(
                pts_start=t_start,
                pts_end=max(t_end, t_start + 0.25),
                text=text,
                lang=default_lang,
                raw_speaker_hint=spk_hint,
                inline_cue=inline_cue,
                is_music=is_music,
                is_inner_monologue=is_mono,
            )
        )
    return deduplicate_auto_captions(cues)


def stitch_subtitle_cues(
    cues: list[SubCue],
    max_gap_s: float = 0.85,
    max_merged_dur_s: float = SENTENCE_SOFT_DURATION_LIMIT,
    max_merged_chars: int = SENTENCE_SOFT_CHAR_LIMIT,
) -> list[SubCue]:
    """
    v4.1 Grammar-Aware Cue Stitcher:
    - Deduplicates rolling YouTube auto-captions first.
    - Blocks mid-phrase splits on the 125+ `INCOMPLETE_ENDINGS` set (prepositions, pronouns, conjunctions,
      auxiliaries) and weak commas (`<3.0s` gap) even across pause gaps exceeding `max_gap_s`!
    - Splits cleanly on terminal punctuation, speaker-change dashes, strong clause boundaries, or hard safety limits.
    - Merges `<5`-word unpunctuated orphan fragments within `1.5s`.
    """
    if not cues:
        return []
    ordered = deduplicate_auto_captions(sorted(cues, key=lambda c: c.pts_start))
    if not ordered:
        return []

    stitched: list[SubCue] = []
    group: list[SubCue] = []

    def _flush_group() -> None:
        if not group:
            return
        txt_parts: list[str] = []
        for g in group:
            if not txt_parts:
                txt_parts.append(g.text.strip())
            else:
                sep = "" if re.search(r"[\u3000-\u30ff\u4e00-\u9fff\uff00-\uffef]$", txt_parts[-1]) else " "
                txt_parts.append(f"{sep}{g.text.strip()}")
        combined = re.sub(r"\s+", " ", "".join(txt_parts)).strip()
        if combined:
            first_spk = next((g.raw_speaker_hint for g in group if g.raw_speaker_hint), "")
            first_cue = next((g.inline_cue for g in group if g.inline_cue), "")
            any_music = all(g.is_music for g in group)
            any_mono = any(g.is_inner_monologue for g in group)
            stitched.append(
                SubCue(
                    pts_start=group[0].pts_start,
                    pts_end=max(g.pts_end for g in group),
                    text=combined,
                    lang=group[0].lang,
                    raw_speaker_hint=first_spk,
                    inline_cue=first_cue,
                    is_music=any_music,
                    is_inner_monologue=any_mono,
                )
            )
        group.clear()

    hard_chars = max(int(max_merged_chars * 1.75), SENTENCE_HARD_CHAR_LIMIT)
    hard_dur = max(float(max_merged_dur_s * 1.5), SENTENCE_HARD_DURATION_LIMIT)

    for idx, cue in enumerate(ordered):
        txt = cue.text.strip()
        if not txt:
            continue
        nxt_cue = ordered[idx + 1] if idx + 1 < len(ordered) else None

        if cue.is_music:
            _flush_group()
            stitched.append(cue)
            continue

        if group:
            gap = cue.pts_start - group[-1].pts_end
            acc_text = " ".join(g.text.strip() for g in group)
            speaker_dash = txt.startswith(("-", "—", "–", "「", "『")) or (
                bool(cue.raw_speaker_hint) and cue.raw_speaker_hint != group[-1].raw_speaker_hint
            )
            if speaker_dash:
                _flush_group()
            elif gap > max_gap_s and should_split_on_speech_gap(acc_text, gap):
                _flush_group()

        group.append(cue)
        acc_text = " ".join(g.text.strip() for g in group)
        acc_len = len(acc_text)
        acc_dur = max(g.pts_end for g in group) - group[0].pts_start
        last_w = _last_normalized_word(txt)
        incomplete_tail = (
            bool(last_w and last_w in INCOMPLETE_ENDINGS)
            or bool(_WEAK_COMMA_RE.search(txt))
            or _ends_with_incomplete_cjk(txt)
        )

        is_end = bool(_TERMINAL_PUNCT_RE.search(txt))

        if (
            not is_end
            and nxt_cue is not None
            and _STRONG_CLAUSE_RE.search(txt)
            and not incomplete_tail
            and (acc_len >= STRONG_CLAUSE_SOFT_CHAR_LIMIT or acc_dur >= STRONG_CLAUSE_SOFT_DURATION_LIMIT)
        ):
            is_end = True

        if not is_end and (acc_len > max_merged_chars or acc_dur > max_merged_dur_s):
            # Only split at soft limit if NOT ending on an incomplete word or weak comma!
            if not incomplete_tail:
                is_end = True

        if not is_end and (acc_len > hard_chars or acc_dur > hard_dur):
            if incomplete_tail and acc_len <= int(hard_chars * 1.25) and acc_dur <= hard_dur * 1.25:
                is_end = False
            else:
                is_end = True

        if is_end:
            _flush_group()

    _flush_group()
    return merge_orphan_fragments(stitched)


def decode_media_bytes_to_16k(media_bytes: bytes, timeout_s: float = 10.0) -> np.ndarray:
    """Decode fMP4 (`init+moof`), MPEG-TS (`.ts`, incl. fake PNG/JPG wrapper), AAC, WebM, or WAV into 16kHz float32."""
    if not media_bytes:
        return np.zeros(0, dtype=np.float32)
    clean_bytes = strip_fake_ts_header(media_bytes)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=clean_bytes,
        capture_output=True,
        check=False,
        timeout=timeout_s,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def scan_utterances_with_pts(
    pcm_16k: np.ndarray,
    pts_offset_s: float = 0.0,
    vad_threshold: float = 0.46,
    min_silence_ms: int = 280,
    min_utterance_s: float = 0.40,
    max_utterance_s: float = 5.0,
    vod_mode: bool = False,
    flush_tail: bool = True,
    carry_tail_out: Optional[list[tuple[float, np.ndarray]]] = None,
) -> list[LookaheadSpan]:
    """
    Fast offline-speed (~80x realtime) Silero VAD utterance scanner over a future PCM window.
    - When `vod_mode=True` (F09): uses `StreamingVADSegmenter.for_vod()` (`max_utterance_s=14.0`,
      `min_silence_ms=480`) so natural dramatic film dialogue is never chopped mid-sentence!
    - When `flush_tail=False` and `carry_tail_out` is supplied: exports any unfinished speech
      crossing the end of the chunk into `carry_tail_out` instead of chopping the word in half.
    """
    x = np.asarray(pcm_16k, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=-1)
    if len(x) < 1600:
        return []

    if vod_mode:
        vad = StreamingVADSegmenter.for_vod(
            threshold=vad_threshold,
            min_silence_ms=max(int(min_silence_ms), 480),
            min_utterance_s=max(float(min_utterance_s), 0.45),
            max_utterance_s=max(float(max_utterance_s), 14.0),
        )
    else:
        vad = StreamingVADSegmenter(
            threshold=vad_threshold,
            min_silence_ms=min_silence_ms,
            min_utterance_s=min_utterance_s,
            max_utterance_s=max_utterance_s,
        )
    sr = 16000.0
    emitted = vad.feed(x)
    if flush_tail:
        tail = vad.flush()
        if tail is not None:
            emitted.append(tail)
    elif carry_tail_out is not None:
        carry_pcm, start_samp = vad.extract_carry_tail()
        if carry_pcm.size > 0:
            carry_pts = pts_offset_s + (start_samp / sr)
            carry_tail_out.append((carry_pts, carry_pcm))

    spans: list[LookaheadSpan] = []
    for ch in emitted:
        aligned_start = max(ch.speech_onset_sample - 512, ch.start_sample, 0)
        true_start_s = pts_offset_s + aligned_start / sr
        true_end_s = pts_offset_s + max(ch.end_sample, aligned_start + int(0.35 * sr)) / sr
        spans.append(
            LookaheadSpan(
                pts_start=max(true_start_s, pts_offset_s),
                pts_end=max(true_end_s, true_start_s + 0.35),
                audio_16k=ch.audio,
            )
        )
    return spans


@dataclass
class _SourceClockState:
    anchor_pts_s: float = 0.0
    anchor_mono: float = field(default_factory=time.monotonic)
    playback_rate: float = 1.0
    paused: bool = True

    def current_pts(self, now_mono: Optional[float] = None) -> float:
        if self.paused:
            return self.anchor_pts_s
        now = now_mono if now_mono is not None else time.monotonic()
        return self.anchor_pts_s + max(now - self.anchor_mono, 0.0) * self.playback_rate


class LookaheadEngine:
    """
    v5.0 DB-First VOD Zero-Delay Backbone & PTS Scheduler:
    - SQLite WAL State-Machine (`vod_media`, `vod_cast`, `vod_segments`) with Lossless `FLAC` storage & active `media_key` pinning.
    - Per-`media_key` isolated 2-Stage Mean-Centered Global Cast Clustering (`MediaCastRegistry` + `cluster_vod_cast`).
    - Preemptive `P0_URGENT / P1_NEAR / P2_BACKGROUND` priority queue + out-of-window Seek Job Cancellation.
    - Immutable whole-video context pre-pass (`prepass_media_context`), Ad-Guard, `NATIVE_VI_PASSTHROUGH`, `MUSIC_PASSTHROUGH`.
    - Closed-Loop Isochrony (`compute_slot_budget` + Cinema Condenser + single-pass CIT WSOLA + `ema_syl_per_sec`).
    - Never marks spans covered before synthesis succeeds (`F02`) and never poisons cache with fallback TTS (`F18`).
    """

    def __init__(
        self,
        pipeline: RealtimeDubPipeline,
        router: SourceRouter,
        dub_cache: Optional[DubCache] = None,
        lookahead_window_s: float = 28.0,
    ) -> None:
        self.pipeline = pipeline
        self.router = router
        self.dub_cache = dub_cache if dub_cache is not None else DubCache()
        self.lookahead_window_s = float(lookahead_window_s)

        self.cast_registry = MediaCastRegistry(self.pipeline.speakers, max_media=16)
        self._scheduled: list[ScheduledDubSegment] = []
        self._covered_ranges: dict[tuple[str, int], list[tuple[float, float]]] = {}
        self._dispatched_vod_segs: dict[tuple[str, int, str], set[int]] = {}
        self._speaker_audio_cache: dict[str, list[tuple[float, float, np.ndarray]]] = {}
        self._vod_carry_by_source: dict[str, tuple[float, np.ndarray]] = {}
        self._media_context_corpus: dict[str, list[str]] = {}
        self._media_context_locked: dict[str, TranslationContextAnalysis] = {}
        self._media_native_vi: dict[str, bool] = {}
        self._source_ad_active: dict[str, bool] = {}
        self._source_session_ids: dict[str, str] = {}
        self._audio_fetchers: dict[str, Callable[[float, float], Awaitable[np.ndarray]]] = {}
        self._clocks: dict[str, _SourceClockState] = {}
        self._inflight_jobs: dict[str, _LookaheadJob] = {}
        self._priority_queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._priority_seq = 0
        self._priority_worker_task: Optional[asyncio.Task] = None
        self._job_counter = 0
        self._cancelled_jobs_count = 0
        self._seg_counter = 0
        self._lock = asyncio.Lock()
        self._wakeup = asyncio.Event()
        self._scheduler_task: Optional[asyncio.Task] = None
        self._active_pinned_media: str = ""

        self._on_segment_ready: list[Callable[[ScheduledDubSegment], Awaitable[None]]] = []
        self._on_segment_play: list[Callable[[ScheduledDubSegment, float], Awaitable[None]]] = []

        self.router.on_flush_source(self._handle_router_flush)

    def on_segment_ready(self, cb: Callable[[ScheduledDubSegment], Awaitable[None]]) -> None:
        self._on_segment_ready.append(cb)

    def on_segment_play(self, cb: Callable[[ScheduledDubSegment, float], Awaitable[None]]) -> None:
        self._on_segment_play.append(cb)

    def set_ad_state(self, source_id: str, is_ad: bool) -> None:
        """Ad-Guard: pause subtitle/MSE ingestion & cast updates while a pre/mid-roll ad plays."""
        self._source_ad_active[source_id] = bool(is_ad)

    def is_ad_active(self, source_id: str) -> bool:
        return bool(self._source_ad_active.get(source_id, False))

    def set_session_id(self, source_id: str, session_id: str) -> None:
        self._source_session_ids[source_id] = str(session_id or "")

    def register_audio_fetcher(
        self,
        media_key: str,
        fetcher: Callable[[float, float], Awaitable[np.ndarray]],
    ) -> None:
        self._audio_fetchers[media_key] = fetcher

    def _activate_media_pin(self, media_key: str) -> None:
        if not media_key or media_key == self._active_pinned_media:
            return
        if self._active_pinned_media:
            self.dub_cache.unpin_media(self._active_pinned_media)
        self.dub_cache.pin_media(media_key)
        self._active_pinned_media = media_key

    def _get_media_tracker(self, media_key: str):
        tracker = self.cast_registry.get(media_key)
        # Hydrate persisted `vod_cast` if this media tracker is empty
        if not tracker.list_characters():
            stored_cast = self.dub_cache.get_vod_cast(media_key)
            if stored_cast:
                load_vod_cast_profiles(tracker, stored_cast)
        return tracker

    def _sync_active_cast_to_pipeline(self, media_key: str) -> None:
        tracker = self.cast_registry.get(media_key)
        self.pipeline.speakers._characters = tracker._characters
        self.pipeline.speakers._order = tracker._order
        self.pipeline.speakers._next_index = tracker._next_index

    def prepass_media_context(
        self,
        media_key: str,
        texts: list[str],
        *,
        canonical_url: str = "",
        title: str = "",
        duration_s: float = 0.0,
        source_lang: str = "auto",
        timeline_source: str = "unknown",
        enrolled_names: Optional[list[str]] = None,
        is_native_vi: Optional[bool] = None,
    ) -> TranslationContextAnalysis:
        """
        v5.0 Immutable Per-Video Context Pre-Pass (fixes F11):
        Analyzes the full subtitle/scene corpus ONCE, locks `genre_profile`, `context_hash`, and `term_ledger`
        in `vod_media` so seeking anywhere in a 2-hour movie NEVER suffers cache-key drift!
        """
        self._activate_media_pin(media_key)
        clean_texts = [t.strip() for t in (texts or []) if t and t.strip()]
        if title.strip():
            sample_texts = [title.strip()] + clean_texts[:300]
        else:
            sample_texts = clean_texts[:300]

        native_vi_flag = (
            bool(is_native_vi)
            if is_native_vi is not None
            else detect_native_vietnamese_media(clean_texts[:60], source_lang)
        )
        self._media_native_vi[media_key] = native_vi_flag

        analysis = analyze_translation_context(
            texts=sample_texts or ["dialogue"],
            media_id=media_key,
            source_lang=source_lang,
            enrolled_names=enrolled_names,
        )
        self._media_context_locked[media_key] = analysis
        self.dub_cache.upsert_vod_media(
            VODMediaRecord(
                media_key=media_key,
                canonical_url=canonical_url,
                title=title,
                duration_s=float(duration_s),
                source_lang=source_lang,
                timeline_source=timeline_source,
                genre_profile=analysis.profile.content_type,
                context_hash=analysis.context_hash,
                term_ledger_json=serialize_term_ledger(analysis.term_ledger),
                is_native_vi=native_vi_flag,
            )
        )
        return analysis

    def _resolve_media_context(
        self,
        media_key: str,
        batch_texts: list[str],
        source_lang: str,
        enrolled_names: list[str],
    ) -> TranslationContextAnalysis:
        locked = self._media_context_locked.get(media_key)
        if locked is not None:
            return locked

        # Check persisted `vod_media` table first (survives restarts with zero drift)
        rec = self.dub_cache.get_vod_media(media_key)
        if rec is not None and rec.context_hash and rec.term_ledger_json and rec.term_ledger_json != "[]":
            ledger = deserialize_term_ledger(rec.term_ledger_json)
            rebuilt = analyze_translation_context(
                texts=batch_texts or [rec.title or "dialogue"],
                media_id=media_key,
                source_lang=rec.source_lang or source_lang,
                enrolled_names=enrolled_names,
            )
            rebuilt.profile.content_type = rec.genre_profile or rebuilt.profile.content_type
            rebuilt.term_ledger = ledger
            rebuilt.context_hash = rec.context_hash
            self._media_context_locked[media_key] = rebuilt
            self._media_native_vi[media_key] = rec.is_native_vi
            return rebuilt

        # Streaming / incremental fallback: accumulate up to 48 lines cleanly without rolling eviction drift
        corpus = self._media_context_corpus.setdefault(media_key, [])
        if len(corpus) < 48:
            for clean_txt in batch_texts:
                t = clean_txt.strip()
                if t and t not in corpus:
                    corpus.append(t)
                    if len(corpus) >= 48:
                        break
        if len(self._media_context_corpus) > 16:
            oldest_mk = next(iter(self._media_context_corpus))
            if oldest_mk != media_key:
                self._media_context_corpus.pop(oldest_mk, None)

        return analyze_translation_context(
            texts=corpus or [t.strip() for t in batch_texts if t.strip()],
            media_id=media_key,
            source_lang=source_lang,
            enrolled_names=enrolled_names,
        )

    def start_scheduler(self) -> None:
        if self._scheduler_task is None or self._scheduler_task.done():
            self._scheduler_task = asyncio.create_task(self._scheduler_loop())
        if self._priority_worker_task is None or self._priority_worker_task.done():
            self._priority_worker_task = asyncio.create_task(self._priority_worker_loop())

    async def stop_scheduler(self) -> None:
        for job in list(self._inflight_jobs.values()):
            job.cancelled = True
            if not job.task.done():
                job.task.cancel()
        self._inflight_jobs.clear()
        for tsk in (self._scheduler_task, self._priority_worker_task):
            if tsk and not tsk.done():
                tsk.cancel()
                try:
                    await tsk
                except asyncio.CancelledError:
                    pass
        self._scheduler_task = None
        self._priority_worker_task = None

    async def _priority_worker_loop(self) -> None:
        while True:
            try:
                prio, _seq, source_id, epoch, win_start, win_end, coro_factory = await self._priority_queue.get()
                try:
                    lease = self.router.active_lease
                    if lease is None or lease.source_id != source_id or lease.play_epoch != epoch:
                        continue
                    if self.is_ad_active(source_id):
                        continue
                    await coro_factory()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    print(f"[VibeDub PriorityWorker P{prio}] Error on {source_id} [{win_start:.1f}..{win_end:.1f}]: {exc}", flush=True)
                finally:
                    self._priority_queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[VibeDub PriorityWorker] Loop error: {exc}", flush=True)
                await asyncio.sleep(0.05)

    def enqueue_priority_cues(
        self,
        source_id: str,
        source_kind: SourceKind,
        cues: list[SubCue],
        *,
        priority: PriorityLevel = PriorityLevel.P1_NEAR,
        source_lang: Optional[str] = None,
        dispatch_locally: bool = False,
        stitch: bool = False,
    ) -> None:
        """Schedule a cue batch into the preemptive P0/P1/P2 priority worker queue."""
        if not cues:
            return
        lease = self.router.active_lease
        epoch = lease.play_epoch if (lease and lease.source_id == source_id) else 0
        win_start = min(c.pts_start for c in cues)
        win_end = max(c.pts_end for c in cues)
        self._priority_seq += 1
        media_key = normalize_media_key(lease.media_ref if lease else "", source_id)
        cue_seg_indices = [c.seg_index for c in cues if c.seg_index >= 0]

        async def _run():
            try:
                await self.process_cues_window(
                    source_id=source_id,
                    source_kind=source_kind,
                    cues=cues,
                    stitch=stitch,
                    source_lang=source_lang,
                    dispatch_locally=dispatch_locally,
                )
            finally:
                if cue_seg_indices:
                    disp_set = self._dispatched_vod_segs.get((source_id, epoch, media_key))
                    if disp_set is not None:
                        for c in cues:
                            if c.seg_index >= 0 and not self._is_already_covered(source_id, epoch, c.pts_start, c.pts_end):
                                disp_set.discard(c.seg_index)

        self._priority_queue.put_nowait(
            (int(priority), self._priority_seq, source_id, epoch, win_start, win_end, _run)
        )

    def stats(self) -> dict:
        active_jobs = sum(1 for j in self._inflight_jobs.values() if not j.task.done() and not j.cancelled)
        return {
            "scheduled_segments": len(self._scheduled),
            "inflight_jobs": active_jobs,
            "priority_queue_depth": self._priority_queue.qsize(),
            "cancelled_jobs": self._cancelled_jobs_count,
            "window_s": self.lookahead_window_s,
            "pinned_media": self._active_pinned_media,
            "cache": self.dub_cache.stats(),
        }

    def submit_audio_window(
        self,
        source_id: str,
        source_kind: SourceKind,
        pts_offset_s: float,
        pcm_16k: np.ndarray,
        source_lang: Optional[str] = None,
        dispatch_locally: bool = True,
        priority: PriorityLevel = PriorityLevel.P0_URGENT,
        vod_mode: bool = True,
        contiguous_stream: bool = False,
    ) -> asyncio.Task:
        dur_s = max(len(pcm_16k) / 16000.0, 0.5)
        win_start = float(pts_offset_s)
        win_end = win_start + dur_s
        lease = self.router.active_lease
        epoch = lease.play_epoch if (lease and lease.source_id == source_id) else 0

        self._job_counter += 1
        jid = f"job_{self._job_counter}"

        async def _runner() -> list[ScheduledDubSegment]:
            try:
                if self.is_ad_active(source_id):
                    return []
                return await self.process_audio_window(
                    source_id=source_id,
                    source_kind=source_kind,
                    pts_offset_s=pts_offset_s,
                    pcm_16k=pcm_16k,
                    source_lang=source_lang,
                    dispatch_locally=dispatch_locally,
                    vod_mode=vod_mode,
                    contiguous_stream=contiguous_stream,
                    _job_id=jid,
                )
            except asyncio.CancelledError:
                return []
            except Exception as exc:
                print(f"[VibeDub LookaheadAudio] Job {jid} failed cleanly: {exc!r}", flush=True)
                return []
            finally:
                self._inflight_jobs.pop(jid, None)

        task = asyncio.create_task(_runner())
        self._inflight_jobs[jid] = _LookaheadJob(
            job_id=jid,
            source_id=source_id,
            play_epoch=epoch,
            window_start_s=win_start,
            window_end_s=win_end,
            task=task,
            priority=priority,
        )
        return task

    def submit_cues_window(
        self,
        source_id: str,
        source_kind: SourceKind,
        cues: list[SubCue],
        window_pcm_16k: Optional[np.ndarray] = None,
        window_pts_offset_s: float = 0.0,
        stitch: bool = True,
        source_lang: Optional[str] = None,
        dispatch_locally: bool = True,
        priority: PriorityLevel = PriorityLevel.P0_URGENT,
    ) -> asyncio.Task:
        win_start = min((c.pts_start for c in cues), default=window_pts_offset_s)
        win_end = max((c.pts_end for c in cues), default=win_start + 1.0)
        lease = self.router.active_lease
        epoch = lease.play_epoch if (lease and lease.source_id == source_id) else 0

        self._job_counter += 1
        jid = f"job_{self._job_counter}"
        media_key = normalize_media_key(lease.media_ref if lease else "", source_id)
        cue_seg_indices = [c.seg_index for c in cues if c.seg_index >= 0]

        async def _runner() -> list[ScheduledDubSegment]:
            try:
                if self.is_ad_active(source_id):
                    return []
                return await self.process_cues_window(
                    source_id=source_id,
                    source_kind=source_kind,
                    cues=cues,
                    window_pcm_16k=window_pcm_16k,
                    window_pts_offset_s=window_pts_offset_s,
                    stitch=stitch,
                    source_lang=source_lang,
                    dispatch_locally=dispatch_locally,
                    _job_id=jid,
                )
            except asyncio.CancelledError:
                return []
            except Exception as exc:
                print(f"[VibeDub LookaheadCues] Job {jid} failed cleanly: {exc!r}", flush=True)
                return []
            finally:
                self._inflight_jobs.pop(jid, None)
                if cue_seg_indices:
                    disp_set = self._dispatched_vod_segs.get((source_id, epoch, media_key))
                    if disp_set is not None:
                        for c in cues:
                            if c.seg_index >= 0 and not self._is_already_covered(source_id, epoch, c.pts_start, c.pts_end):
                                disp_set.discard(c.seg_index)

        task = asyncio.create_task(_runner())
        self._inflight_jobs[jid] = _LookaheadJob(
            job_id=jid,
            source_id=source_id,
            play_epoch=epoch,
            window_start_s=win_start,
            window_end_s=win_end,
            task=task,
            priority=priority,
        )
        return task

    @staticmethod
    def _pick_non_auto_lang(*langs: Optional[str]) -> str:
        for lg in langs:
            s = str(lg or "").strip().lower().split("-")[0]
            if s and s != "auto":
                return s
        return "auto"

    async def ingest_active_youtube(
        self,
        source_id: str,
        source_kind: SourceKind,
        video_id_or_url: str,
        *,
        playhead_s: float = 0.0,
        preferred_lang: str = "auto",
        dispatch_locally: bool = False,
        fetch_zone0_audio: bool = True,
        browser_caption_fetcher: Optional[Callable[[str, str, str], Awaitable[Optional[str | tuple[str, str]]]]] = None,
        prefetched_caption_body: Optional[str] = None,
        prefetched_caption_lang: str = "",
        audio_fallback_if_no_captions: bool = True,
    ) -> dict:
        """
        v5.0 Active YouTube VOD Extractor (F01 + Global Cast Clustering + DB-First State-Machine):
        Works WITHOUT CC enabled on YouTube AND survives backend `HTTP 429` rate limits!
        1. Fetches captions (`&fmt=json3`) + original-audio `itag=139` via InnerTube `ANDROID 20.10.38`.
        2. If backend `GET /api/timedtext` gets `HTTP 429` or `0` bytes (or InnerTube omits `caption_url` / errors):
           - Tier-1B: Uses Browser-First `prefetched_caption_body` (authenticated Chrome `credentials: "include"`).
           - Tier-1C: Asks connected Chrome extension tab via `browser_caption_fetcher` (`fetch_caption_url` relay).
           - Tier-1D: Automatically falls back to Zone-0 `audio_url` -> `VOD VAD` + `MLX Whisper` pre-transcription!
        3. Stitches cues, marks OP/ED singing (`MUSIC_PASSTHROUGH`), detects native Vietnamese (`NATIVE_VI_PASSTHROUGH`).
        4. Runs immutable `prepass_media_context()` & persists all segments (`CUE_PARSED`) into SQLite `vod_segments`.
        5. Fetches Zone-0 reference audio slice (`[playhead .. playhead + 45s]`) and runs 2-stage Mean-Centered
           `cluster_vod_cast()` to lock speaker gender & voices before synthesizing!
        6. Dispatches P0 Urgent (`[playhead .. playhead + 22s]`) immediately + queues P1 Near (`[+22..+65s]`).
        """
        try:
            bundle = await fetch_youtube_innertube_bundle(video_id_or_url, preferred_lang=preferred_lang)
        except Exception as exc:
            if prefetched_caption_body or browser_caption_fetcher is not None:
                vid_fb = extract_youtube_video_id(video_id_or_url) or ""
                bundle = YouTubeExtractResult(
                    video_id=vid_fb or str(video_id_or_url),
                    source_lang=self._pick_non_auto_lang(prefetched_caption_lang, preferred_lang),
                    canonical_url=f"https://www.youtube.com/watch?v={vid_fb}" if vid_fb else str(video_id_or_url),
                    media_key=f"yt:{vid_fb}" if vid_fb else normalize_media_key(video_id_or_url, source_id),
                )
            else:
                return {"ok": False, "reason": "innertube_error", "error": str(exc), "video": video_id_or_url}

        if bundle is None:
            return {"ok": False, "reason": "no_innertube_response", "video": video_id_or_url}

        media_key = (
            getattr(bundle, "media_key", "")
            or (f"yt:{bundle.video_id}" if bundle.video_id else "")
            or normalize_media_key(video_id_or_url, source_id)
        )
        canonical_url = (
            getattr(bundle, "canonical_url", "")
            or (f"https://www.youtube.com/watch?v={bundle.video_id}" if bundle.video_id else video_id_or_url)
        )
        self._activate_media_pin(media_key)

        if bundle.is_native_vi and not bundle.cues:
            self.prepass_media_context(
                media_key=media_key,
                texts=[bundle.title] if bundle.title else [],
                canonical_url=canonical_url,
                title=bundle.title,
                duration_s=bundle.duration_s,
                source_lang="vi",
                timeline_source="innertube_native_vi",
                is_native_vi=True,
            )
            return {
                "ok": True,
                "media_key": media_key,
                "title": bundle.title,
                "native_vi_passthrough": True,
                "caption_http_status": int(getattr(bundle, "caption_http_status", 0) or 0),
                "timeline_source": "innertube_native_vi",
                "total_cues": 0,
                "first_cue_pts_s": None,
            }

        # Tier-1B: Browser-First authenticated caption payload (zero backend 429!)
        if not bundle.cues and not bundle.is_native_vi and prefetched_caption_body:
            p_lang = self._pick_non_auto_lang(prefetched_caption_lang, bundle.source_lang, preferred_lang)
            p_cues, p_fmt = parse_caption_payload_to_extracted_cues(prefetched_caption_body, default_lang=p_lang)
            if p_cues:
                bundle.cues = p_cues
                bundle.source_lang = p_lang
                bundle.timeline_source = f"browser_prefetched_{p_fmt}"
                if detect_native_vietnamese_media(
                    [c.text for c in p_cues[:20]], title=bundle.title, lang_hint=p_lang
                ):
                    bundle.is_native_vi = True

        # Tier-1C: Backend-to-Browser Relay Fallback (`fetch_caption_url` over `/ws/web-lookahead`)
        # Runs even if ANDROID InnerTube omitted `caption_url` so browser cache / in-page `movie_player` still recovers!
        if (
            not bundle.cues
            and not bundle.is_native_vi
            and browser_caption_fetcher is not None
            and (bundle.caption_url or media_key)
        ):
            relayed_raw: Optional[str | tuple[str, str]] = None
            try:
                relayed_raw = await browser_caption_fetcher(
                    bundle.caption_url or "",
                    media_key,
                    self._pick_non_auto_lang(bundle.source_lang, preferred_lang),
                )
            except Exception:
                relayed_raw = None
            relayed_body = ""
            relayed_lang = ""
            if isinstance(relayed_raw, tuple) and len(relayed_raw) >= 2:
                relayed_body = str(relayed_raw[0] or "")
                relayed_lang = str(relayed_raw[1] or "")
            elif isinstance(relayed_raw, str):
                relayed_body = relayed_raw
            if relayed_body:
                r_lang = self._pick_non_auto_lang(relayed_lang, bundle.source_lang, preferred_lang)
                r_cues, r_fmt = parse_caption_payload_to_extracted_cues(relayed_body, default_lang=r_lang)
                if r_cues:
                    bundle.cues = r_cues
                    bundle.source_lang = r_lang
                    bundle.timeline_source = f"browser_relay_{r_fmt}"
                    if detect_native_vietnamese_media(
                        [c.text for c in r_cues[:20]], title=bundle.title, lang_hint=r_lang
                    ):
                        bundle.is_native_vi = True

        # Register on-demand audio slice fetcher for future seeks / audio fallback (matching exact `vod_extractor` signature!)
        if bundle.audio_url or bundle.video_id:
            async def _fetch_slice(s0: float, s1: float) -> np.ndarray:
                return await fetch_youtube_audio_slice_pcm16k(
                    bundle.video_id or video_id_or_url,
                    start_s=s0,
                    duration_s=max(s1 - s0, 1.0),
                    audio_url=bundle.audio_url,
                    bitrate_bps=bundle.audio_bitrate or 48800,
                )

            self.register_audio_fetcher(media_key, _fetch_slice)

        # Tier-1D: Automatic Audio Pre-Transcription Fallback (`Zone 0` `audio_url` -> `VOD VAD` + `MLX Whisper`)
        # Never stalls with 0 cues on headless/Cinema mode or if timedtext is 429/unavailable!
        if not bundle.cues:
            zone0_start = max(0.0, float(playhead_s) - 2.0)
            zone0_dur = 45.0
            if (
                audio_fallback_if_no_captions
                and not bundle.is_native_vi
                and (bundle.audio_url or bundle.video_id)
            ):
                zone0_pcm = await fetch_youtube_audio_slice_pcm16k(
                    bundle.video_id or video_id_or_url,
                    start_s=zone0_start,
                    duration_s=zone0_dur,
                    audio_url=bundle.audio_url,
                    bitrate_bps=bundle.audio_bitrate or 48800,
                )
                if len(zone0_pcm) >= 1600:
                    self.store_speaker_audio(source_id, zone0_start, zone0_pcm)
                    eff_lang = bundle.source_lang if bundle.source_lang and bundle.source_lang != "auto" else preferred_lang
                    ctx = self.prepass_media_context(
                        media_key=media_key,
                        texts=[bundle.title] if bundle.title else [],
                        canonical_url=canonical_url,
                        title=bundle.title,
                        duration_s=bundle.duration_s,
                        source_lang=eff_lang or "auto",
                        timeline_source="innertube_audio_asr_fallback",
                        is_native_vi=False,
                    )
                    self.submit_audio_window(
                        source_id=source_id,
                        source_kind=source_kind,
                        pts_offset_s=zone0_start,
                        pcm_16k=zone0_pcm,
                        source_lang=eff_lang or "auto",
                        dispatch_locally=dispatch_locally,
                        priority=PriorityLevel.P0_URGENT,
                        vod_mode=True,
                        contiguous_stream=False,
                    )
                    return {
                        "ok": True,
                        "media_key": media_key,
                        "title": bundle.title,
                        "source_lang": eff_lang or "auto",
                        "genre_profile": ctx.profile.content_type,
                        "timeline_source": "innertube_audio_asr_fallback",
                        "caption_http_status": int(getattr(bundle, "caption_http_status", 0) or 0),
                        "fallback_mode": "audio_pretranscription",
                        "total_cues": 0,
                        "first_cue_pts_s": None,
                        "has_zone0_audio": True,
                        "audio_fallback_dispatched": True,
                    }
            return {
                "ok": False,
                "reason": "no_innertube_captions",
                "caption_http_status": int(getattr(bundle, "caption_http_status", 0) or 0),
                "media_key": media_key,
                "video": video_id_or_url,
            }

        raw_sub_cues = [
            SubCue(
                pts_start=c.pts_start,
                pts_end=c.pts_end,
                text=c.text,
                lang=c.lang,
                raw_speaker_hint=c.raw_speaker_hint,
                inline_cue=c.inline_cue,
                is_music=c.is_music,
                is_inner_monologue=c.is_inner_monologue,
            )
            for c in bundle.cues
        ]
        stitched = stitch_subtitle_cues(raw_sub_cues)
        if not stitched:
            return {"ok": False, "reason": "empty_after_stitch", "media_key": media_key}

        # Mark OP/ED singing blocks cleanly via `mark_op_ed_music_cues`
        ext_for_music = [
            ExtractedCue(
                pts_start=c.pts_start,
                pts_end=c.pts_end,
                text=c.text,
                lang=c.lang,
                raw_speaker_hint=c.raw_speaker_hint,
                inline_cue=c.inline_cue,
                is_music=c.is_music,
                is_inner_monologue=c.is_inner_monologue,
            )
            for c in stitched
        ]
        mark_op_ed_music_cues(ext_for_music)
        for idx, (c, em) in enumerate(zip(stitched, ext_for_music)):
            c.is_music = em.is_music
            c.seg_index = idx

        # Whole-video immutable context pre-pass & native-VI guard
        all_texts = [c.text for c in stitched if not c.is_music]
        ctx = self.prepass_media_context(
            media_key=media_key,
            texts=all_texts,
            canonical_url=canonical_url,
            title=bundle.title,
            duration_s=bundle.duration_s,
            source_lang=bundle.source_lang,
            timeline_source=bundle.timeline_source or "innertube_json3",
            is_native_vi=bundle.is_native_vi,
        )

        # Persist full VOD segment table in `CUE_PARSED` (or `MUSIC_PASSTHROUGH` / `NATIVE_VI_PASSTHROUGH`),
        # preserving any already-synthesized `AUDIO_READY` rows from a previous session!
        existing_ready = {
            r.seg_index
            for r in self.dub_cache.get_vod_segments(media_key, states=["AUDIO_READY"], include_audio=False)
        }
        vod_rows: list[VODSegmentRecord] = []
        for idx, c in enumerate(stitched):
            if idx in existing_ready:
                continue
            nxt_start = stitched[idx + 1].pts_start if idx + 1 < len(stitched) else None
            st_init = (
                "NATIVE_VI_PASSTHROUGH"
                if bundle.is_native_vi
                else ("MUSIC_PASSTHROUGH" if c.is_music else "CUE_PARSED")
            )
            vod_rows.append(
                VODSegmentRecord(
                    media_key=media_key,
                    seg_index=idx,
                    start_s=c.pts_start,
                    end_s=c.pts_end,
                    next_start_s=nxt_start,
                    raw_speaker_hint=c.raw_speaker_hint,
                    source_text=c.text,
                    inline_cue=c.inline_cue,
                    state=st_init,
                    budget_s=compute_slot_budget(c.pts_start, c.pts_end, nxt_start),
                    source_lang=c.lang,
                )
            )
        if vod_rows:
            self.dub_cache.upsert_vod_segments(vod_rows)

        first_spoken = next((c.pts_start for c in stitched if not c.is_music), stitched[0].pts_start)
        if bundle.is_native_vi:
            return {
                "ok": True,
                "media_key": media_key,
                "title": bundle.title,
                "native_vi_passthrough": True,
                "caption_http_status": int(getattr(bundle, "caption_http_status", 0) or 0),
                "timeline_source": bundle.timeline_source or "innertube_native_vi",
                "total_cues": len(stitched),
                "first_cue_pts_s": round(first_spoken, 3),
                "genre_profile": ctx.profile.content_type,
            }

        # Fetch Zone-0 reference audio & run 2-stage Mean-Centered Global Cast Clustering
        zone0_start = max(0.0, float(playhead_s) - 2.0)
        zone0_dur = 45.0
        zone0_pcm = np.zeros(0, dtype=np.float32)
        if fetch_zone0_audio and (bundle.audio_url or bundle.video_id):
            zone0_pcm = await fetch_youtube_audio_slice_pcm16k(
                bundle.video_id or video_id_or_url,
                start_s=zone0_start,
                duration_s=zone0_dur,
                audio_url=bundle.audio_url,
                bitrate_bps=bundle.audio_bitrate or 48800,
            )
            if len(zone0_pcm) >= 1600:
                self.store_speaker_audio(source_id, zone0_start, zone0_pcm)
                await self._run_zone_global_cast_clustering(
                    media_key=media_key,
                    cues=stitched,
                    pcm_16k=zone0_pcm,
                    pcm_offset_s=zone0_start,
                )

        # Replay already-ready SQLite FLAC segments & dispatch P0 Urgent + P1 Near + P2 Background (+180s horizon)
        disp = await self.dispatch_vod_window_from_db(
            source_id=source_id,
            source_kind=source_kind,
            playhead_s=playhead_s,
            window_pcm_16k=zone0_pcm if len(zone0_pcm) >= 1600 else None,
            window_pts_offset_s=zone0_start,
            dispatch_locally=dispatch_locally,
        )

        return {
            "ok": True,
            "media_key": media_key,
            "title": bundle.title,
            "source_lang": bundle.source_lang,
            "genre_profile": ctx.profile.content_type,
            "timeline_source": bundle.timeline_source or "innertube_json3",
            "caption_http_status": int(getattr(bundle, "caption_http_status", 0) or 0),
            "total_cues": len(stitched),
            "first_cue_pts_s": round(first_spoken, 3),
            "replayed_ready": disp["replayed_ready"],
            "p0_dispatched": disp["p0_dispatched"],
            "p1_queued": disp["p1_queued"],
            "p2_queued": disp["p2_queued"],
            "has_zone0_audio": len(zone0_pcm) >= 1600,
        }

    async def dispatch_vod_window_from_db(
        self,
        source_id: str,
        source_kind: SourceKind,
        playhead_s: float,
        *,
        window_pcm_16k: Optional[np.ndarray] = None,
        window_pts_offset_s: float = 0.0,
        dispatch_locally: bool = False,
    ) -> dict:
        """
        True DB-First VOD Dispatcher (used on initial ingest, seeks, and rolling forward playback):
        1. Replays any `AUDIO_READY` SQLite `FLAC` rows in `[playhead - 0.5 .. playhead + 30s]` in ~1-3ms!
        2. Dispatches un-synthesized rows in `[playhead - 0.5 .. playhead + 22s]` immediately as `P0_URGENT`.
        3. Queues `[+22 .. +65s]` as `P1_NEAR` and `[+65 .. +180s]` (in 20-cue chunks) as `P2_BACKGROUND`,
           preserving canonical global `seg_index` on every `SubCue`!
        """
        lease = self.router.active_lease
        if lease is None or lease.source_id != source_id or self.is_ad_active(source_id):
            return {"replayed_ready": 0, "p0_dispatched": 0, "p1_queued": 0, "p2_queued": 0}

        media_key = normalize_media_key(lease.media_ref, source_id)
        rows = self.dub_cache.get_vod_segments(
            media_key,
            start_s=max(0.0, float(playhead_s) - 0.5),
            end_s=float(playhead_s) + 180.0,
            include_audio=True,
        )
        if not rows:
            # Cold-open handling: if no cue starts within +180s, check for first upcoming cue anywhere
            all_ahead = self.dub_cache.get_vod_segments(
                media_key,
                start_s=max(0.0, float(playhead_s) - 0.5),
                include_audio=False,
            )
            if not all_ahead:
                return {"replayed_ready": 0, "p0_dispatched": 0, "p1_queued": 0, "p2_queued": 0}
            rows = all_ahead[:12]

        eff_epoch = lease.play_epoch
        dispatched_set = self._dispatched_vod_segs.setdefault((source_id, eff_epoch, media_key), set())
        replayed = 0
        p0_cues: list[SubCue] = []
        p1_cues: list[SubCue] = []
        p2_cues: list[SubCue] = []

        for r in rows:
            if self._is_already_covered(source_id, eff_epoch, r.start_s, r.end_s):
                continue
            if r.state == "AUDIO_READY" and r.audio_flac and r.start_s <= playhead_s + 30.0:
                flac_b = bytes(r.audio_flac)
                wav_b = flac_to_wav_bytes(flac_b)
                self.pipeline._seq += 1
                self._seg_counter += 1
                utt = DubbedUtterance(
                    seq=self.pipeline._seq,
                    source_lang=r.source_lang or "auto",
                    source_text=r.source_text,
                    vi_text=r.vi_text,
                    emotion=r.emotion or "neutral",
                    emotion_vi=EMOTION_LABELS_VI.get(r.emotion or "neutral", "Tự nhiên"),
                    gender=r.gender or "female",
                    voice_used=r.voice_used or "vieneu_turbo",
                    tts_engine=r.engine_used or "vieneu_turbo",
                    translator_engine="vod_sqlite_db",
                    wav_bytes=wav_b,
                    sample_rate=48000,
                    audio_duration_s=r.audio_dur_s or max(r.end_s - r.start_s, 0.5),
                    asr_ms=0,
                    translate_ms=0,
                    tts_ms=0,
                    total_ms=0,
                    timestamp=time.time(),
                    speaker_id=r.speaker_id or "spk_1",
                    speaker_name=r.speaker_name or r.raw_speaker_hint or "NV1",
                    speaker_color=r.speaker_color or "#38bdf8",
                    speaker_similarity=1.0,
                    pronoun_pair=r.pronoun_pair or "",
                )
                seg = ScheduledDubSegment(
                    seg_id=f"seg_{self._seg_counter}",
                    source_id=source_id,
                    source_kind=source_kind,
                    play_epoch=eff_epoch,
                    pts_start=r.start_s,
                    pts_end=max(r.end_s, r.start_s + utt.audio_duration_s),
                    wav_bytes=wav_b,
                    flac_bytes=flac_b,
                    sample_rate=48000,
                    duration_s=utt.audio_duration_s,
                    utterance=utt,
                    cache_hit=True,
                    session_id=self._source_session_ids.get(source_id, ""),
                    seg_index=r.seg_index,
                    media_key=media_key,
                )
                async with self._lock:
                    self._mark_span_covered(source_id, eff_epoch, r.start_s, r.end_s)
                    if dispatch_locally:
                        self._scheduled.append(seg)
                        self._scheduled.sort(key=lambda s: s.pts_start)
                if dispatch_locally:
                    self._wakeup.set()
                for cb in self._on_segment_ready:
                    try:
                        await cb(seg)
                    except Exception:
                        pass
                replayed += 1
                continue

            if r.state in ("AUDIO_READY", "SYNTHESIZING"):
                continue
            if r.seg_index in dispatched_set:
                continue

            cue_obj = SubCue(
                pts_start=r.start_s,
                pts_end=r.end_s,
                text=r.source_text,
                lang=r.source_lang or "auto",
                raw_speaker_hint=r.raw_speaker_hint,
                inline_cue=r.inline_cue,
                is_music=(r.state == "MUSIC_PASSTHROUGH"),
                seg_index=r.seg_index,
            )
            dispatched_set.add(r.seg_index)
            if r.start_s <= playhead_s + 22.0:
                if len(p0_cues) < 16:
                    p0_cues.append(cue_obj)
                else:
                    p1_cues.append(cue_obj)
            elif r.start_s <= playhead_s + 65.0:
                p1_cues.append(cue_obj)
            else:
                p2_cues.append(cue_obj)

        # Cold-open: if no cue within +22s, promote first upcoming batch from p1/p2 to P1 so it's ready before playhead arrives
        if not p0_cues and not p1_cues and p2_cues:
            p1_cues = p2_cues[:12]
            p2_cues = p2_cues[12:]

        src_lang = rows[0].source_lang if rows else None
        if p0_cues:
            self.submit_cues_window(
                source_id=source_id,
                source_kind=source_kind,
                cues=p0_cues,
                window_pcm_16k=window_pcm_16k,
                window_pts_offset_s=window_pts_offset_s,
                stitch=False,
                source_lang=src_lang,
                dispatch_locally=dispatch_locally,
                priority=PriorityLevel.P0_URGENT,
            )
        for i in range(0, len(p1_cues), 20):
            self.enqueue_priority_cues(
                source_id=source_id,
                source_kind=source_kind,
                cues=p1_cues[i : i + 20],
                priority=PriorityLevel.P1_NEAR,
                source_lang=src_lang,
                dispatch_locally=dispatch_locally,
                stitch=False,
            )
        for i in range(0, len(p2_cues), 20):
            self.enqueue_priority_cues(
                source_id=source_id,
                source_kind=source_kind,
                cues=p2_cues[i : i + 20],
                priority=PriorityLevel.P2_BACKGROUND,
                source_lang=src_lang,
                dispatch_locally=dispatch_locally,
                stitch=False,
            )

        return {
            "replayed_ready": replayed,
            "p0_dispatched": len(p0_cues),
            "p1_queued": len(p1_cues),
            "p2_queued": len(p2_cues),
        }

    async def _run_zone_global_cast_clustering(
        self,
        media_key: str,
        cues: list[SubCue],
        pcm_16k: np.ndarray,
        pcm_offset_s: float,
    ) -> int:
        if len(pcm_16k) < 4800 or not self.pipeline.config.speaker_tracking:
            return 0
        pcm_end_s = pcm_offset_s + len(pcm_16k) / 16000.0
        seg_inputs: list[VODCastSegmentInput] = []
        for idx, c in enumerate(cues):
            if c.is_music or c.pts_end <= pcm_offset_s or c.pts_start >= pcm_end_s:
                continue
            s0 = max(int(round((c.pts_start - pcm_offset_s) * 16000)), 0)
            s1 = min(int(round((c.pts_end - pcm_offset_s) * 16000)), len(pcm_16k))
            if s1 - s0 < 4800:
                continue
            sl = pcm_16k[s0:s1]
            ac, emb = await asyncio.to_thread(self.pipeline._profile_and_embed_sync, sl)
            if emb is not None:
                seg_inputs.append(
                    VODCastSegmentInput(
                        seg_index=idx,
                        embedding=emb,
                        acoustic=ac,
                        text=c.text,
                        audio_16k=sl,
                        raw_speaker_hint=c.raw_speaker_hint,
                    )
                )
        if not seg_inputs:
            return 0

        cfg = self.pipeline.config
        avail = self.pipeline.tts.list_voice_ids(cfg.tts_engine)
        res = await asyncio.to_thread(
            cluster_vod_cast,
            seg_inputs,
            tts_engine=cfg.tts_engine,
            available_voices=avail,
            max_speakers=cfg.max_speakers,
        )
        if not res.profiles:
            return 0

        cast_rows: list[VODCastRecord] = []
        for p in res.profiles:
            cast_rows.append(
                VODCastRecord(
                    media_key=media_key,
                    speaker_id=p.speaker_id,
                    display_name=p.name,
                    gender=p.gender,
                    voice_id=p.voice_id or "",
                    pitch_st=p.pitch_offset_st,
                    centroid_f32=p.centroid.astype(np.float32).tobytes(),
                    golden_ref_flac=p.golden_ref_flac,
                    golden_snr_db=p.golden_snr_db,
                    pronoun_self=p.pronoun_self,
                    pronoun_addr=p.pronoun_addr,
                )
            )
        self.dub_cache.upsert_vod_cast(cast_rows)
        for seg_idx, spk_id in res.seg_to_speaker.items():
            self.dub_cache.transition_vod_segment_state(
                media_key, seg_idx, "DIARIZED", speaker_id=spk_id
            )
        tracker = self.cast_registry.get(media_key)
        load_vod_cast_profiles(tracker, cast_rows)
        self._sync_active_cast_to_pipeline(media_key)
        if self.pipeline._on_cast_change is not None:
            try:
                await self.pipeline._on_cast_change()
            except Exception:
                pass
        return len(res.profiles)

    def cancel_outside_window(
        self,
        source_id: str,
        playhead_s: float,
        window_s: Optional[float] = None,
        back_grace_s: float = 2.0,
    ) -> int:
        """
        Immediately cancel pending/in-flight lookahead synthesis jobs and scheduled segments
        for `source_id` outside `[playhead_s - back_grace_s, playhead_s + window_s]`.
        """
        eff_win = float(window_s) if window_s is not None else self.lookahead_window_s
        min_pts = float(playhead_s) - float(back_grace_s)
        max_pts = float(playhead_s) + eff_win
        cancelled = 0

        for jid, job in list(self._inflight_jobs.items()):
            if job.source_id != source_id:
                continue
            outside = (job.window_end_s < min_pts) or (job.window_start_s > max_pts)
            if outside and not job.cancelled:
                job.cancelled = True
                if not job.task.done():
                    job.task.cancel()
                self._inflight_jobs.pop(jid, None)
                cancelled += 1

        before_sched = len(self._scheduled)
        self._scheduled = [
            s
            for s in self._scheduled
            if not (s.source_id == source_id and (s.pts_end < min_pts or s.pts_start > max_pts))
        ]
        dropped_sched = before_sched - len(self._scheduled)

        for key, ranges in list(self._covered_ranges.items()):
            if key[0] == source_id:
                self._covered_ranges[key] = [
                    (a, b) for (a, b) in ranges if not (b < min_pts or a > max_pts)
                ]

        total_cancelled = cancelled + dropped_sched
        self._cancelled_jobs_count += cancelled
        return total_cancelled

    def update_clock(
        self,
        source_id: str,
        playhead_s: float,
        paused: bool = False,
        playback_rate: float = 1.0,
        anchor_mono: Optional[float] = None,
    ) -> None:
        st = self._clocks.get(source_id)
        now = anchor_mono if anchor_mono is not None else time.monotonic()
        if st is None:
            self._clocks[source_id] = _SourceClockState(
                anchor_pts_s=float(playhead_s),
                anchor_mono=now,
                playback_rate=max(float(playback_rate), 0.1),
                paused=bool(paused),
            )
        else:
            st.anchor_pts_s = float(playhead_s)
            st.anchor_mono = now
            st.playback_rate = max(float(playback_rate), 0.1)
            st.paused = bool(paused)
        self._wakeup.set()

    def get_playhead(self, source_id: str) -> float:
        st = self._clocks.get(source_id)
        return st.current_pts() if st is not None else 0.0

    def pending_count(self, source_id: Optional[str] = None) -> int:
        if source_id is None:
            return len(self._scheduled)
        return sum(1 for s in self._scheduled if s.source_id == source_id)

    def buffered_ahead_s(self, source_id: str) -> float:
        cur = self.get_playhead(source_id)
        ends = [s.pts_end for s in self._scheduled if s.source_id == source_id and s.pts_end >= cur]
        if not ends:
            return 0.0
        return round(max(ends) - cur, 2)

    async def _handle_router_flush(self, source_id: str, reason: str, new_pts_s: float, new_epoch: int) -> None:
        async with self._lock:
            if reason == "pause":
                clk = self._clocks.get(source_id)
                if clk is not None:
                    clk.anchor_pts_s = new_pts_s
                    clk.anchor_mono = time.monotonic()
                    clk.paused = True
                self._wakeup.set()
                return

            if reason == "seek":
                # 1. Cancel ONLY queued/in-flight jobs and segments outside [new_pts_s - 2s, new_pts_s + window_s]
                self.cancel_outside_window(source_id, new_pts_s, window_s=self.lookahead_window_s, back_grace_s=2.0)
                max_pts = float(new_pts_s) + self.lookahead_window_s

                # 2. Promote surviving in-window lookahead jobs to `new_epoch` so short seeks never discard ready work
                for job in list(self._inflight_jobs.values()):
                    if job.source_id == source_id and not job.cancelled:
                        job.play_epoch = new_epoch

                # 3. Drop pre-seek (< new_pts_s) or out-of-window local scheduled segments; promote future in-window ones
                kept_sched: list[ScheduledDubSegment] = []
                for s in self._scheduled:
                    if s.source_id != source_id:
                        kept_sched.append(s)
                    elif s.pts_start >= float(new_pts_s) - 0.05 and s.pts_start <= max_pts:
                        s.play_epoch = new_epoch
                        kept_sched.append(s)
                self._scheduled = kept_sched

                for key in list(self._covered_ranges.keys()):
                    if key[0] == source_id and key[1] < new_epoch:
                        self._covered_ranges.pop(key, None)
                for dkey in list(self._dispatched_vod_segs.keys()):
                    if dkey[0] == source_id and dkey[1] < new_epoch:
                        self._dispatched_vod_segs.pop(dkey, None)
                if any(s.source_id == source_id for s in self._scheduled):
                    cov = self._covered_ranges.setdefault((source_id, new_epoch), [])
                    for s in self._scheduled:
                        if s.source_id == source_id:
                            cov.append((s.pts_start, s.pts_end))

                self._vod_carry_by_source.pop(source_id, None)
                self.update_clock(source_id, new_pts_s, paused=False)
                self._wakeup.set()
                return

            # Non-seek epoch invalidation (`released`, `heartbeat_timeout`, `reset`, `preempted`, `media_change`)
            for jid, job in list(self._inflight_jobs.items()):
                if job.source_id == source_id and (
                    job.play_epoch < new_epoch
                    or reason in ("released", "heartbeat_timeout", "reset", "preempted", "media_change")
                ):
                    if not job.cancelled:
                        job.cancelled = True
                        if not job.task.done():
                            job.task.cancel()
                        self._cancelled_jobs_count += 1
                    self._inflight_jobs.pop(jid, None)

            self._scheduled = [
                s
                for s in self._scheduled
                if not (s.source_id == source_id and s.play_epoch < new_epoch)
            ]
            for key in list(self._covered_ranges.keys()):
                if key[0] == source_id and key[1] < new_epoch:
                    self._covered_ranges.pop(key, None)
            for dkey in list(self._dispatched_vod_segs.keys()):
                if dkey[0] == source_id:
                    self._dispatched_vod_segs.pop(dkey, None)
            if reason in ("released", "heartbeat_timeout", "reset", "media_change", "seek"):
                self._vod_carry_by_source.pop(source_id, None)
            if reason in ("released", "heartbeat_timeout", "reset"):
                self._clocks.pop(source_id, None)
                self._speaker_audio_cache.pop(source_id, None)
                self._source_ad_active.pop(source_id, None)
        self._wakeup.set()

    def store_speaker_audio(self, source_id: str, pts_offset_s: float, pcm_16k: np.ndarray) -> None:
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size < 1600:
            return
        start_s = max(float(pts_offset_s), 0.0)
        end_s = start_s + (arr.size / 16000.0)
        chunks = self._speaker_audio_cache.setdefault(source_id, [])
        chunks[:] = [(a, b, w) for (a, b, w) in chunks if abs(a - start_s) > 0.20]
        chunks.append((start_s, end_s, arr))
        chunks.sort(key=lambda x: x[0])
        if len(chunks) > 16:
            del chunks[:-16]

    def _slice_cached_speaker_audio(self, source_id: str, pts_start: float, pts_end: float) -> np.ndarray:
        chunks = self._speaker_audio_cache.get(source_id)
        if not chunks or pts_end <= pts_start:
            return np.zeros(0, dtype=np.float32)
        pieces: list[np.ndarray] = []
        for seg_a, seg_b, arr in chunks:
            ov_a = max(pts_start, seg_a)
            ov_b = min(pts_end, seg_b)
            if ov_b - ov_a >= 0.08:
                i0 = max(int(round((ov_a - seg_a) * 16000)), 0)
                i1 = min(int(round((ov_b - seg_a) * 16000)), len(arr))
                if i1 > i0:
                    pieces.append(arr[i0:i1])
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        joined = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        return joined if len(joined) >= 1600 else np.zeros(0, dtype=np.float32)

    def _is_already_covered(self, source_id: str, play_epoch: int, pts_start: float, pts_end: float) -> bool:
        """Read-only duplicate check (F02 fix: NEVER mutates `_covered_ranges` before synthesis succeeds!)."""
        key = (source_id, play_epoch)
        existing = self._covered_ranges.get(key)
        if not existing:
            return False
        dur = max(pts_end - pts_start, 1e-3)
        for a, b in existing:
            overlap = min(pts_end, b) - max(pts_start, a)
            if overlap > 0.45 * min(dur, max(b - a, 1e-3)):
                return True
        return False

    def _mark_span_covered(self, source_id: str, play_epoch: int, pts_start: float, pts_end: float) -> None:
        key = (source_id, play_epoch)
        existing = self._covered_ranges.setdefault(key, [])
        existing.append((pts_start, pts_end))
        if len(existing) > 400:
            del existing[:150]

    def _split_span_turns(self, span: LookaheadSpan, tracker=None) -> list[LookaheadSpan]:
        dur = span.pts_end - span.pts_start
        if span.preset_text or not self.pipeline.config.speaker_tracking or dur < 1.25 or len(span.audio_16k) < 16000:
            return [span]
        spk_tr = tracker if tracker is not None else self.pipeline.speakers
        sub_wavs = spk_tr.split_turn_changes(span.audio_16k)
        if len(sub_wavs) <= 1:
            return [span]
        out: list[LookaheadSpan] = []
        cursor = span.pts_start
        total_samples = max(sum(len(w) for w in sub_wavs), 1)
        total_dur = max(span.pts_end - span.pts_start, len(span.audio_16k) / 16000.0)
        for w in sub_wavs:
            sub_dur = total_dur * (len(w) / float(total_samples))
            if len(w) >= int(16000 * 0.40):
                out.append(
                    LookaheadSpan(
                        pts_start=cursor,
                        pts_end=cursor + sub_dur,
                        audio_16k=w,
                    )
                )
            cursor += sub_dur
        return out or [span]

    def _effective_job_epoch(self, source_id: str, fallback_epoch: int, job_id: Optional[str]) -> int:
        if job_id is not None:
            job = self._inflight_jobs.get(job_id)
            if job is not None:
                return job.play_epoch
        return fallback_epoch

    def _is_job_aborted(self, source_id: str, play_epoch: int, job_id: Optional[str]) -> bool:
        cur_lease = self.router.active_lease
        if cur_lease is None or cur_lease.source_id != source_id:
            return True
        if job_id is not None:
            job = self._inflight_jobs.get(job_id)
            if job is None or job.cancelled:
                return True
            return cur_lease.play_epoch != job.play_epoch
        return cur_lease.play_epoch != play_epoch

    async def process_audio_window(
        self,
        source_id: str,
        source_kind: SourceKind,
        pts_offset_s: float,
        pcm_16k: np.ndarray,
        source_lang: Optional[str] = None,
        dispatch_locally: bool = True,
        vod_mode: bool = True,
        contiguous_stream: bool = False,
        _job_id: Optional[str] = None,
    ) -> list[ScheduledDubSegment]:
        if self.is_ad_active(source_id):
            return []
        lease = self.router.active_lease
        if lease is None or lease.source_id != source_id:
            return []
        play_epoch = lease.play_epoch

        scan_pcm = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        scan_offset_s = float(pts_offset_s)
        if contiguous_stream and source_id in self._vod_carry_by_source:
            carry_pts, carry_arr = self._vod_carry_by_source.pop(source_id)
            carry_end = carry_pts + (len(carry_arr) / 16000.0)
            if abs(scan_offset_s - carry_end) <= 0.30 and len(carry_arr) > 0:
                scan_pcm = np.concatenate([carry_arr, scan_pcm])
                scan_offset_s = carry_pts

        cfg = self.pipeline.config
        carry_out: list[tuple[float, np.ndarray]] = []
        raw_spans = await asyncio.to_thread(
            scan_utterances_with_pts,
            scan_pcm,
            scan_offset_s,
            cfg.vad_threshold,
            cfg.vod_min_silence_ms if vod_mode else cfg.min_silence_ms,
            cfg.vod_min_utterance_s if vod_mode else cfg.min_utterance_s,
            cfg.vod_max_utterance_s if vod_mode else cfg.max_utterance_s,
            vod_mode,
            not contiguous_stream,
            carry_out if contiguous_stream else None,
        )
        if contiguous_stream and carry_out:
            self._vod_carry_by_source[source_id] = carry_out[-1]

        if not raw_spans or self._is_job_aborted(source_id, play_epoch, _job_id):
            return []

        media_key = normalize_media_key(lease.media_ref, source_id)
        media_tracker = self._get_media_tracker(media_key)
        split_spans: list[LookaheadSpan] = []
        for sp in raw_spans:
            split_spans.extend(await asyncio.to_thread(self._split_span_turns, sp, media_tracker))

        return await self._process_spans(
            source_id=source_id,
            source_kind=source_kind,
            play_epoch=play_epoch,
            spans=split_spans,
            source_lang=source_lang,
            dispatch_locally=dispatch_locally,
            job_id=_job_id,
        )

    async def process_cues_window(
        self,
        source_id: str,
        source_kind: SourceKind,
        cues: list[SubCue],
        window_pcm_16k: Optional[np.ndarray] = None,
        window_pts_offset_s: float = 0.0,
        stitch: bool = True,
        source_lang: Optional[str] = None,
        dispatch_locally: bool = True,
        _job_id: Optional[str] = None,
    ) -> list[ScheduledDubSegment]:
        if self.is_ad_active(source_id):
            return []
        lease = self.router.active_lease
        if lease is None or lease.source_id != source_id or not cues:
            return []
        play_epoch = lease.play_epoch

        clean_cues = stitch_subtitle_cues(cues) if stitch else list(cues)
        if len(clean_cues) > 24 and window_pcm_16k is None:
            cur_pts = max(self.get_playhead(source_id), lease.playhead_s)
            clean_cues = [
                c for c in clean_cues if c.pts_end >= (cur_pts - 2.0) and c.pts_start <= (cur_pts + self.lookahead_window_s)
            ][:24]
            if not clean_cues:
                return []

        media_key = normalize_media_key(lease.media_ref, source_id)
        fetcher = self._audio_fetchers.get(media_key)
        fetched_pcm: Optional[np.ndarray] = None
        fetched_offset_s = 0.0

        # Branch A active audio-slice fallback (F10): fetch or briefly await MSE reference audio before locking gender!
        if (
            window_pcm_16k is None
            and self.pipeline.config.voice_mode == "auto_gender"
            and clean_cues
        ):
            missing_audio = all(
                len(self._slice_cached_speaker_audio(source_id, c.pts_start, c.pts_end)) < 1600
                for c in clean_cues[:3]
                if not c.is_music
            )
            if missing_audio and fetcher is not None:
                s0 = max(0.0, min(c.pts_start for c in clean_cues) - 0.5)
                s1 = min(max(c.pts_end for c in clean_cues) + 0.5, s0 + 35.0)
                try:
                    fetched_pcm = await fetcher(s0, s1)
                    fetched_offset_s = s0
                    if len(fetched_pcm) >= 1600:
                        self.store_speaker_audio(source_id, s0, fetched_pcm)
                except Exception:
                    fetched_pcm = None
            elif missing_audio and source_id in self._speaker_audio_cache:
                # MSE audio stream is active for this tab; wait up to 350ms for matching PTS chunk to arrive
                deadline = time.monotonic() + 0.35
                while time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
                    if any(
                        len(self._slice_cached_speaker_audio(source_id, c.pts_start, c.pts_end)) >= 1600
                        for c in clean_cues[:3]
                        if not c.is_music
                    ):
                        break

        spans: list[LookaheadSpan] = []
        for c in clean_cues:
            audio_slice = np.zeros(0, dtype=np.float32)
            if window_pcm_16k is not None and len(window_pcm_16k) > 0:
                s0 = max(int(round((c.pts_start - window_pts_offset_s) * 16000)), 0)
                s1 = min(int(round((c.pts_end - window_pts_offset_s) * 16000)), len(window_pcm_16k))
                if s1 - s0 >= 1600:
                    audio_slice = window_pcm_16k[s0:s1]
            if len(audio_slice) < 1600 and fetched_pcm is not None and len(fetched_pcm) > 0:
                s0 = max(int(round((c.pts_start - fetched_offset_s) * 16000)), 0)
                s1 = min(int(round((c.pts_end - fetched_offset_s) * 16000)), len(fetched_pcm))
                if s1 - s0 >= 1600:
                    audio_slice = fetched_pcm[s0:s1]
            if len(audio_slice) < 1600:
                audio_slice = self._slice_cached_speaker_audio(source_id, c.pts_start, c.pts_end)
            spans.append(
                LookaheadSpan(
                    pts_start=c.pts_start,
                    pts_end=c.pts_end,
                    audio_16k=audio_slice,
                    preset_text=c.text,
                    preset_lang=c.lang,
                    raw_speaker_hint=c.raw_speaker_hint,
                    inline_cue=c.inline_cue,
                    is_music=c.is_music,
                    is_inner_monologue=c.is_inner_monologue,
                    seg_index=c.seg_index,
                )
            )

        return await self._process_spans(
            source_id=source_id,
            source_kind=source_kind,
            play_epoch=play_epoch,
            spans=spans,
            source_lang=source_lang,
            dispatch_locally=dispatch_locally,
            job_id=_job_id,
        )

    async def _emit_passthrough_segment(
        self,
        *,
        source_id: str,
        source_kind: SourceKind,
        eff_seg_epoch: int,
        media_key: str,
        sp: LookaheadSpan,
        source_lang: str,
        display_text: str,
        is_music: bool,
        is_native_vi: bool,
        dispatch_locally: bool,
    ) -> ScheduledDubSegment:
        self.pipeline._seq += 1
        self._seg_counter += 1
        sid = "music" if is_music else "native_vi"
        sname = "♪ Nhạc nền" if is_music else "Tiếng Việt gốc"
        scolor = "#a78bfa" if is_music else "#34d399"
        utt = DubbedUtterance(
            seq=self.pipeline._seq,
            source_lang=source_lang,
            source_text=sp.preset_text or display_text,
            vi_text=display_text,
            emotion="neutral",
            emotion_vi="Nhạc nền" if is_music else "Tiếng Việt gốc",
            gender="unknown",
            voice_used="passthrough",
            tts_engine="passthrough",
            translator_engine="passthrough",
            wav_bytes=b"",
            sample_rate=48000,
            audio_duration_s=max(sp.pts_end - sp.pts_start, 0.5),
            asr_ms=0,
            translate_ms=0,
            tts_ms=0,
            total_ms=0,
            timestamp=time.time(),
            speaker_id=sid,
            speaker_name=sname,
            speaker_color=scolor,
            speaker_similarity=1.0,
            pronoun_pair="",
        )
        seg = ScheduledDubSegment(
            seg_id=f"seg_{self._seg_counter}",
            source_id=source_id,
            source_kind=source_kind,
            play_epoch=eff_seg_epoch,
            pts_start=sp.pts_start,
            pts_end=sp.pts_end,
            wav_bytes=b"",
            flac_bytes=b"",
            sample_rate=48000,
            duration_s=max(sp.pts_end - sp.pts_start, 0.5),
            utterance=utt,
            cache_hit=True,
            session_id=self._source_session_ids.get(source_id, ""),
            is_music_passthrough=is_music,
            is_native_vi_passthrough=is_native_vi,
            seg_index=sp.seg_index,
            media_key=media_key,
        )
        async with self._lock:
            self._mark_span_covered(source_id, eff_seg_epoch, sp.pts_start, sp.pts_end)
            if dispatch_locally:
                self._scheduled.append(seg)
                self._scheduled.sort(key=lambda s: s.pts_start)
        if dispatch_locally:
            self._wakeup.set()
        for cb in self._on_segment_ready:
            try:
                await cb(seg)
            except Exception:
                pass
        return seg

    async def _process_spans(
        self,
        source_id: str,
        source_kind: SourceKind,
        play_epoch: int,
        spans: list[LookaheadSpan],
        source_lang: Optional[str] = None,
        dispatch_locally: bool = True,
        job_id: Optional[str] = None,
    ) -> list[ScheduledDubSegment]:
        if self.is_ad_active(source_id):
            return []
        cfg = self.pipeline.config
        lang_cfg = source_lang or cfg.source_lang
        cur_lease_start = self.router.active_lease
        media_key = normalize_media_key(cur_lease_start.media_ref if cur_lease_start else "", source_id)
        self._activate_media_pin(media_key)
        media_tracker = self._get_media_tracker(media_key)
        self._sync_active_cast_to_pipeline(media_key)

        unique_spans: list[LookaheadSpan] = []
        async with self._lock:
            eff_ep = self._effective_job_epoch(source_id, play_epoch, job_id)
            cur_lease_chk = self.router.active_lease
            min_valid_pts = (cur_lease_chk.playhead_s - 2.0) if (cur_lease_chk and cur_lease_chk.source_id == source_id) else -2.0
            for sp in spans:
                if sp.pts_end < min_valid_pts:
                    continue
                if not self._is_already_covered(source_id, eff_ep, sp.pts_start, sp.pts_end):
                    unique_spans.append(sp)
        if not unique_spans:
            return []

        created_segments: list[ScheduledDubSegment] = []
        prepared: list[tuple[LookaheadSpan, AcousticProfile, ASRResult, Optional[SpeakerMatch]]] = []
        cast_changed = False
        prompt_carry: Optional[str] = None

        # Pre-check native Vietnamese video guard across preset text spans
        preset_texts = [sp.preset_text for sp in unique_spans if sp.preset_text and not sp.is_music]
        if preset_texts and media_key not in self._media_native_vi:
            if detect_native_vietnamese_media(preset_texts, lang_cfg):
                self._media_native_vi[media_key] = True

        for sp in unique_spans:
            if self._is_job_aborted(source_id, play_epoch, job_id):
                return created_segments

            eff_ep_now = self._effective_job_epoch(source_id, play_epoch, job_id)

            # OP/ED Music Passthrough: show subtitle only, keep original singer unmuted, 0 TTS!
            if sp.is_music:
                seg_m = await self._emit_passthrough_segment(
                    source_id=source_id,
                    source_kind=source_kind,
                    eff_seg_epoch=eff_ep_now,
                    media_key=media_key,
                    sp=sp,
                    source_lang=sp.preset_lang or lang_cfg,
                    display_text=f"♪ {sp.preset_text.strip()} ♪" if sp.preset_text.strip() else "♪",
                    is_music=True,
                    is_native_vi=False,
                    dispatch_locally=dispatch_locally,
                )
                created_segments.append(seg_m)
                if sp.seg_index >= 0:
                    self.dub_cache.transition_vod_segment_state(media_key, sp.seg_index, "MUSIC_PASSTHROUGH")
                continue

            # Native Vietnamese Passthrough: never double-dub Vietnamese videos!
            if self._media_native_vi.get(media_key, False) and sp.preset_text:
                seg_v = await self._emit_passthrough_segment(
                    source_id=source_id,
                    source_kind=source_kind,
                    eff_seg_epoch=eff_ep_now,
                    media_key=media_key,
                    sp=sp,
                    source_lang="vi",
                    display_text=sp.preset_text.strip(),
                    is_music=False,
                    is_native_vi=True,
                    dispatch_locally=dispatch_locally,
                )
                created_segments.append(seg_v)
                if sp.seg_index >= 0:
                    self.dub_cache.transition_vod_segment_state(media_key, sp.seg_index, "NATIVE_VI_PASSTHROUGH")
                continue

            has_audio = len(sp.audio_16k) >= 1600
            if sp.preset_text:
                det_lang = sp.preset_lang if sp.preset_lang != "auto" else (lang_cfg if lang_cfg != "auto" else _guess_text_lang(sp.preset_text))
                asr_res = ASRResult(
                    text=sp.preset_text.strip(),
                    language=det_lang,
                    confidence=0.99,
                    latency_s=0.0,
                    is_hallucination=False,
                )
                if has_audio:
                    acoustic, emb = await asyncio.to_thread(self.pipeline._profile_and_embed_sync, sp.audio_16k)
                else:
                    dur_c = max(sp.pts_end - sp.pts_start, 0.8)
                    acoustic = AcousticProfile(
                        duration_s=dur_c, rms_db=-20.0, peak_db=-6.0, dynamic_range_db=8.0,
                        f0_median_hz=0.0, f0_std_hz=0.0, voiced_ratio=0.6, speech_rate_wps=3.2,
                        gender="unknown", acoustic_emotion="neutral", energy_norm=0.5,
                    )
                    emb = None
            else:
                async def _run_asr(audio_arr: np.ndarray, pr: Optional[str]) -> ASRResult:
                    async with self.pipeline._asr_lock:
                        self.pipeline.tts.set_whisper_concurrent(True)
                        try:
                            return await asyncio.to_thread(
                                self.pipeline.asr.transcribe,
                                audio_arr,
                                lang_cfg,
                                pr,
                                cfg.whisper_model,
                                media_key,
                            )
                        finally:
                            self.pipeline.tts.set_whisper_concurrent(False)

                (acoustic, emb), asr_res = await asyncio.gather(
                    asyncio.to_thread(self.pipeline._profile_and_embed_sync, sp.audio_16k),
                    _run_asr(sp.audio_16k, prompt_carry),
                )
                if asr_res.is_native_vi:
                    self._media_native_vi[media_key] = True
                    seg_v = await self._emit_passthrough_segment(
                        source_id=source_id,
                        source_kind=source_kind,
                        eff_seg_epoch=eff_ep_now,
                        media_key=media_key,
                        sp=sp,
                        source_lang="vi",
                        display_text=asr_res.text or "",
                        is_music=False,
                        is_native_vi=True,
                        dispatch_locally=dispatch_locally,
                    )
                    created_segments.append(seg_v)
                    continue
                if not asr_res.text or asr_res.is_hallucination:
                    continue
                prompt_carry = asr_res.text if asr_res.confidence >= 0.58 else prompt_carry

            spk_match: Optional[SpeakerMatch] = None
            if cfg.speaker_tracking and emb is not None:
                avail = self.pipeline.tts.list_voice_ids(cfg.tts_engine)
                spk_match = media_tracker.match_or_enroll(
                    emb=emb,
                    acoustic=acoustic,
                    tts_engine=cfg.tts_engine,
                    available_voices=avail,
                )
                if spk_match.is_new:
                    cast_changed = True
                    prof_new = spk_match.profile
                    self.dub_cache.upsert_vod_cast(
                        [
                            VODCastRecord(
                                media_key=media_key,
                                speaker_id=prof_new.speaker_id,
                                display_name=prof_new.name,
                                gender=prof_new.gender,
                                voice_id=prof_new.voice_id or "",
                                pitch_st=prof_new.pitch_offset_st,
                                centroid_f32=prof_new.centroid.astype(np.float32).tobytes(),
                                golden_ref_flac=prof_new.golden_ref_flac,
                                golden_snr_db=prof_new.golden_snr_db,
                                pronoun_self=prof_new.pronoun_self,
                                pronoun_addr=prof_new.pronoun_addr,
                            )
                        ]
                    )

            prepared.append((sp, acoustic, asr_res, spk_match))

        if cast_changed:
            self._sync_active_cast_to_pipeline(media_key)
            if self.pipeline._on_cast_change is not None:
                try:
                    await self.pipeline._on_cast_change()
                except Exception:
                    pass

        if not prepared or self._is_job_aborted(source_id, play_epoch, job_id):
            return created_segments

        batch_inputs: list[BatchTurnInput] = []
        # (sid, sname, scolor, sgender, ssim, pvoice, poff, is_provisional_gender, clone_emb, clone_codes)
        speaker_meta_list: list[
            tuple[str, str, str, str, float, Optional[str], float, bool, Optional[np.ndarray], Optional[np.ndarray]]
        ] = []

        for sp, acoustic, asr_res, spk_match in prepared:
            is_provisional = False
            clone_emb: Optional[np.ndarray] = None
            clone_codes: Optional[np.ndarray] = None
            if spk_match is not None:
                prof = spk_match.profile
                sid = prof.speaker_id
                sname = sp.raw_speaker_hint or prof.name
                scolor = prof.color
                sgender = prof.gender
                ssim = spk_match.similarity
                pvoice: Optional[str] = prof.voice_id
                poff = prof.pitch_offset_st
                aid = spk_match.addressee_id
                aname = spk_match.addressee_name
                agender = spk_match.addressee_gender
                mself = prof.pronoun_self
                maddr = prof.pronoun_addr
                clone_emb = prof.clone_speaker_emb
                clone_codes = prof.clone_ref_codes
                # Zero-Disk one-time actor voice enrollment if user opted into `clone_actor`
                if (
                    cfg.voice_mode == "clone_actor"
                    and clone_emb is None
                    and len(sp.audio_16k) >= 16000
                    and cfg.tts_engine in ("vieneu_turbo", "vieneu_turbo_d3")
                ):
                    try:
                        c_emb, c_codes = await asyncio.to_thread(
                            self.pipeline.tts.enroll_actor_reference,
                            sp.audio_16k,
                            16000,
                            denoise=True,
                        )
                        prof.clone_speaker_emb = c_emb
                        prof.clone_ref_codes = c_codes
                        clone_emb = c_emb
                        clone_codes = c_codes
                        # Persist Zero-Disk actor voice clone into SQLite `vod_cast` for reuse across seeks/reopens
                        self.dub_cache.upsert_vod_cast(
                            [
                                VODCastRecord(
                                    media_key=media_key,
                                    speaker_id=prof.speaker_id,
                                    display_name=prof.name,
                                    gender=prof.gender,
                                    voice_id=prof.voice_id or "",
                                    pitch_st=prof.pitch_offset_st,
                                    centroid_f32=prof.centroid.astype(np.float32).tobytes(),
                                    clone_emb_blob=c_emb.astype(np.float32).tobytes(),
                                    ref_codes_blob=encode_ref_codes_blob(c_codes),
                                    golden_ref_flac=prof.golden_ref_flac,
                                    golden_snr_db=prof.golden_snr_db,
                                    pronoun_self=prof.pronoun_self,
                                    pronoun_addr=prof.pronoun_addr,
                                )
                            ]
                        )
                    except Exception:
                        pass
            else:
                sid = f"hint_{sp.raw_speaker_hint.lower()}" if sp.raw_speaker_hint else "spk_1"
                sname = sp.raw_speaker_hint or "NV1"
                scolor = "#38bdf8"
                if acoustic.gender in ("male", "female"):
                    sgender = acoustic.gender
                else:
                    # F10: If voice_mode is `auto_gender` and no audio was available yet, mark provisional
                    # so we NEVER poison `audio_cache` with a blind `female` lock!
                    sgender = "female"
                    if cfg.voice_mode == "auto_gender" and len(sp.audio_16k) < 1600:
                        is_provisional = True
                ssim = 1.0
                pvoice = None
                poff = 0.0
                aid = None
                aname = None
                agender = None
                mself = ""
                maddr = ""

            ac_tts = AcousticProfile(
                duration_s=max(sp.pts_end - sp.pts_start, acoustic.duration_s),
                rms_db=acoustic.rms_db,
                peak_db=acoustic.peak_db,
                dynamic_range_db=acoustic.dynamic_range_db,
                f0_median_hz=acoustic.f0_median_hz,
                f0_std_hz=acoustic.f0_std_hz,
                voiced_ratio=acoustic.voiced_ratio,
                speech_rate_wps=acoustic.speech_rate_wps,
                gender=sgender,
                acoustic_emotion=acoustic.acoustic_emotion,
                energy_norm=acoustic.energy_norm,
            )
            batch_inputs.append(
                BatchTurnInput(
                    text=asr_res.text,
                    source_lang=asr_res.language,
                    speaker_id=sid,
                    speaker_name=sname,
                    speaker_gender=sgender,
                    addressee_id=aid,
                    addressee_name=aname,
                    addressee_gender=agender,
                    acoustic=ac_tts,
                    manual_pronoun_self=mself,
                    manual_pronoun_addr=maddr,
                )
            )
            speaker_meta_list.append(
                (sid, sname, scolor, sgender, ssim, pvoice, poff, is_provisional, clone_emb, clone_codes)
            )

        enrolled_names = [c["name"] for c in media_tracker.list_characters()]
        ctx_analysis = self._resolve_media_context(
            media_key=media_key,
            batch_texts=[b.text.strip() for b in batch_inputs if b.text.strip()],
            source_lang=lang_cfg,
            enrolled_names=enrolled_names,
        )
        salt = f"{cfg.pronoun_style}:{cfg.translator_engine}"
        seg_ctx_hashes = [
            compute_segment_context_hash(ctx_analysis.profile, ctx_analysis.term_ledger, b_in.text, extra_salt=salt)
            for b_in in batch_inputs
        ]

        # Check persistent SQLite Translation Cache per segment (supports both full & partial window cache hits!)
        cached_tr_results: list[Optional[TranslationResult]] = []
        uncached_indices: list[int] = []
        for idx_b, (b_in, seg_ctx_h) in enumerate(zip(batch_inputs, seg_ctx_hashes)):
            seg_k = build_segment_key(
                b_in.text,
                speaker_id=b_in.speaker_id,
                pronoun_pair=f"{b_in.manual_pronoun_self}:{b_in.manual_pronoun_addr}",
            )
            hit_tr = self.dub_cache.get_translation(media_key, seg_k, seg_ctx_h)
            if hit_tr is not None:
                self.pipeline.translator.relationships.resolve(
                    source_text=b_in.text.strip(),
                    source_lang=hit_tr.source_lang or lang_cfg,
                    pronoun_style=cfg.pronoun_style,
                    speaker_id=b_in.speaker_id,
                    speaker_gender=b_in.speaker_gender or "female",
                    addressee_id=b_in.addressee_id,
                    addressee_gender=b_in.addressee_gender,
                    manual_self=b_in.manual_pronoun_self,
                    manual_addr=b_in.manual_pronoun_addr,
                )
                cached_tr_results.append(
                    TranslationResult(
                        source_text=hit_tr.source_text,
                        source_lang=hit_tr.source_lang,
                        vi_text=hit_tr.vi_text,
                        emotion=hit_tr.emotion,
                        inline_cue=hit_tr.inline_cue,
                        latency_s=0.0,
                        engine_used="sqlite_cache",
                        pronoun_pair=hit_tr.pronoun_pair,
                        quality_score=int(hit_tr.quality_score),
                        domain_profile=ctx_analysis.profile.content_type,
                        context_hash=seg_ctx_h,
                    )
                )
            else:
                cached_tr_results.append(None)
                uncached_indices.append(idx_b)

        if not uncached_indices:
            tr_results = [r for r in cached_tr_results if r is not None]
        else:
            uncached_turns = [batch_inputs[i] for i in uncached_indices]
            fresh_trs = await self.pipeline.translator.translate_batch(
                turns=uncached_turns,
                source_lang=lang_cfg,
                engine=cfg.translator_engine,
                ollama_model=cfg.ollama_model,
                pronoun_style=cfg.pronoun_style,
                window_size=20,
                enrolled_names=enrolled_names,
                media_id=media_key,
                context_analysis=ctx_analysis,
            )
            for orig_i, tr_r in zip(uncached_indices, fresh_trs):
                b_in = batch_inputs[orig_i]
                seg_ctx_h = seg_ctx_hashes[orig_i]
                cached_tr_results[orig_i] = tr_r
                if tr_r.vi_text:
                    seg_k = build_segment_key(
                        b_in.text,
                        speaker_id=b_in.speaker_id,
                        pronoun_pair=f"{b_in.manual_pronoun_self}:{b_in.manual_pronoun_addr}",
                    )
                    self.dub_cache.put_translation(
                        media_key=media_key,
                        segment_key=seg_k,
                        context_hash=seg_ctx_h,
                        source_lang=tr_r.source_lang,
                        source_text=tr_r.source_text,
                        vi_text=tr_r.vi_text,
                        emotion=tr_r.emotion,
                        inline_cue=tr_r.inline_cue,
                        pronoun_pair=tr_r.pronoun_pair,
                        quality_score=float(tr_r.quality_score),
                    )
                    sp_tr = prepared[orig_i][0]
                    if sp_tr.seg_index >= 0:
                        self.dub_cache.transition_vod_segment_state(
                            media_key,
                            sp_tr.seg_index,
                            "TRANSLATED",
                            vi_text=tr_r.vi_text,
                            speaker_id=b_in.speaker_id,
                            speaker_name=b_in.speaker_name,
                            gender=b_in.speaker_gender,
                            emotion=tr_r.emotion,
                            pronoun_pair=tr_r.pronoun_pair,
                        )
            tr_results = [
                r if r is not None else TranslationResult("", lang_cfg, "", "neutral", "", 0.0, "sqlite_cache")
                for r in cached_tr_results
            ]

        # Stage 3: Pure 48kHz Studio TTS + Exact Slot Budget Closed-Loop Isochrony + FLAC DB Storage
        pure_studio_engine = cfg.tts_engine in ("vieneu_turbo", "vieneu_turbo_d3")
        for idx, ((sp, _, asr_res, _), b_in, tr_res, smeta, seg_ctx_h) in enumerate(
            zip(prepared, batch_inputs, tr_results, speaker_meta_list, seg_ctx_hashes)
        ):
            if self._is_job_aborted(source_id, play_epoch, job_id):
                return created_segments
            cur_lease_loop = self.router.active_lease
            if cur_lease_loop and cur_lease_loop.source_id == source_id and sp.pts_end < (cur_lease_loop.playhead_s - 2.0):
                continue
            if not tr_res.vi_text:
                continue

            sid, sname, scolor, sgender, ssim, pvoice, poff, is_provisional, clone_emb, clone_codes = smeta
            ac_tts = b_in.acoustic or analyze_utterance(sp.audio_16k, 16000)

            next_pts = prepared[idx + 1][0].pts_start if idx + 1 < len(prepared) else None
            budget_s = compute_slot_budget(sp.pts_start, sp.pts_end, next_pts)

            # Cinema Condenser (F14): softly condense overly verbose VI dialogue before TTS
            voice_syl_rate = self.pipeline.tts.get_voice_syl_per_sec(pvoice or cfg.voice_mode)
            vi_for_tts = (
                condense_vietnamese_for_slot(tr_res.vi_text, budget_s, syl_per_sec=voice_syl_rate)
                if cfg.auto_time_sync
                else tr_res.vi_text
            )
            eff_inline_cue = sp.inline_cue or tr_res.inline_cue

            # Single-pass CIT WSOLA for Pure Studio 48kHz (`target_speed=1.0`, `max_duration_s=budget_s`)
            # avoids 4-stage compounding (`F14`); legacy engines keep `_compute_sync_speed`.
            if pure_studio_engine:
                target_speed = float(np.clip(cfg.speech_speed_base, 0.90, 1.15))
            else:
                # Key pre-TTS speed strictly to the segment's own duration so sliding-window `next_pts`
                # never invalidates SQLite `speed_bucket` cache hits; exact slot budget is enforced via `max_duration_s`!
                target_speed = self.pipeline._compute_sync_speed(
                    vi_for_tts,
                    ac_tts,
                    backlog=0,
                    source_text=asr_res.text,
                    voice_id=pvoice or "",
                )
            max_dur_budget = budget_s if cfg.auto_time_sync else None

            seg_k = build_segment_key(
                b_in.text,
                speaker_id=b_in.speaker_id,
                pronoun_pair=f"{b_in.manual_pronoun_self}:{b_in.manual_pronoun_addr}",
            )
            voice_cache_id = f"{cfg.tts_engine}:{pvoice or cfg.voice_mode}:{sgender}:{poff:.1f}:{cfg.emotion_intensity:.2f}"
            speed_bkt = quantize_speed_bucket(target_speed)

            can_use_audio_cache = (cfg.voice_mode != "clone_actor") and (not is_provisional)
            cached_raw = (
                self.dub_cache.get_audio_raw(media_key, seg_k, seg_ctx_h, voice_cache_id, speed_bkt)
                if can_use_audio_cache
                else None
            )

            flac_bytes = b""
            if cached_raw is not None:
                if cached_raw.wav_bytes[:4] == b"fLaC":
                    flac_bytes = cached_raw.wav_bytes
                    wav_bytes = flac_to_wav_bytes(flac_bytes)
                else:
                    wav_bytes = cached_raw.wav_bytes
                    flac_bytes = wav_to_flac_bytes(wav_bytes) if wav_bytes else b""
                sample_rate = cached_raw.sample_rate
                duration_s = cached_raw.duration_s
                voice_used = cached_raw.voice_used
                engine_used = cached_raw.tts_engine
                tts_ms = 0
                is_cache_hit = True
            else:
                if sp.seg_index >= 0 and not is_provisional:
                    self.dub_cache.transition_vod_segment_state(
                        media_key,
                        sp.seg_index,
                        "SYNTHESIZING",
                        vi_text=tr_res.vi_text,
                        speaker_id=sid,
                    )
                tts_res = await self.pipeline.tts.synthesize(
                    vi_text=vi_for_tts,
                    emotion=tr_res.emotion,
                    inline_cue=eff_inline_cue,
                    acoustic=ac_tts,
                    engine=cfg.tts_engine,
                    voice_mode=cfg.voice_mode,
                    emotion_intensity=cfg.emotion_intensity,
                    target_speed=target_speed,
                    volume_scale=cfg.dub_volume,
                    voicestudio_url=cfg.voicestudio_url,
                    voicestudio_clone_actor=cfg.voicestudio_clone_actor,
                    ref_audio_16k=sp.audio_16k if len(sp.audio_16k) >= 3200 else None,
                    pinned_voice=pvoice,
                    pitch_offset_st=poff,
                    nano_steps=cfg.tts_nano_steps,
                    max_duration_s=max_dur_budget,
                    turbo_temperature=cfg.tts_turbo_temperature,
                    allow_d3_download=cfg.tts_blaze_d3_opt_in,
                    clone_speaker_emb=clone_emb,
                    clone_ref_codes=clone_codes,
                )
                wav_bytes = tts_res.wav_bytes
                flac_bytes = tts_res.flac_bytes or (wav_to_flac_bytes(wav_bytes) if wav_bytes else b"")
                sample_rate = tts_res.sample_rate
                duration_s = tts_res.duration_s
                voice_used = tts_res.voice_used
                engine_used = tts_res.engine_used
                tts_ms = int(tts_res.latency_s * 1000)
                is_cache_hit = False

                # F18: NEVER poison SQLite cache if TTS fell back to an emergency engine!
                actual_engine_matches = (engine_used == cfg.tts_engine) and (not tts_res.is_fallback)
                if can_use_audio_cache and wav_bytes and actual_engine_matches:
                    actual_voice_cache_id = f"{engine_used}:{pvoice or cfg.voice_mode}:{sgender}:{poff:.1f}:{cfg.emotion_intensity:.2f}"
                    self.dub_cache.put_audio(
                        media_key=media_key,
                        segment_key=seg_k,
                        context_hash=seg_ctx_h,
                        voice_id=actual_voice_cache_id,
                        speed_bucket=speed_bkt,
                        vi_text=tr_res.vi_text,
                        emotion=tr_res.emotion,
                        voice_used=voice_used,
                        tts_engine=engine_used,
                        sample_rate=sample_rate,
                        duration_s=duration_s,
                        wav_bytes=flac_bytes or wav_bytes,
                    )

                # Update VOD SQLite state machine (`AUDIO_READY` with lossless FLAC; never poison with provisional/fallback!)
                if sp.seg_index >= 0 and (not is_provisional) and actual_engine_matches and (flac_bytes or wav_bytes):
                    self.dub_cache.transition_vod_segment_state(
                        media_key,
                        sp.seg_index,
                        "AUDIO_READY",
                        audio_flac=flac_bytes or wav_bytes,
                        audio_dur_s=duration_s,
                        engine_used=engine_used,
                        voice_used=voice_used,
                        vi_text=tr_res.vi_text,
                        speaker_id=sid,
                        speaker_name=sname,
                        speaker_color=scolor,
                        gender=sgender,
                        emotion=tr_res.emotion,
                        pronoun_pair=tr_res.pronoun_pair,
                    )

            if self._is_job_aborted(source_id, play_epoch, job_id):
                return created_segments
            eff_seg_epoch = self._effective_job_epoch(source_id, play_epoch, job_id)

            self.pipeline._seq += 1
            self._seg_counter += 1
            asr_ms = int(asr_res.latency_s * 1000)
            tr_ms = int(tr_res.latency_s * 1000)

            # HUD subtitle keeps original clean Vietnamese translation (`tr_res.vi_text`, NOT phonetic pronunciation text!)
            utt = DubbedUtterance(
                seq=self.pipeline._seq,
                source_lang=asr_res.language,
                source_text=asr_res.text,
                vi_text=tr_res.vi_text,
                emotion=tr_res.emotion,
                emotion_vi=EMOTION_LABELS_VI.get(tr_res.emotion, "Tự nhiên"),
                gender=sgender,
                voice_used=voice_used,
                tts_engine=engine_used,
                translator_engine=tr_res.engine_used,
                wav_bytes=wav_bytes,
                sample_rate=sample_rate,
                audio_duration_s=duration_s,
                asr_ms=asr_ms,
                translate_ms=tr_ms,
                tts_ms=tts_ms,
                total_ms=0,
                timestamp=time.time(),
                speaker_id=sid,
                speaker_name=sname,
                speaker_color=scolor,
                speaker_similarity=ssim,
                pronoun_pair=tr_res.pronoun_pair,
            )
            seg = ScheduledDubSegment(
                seg_id=f"seg_{self._seg_counter}",
                source_id=source_id,
                source_kind=source_kind,
                play_epoch=eff_seg_epoch,
                pts_start=sp.pts_start,
                pts_end=max(sp.pts_end, sp.pts_start + duration_s),
                wav_bytes=wav_bytes,
                flac_bytes=flac_bytes,
                sample_rate=sample_rate,
                duration_s=duration_s,
                utterance=utt,
                cache_hit=is_cache_hit,
                session_id=self._source_session_ids.get(source_id, ""),
                seg_index=sp.seg_index,
                media_key=media_key,
            )
            created_segments.append(seg)

            async with self._lock:
                # F02: Mark span covered ONLY AFTER synthesis succeeded!
                self._mark_span_covered(source_id, eff_seg_epoch, sp.pts_start, sp.pts_end)
                if dispatch_locally:
                    self._scheduled.append(seg)
                    self._scheduled.sort(key=lambda s: s.pts_start)
            if dispatch_locally:
                self._wakeup.set()

            for cb in self._on_segment_ready:
                try:
                    await cb(seg)
                except Exception:
                    pass

        return created_segments

    async def _scheduler_loop(self) -> None:
        while True:
            try:
                next_sleep = 0.040
                to_fire: list[tuple[ScheduledDubSegment, float]] = []

                async with self._lock:
                    # Clear wakeup BEFORE inspecting clocks/queue to eliminate lost-wakeup races!
                    self._wakeup.clear()
                    now_mono = time.monotonic()
                    remaining: list[ScheduledDubSegment] = []
                    for seg in self._scheduled:
                        lease = self.router.active_lease
                        if lease is None or lease.source_id != seg.source_id or lease.play_epoch != seg.play_epoch:
                            continue
                        clk = self._clocks.get(seg.source_id)
                        if clk is None or clk.paused or lease.paused:
                            remaining.append(seg)
                            continue
                        cur_pts = clk.current_pts(now_mono)
                        if cur_pts > seg.pts_start + 0.55:
                            continue
                        dt_pts = seg.pts_start - cur_pts
                        dt_wall = dt_pts / max(clk.playback_rate, 0.1)
                        if dt_wall <= 0.0025:
                            to_fire.append((seg, cur_pts))
                        else:
                            remaining.append(seg)
                            if dt_wall < next_sleep:
                                next_sleep = dt_wall
                    self._scheduled = remaining

                for seg, actual_pts in to_fire:
                    if self.router.can_emit(seg.source_id, seg.play_epoch):
                        for cb in self._on_segment_play:
                            try:
                                await cb(seg, actual_pts)
                            except Exception:
                                pass

                if to_fire:
                    continue

                # Adaptive precision sleep: fine-grained (<=3ms) in final 25ms defeats macOS timer coalescing
                if next_sleep <= 0.025:
                    sleep_s = max(min(next_sleep * 0.45, 0.003), 0.0005)
                else:
                    sleep_s = min(next_sleep - 0.015, 0.030)
                try:
                    await asyncio.wait_for(self._wakeup.wait(), timeout=sleep_s)
                except asyncio.TimeoutError:
                    pass
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[VibeDub LookaheadScheduler] Error: {exc}", flush=True)
                await asyncio.sleep(0.02)


def _guess_text_lang(text: str) -> str:
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    if re.search(r"[\u0400-\u04ff]", text):
        return "ru"
    return "en"
