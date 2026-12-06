# vibedub/lookahead_engine.py — Zero-Delay (+10..25s Ahead) Diarization, Grammar Cue Stitcher, DubCache & PTS Scheduler (v4.1)
from __future__ import annotations

import asyncio
import base64
import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

import numpy as np

from .asr import ASRResult
from .audio_analysis import AcousticProfile, analyze_utterance
from .config import EMOTION_LABELS_VI
from .dub_cache import (
    DubCache,
    build_segment_key,
    normalize_media_key,
    quantize_speed_bucket,
)
from .pipeline import DubbedUtterance, RealtimeDubPipeline
from .source_router import SourceKind, SourceRouter
from .speaker_tracker import SpeakerMatch
from .term_ledger import analyze_translation_context, compute_segment_context_hash
from .translator import BatchTurnInput, TranslationResult
from .vad import StreamingVADSegmenter


@dataclass
class SubCue:
    pts_start: float
    pts_end: float
    text: str
    lang: str = "auto"


@dataclass
class LookaheadSpan:
    pts_start: float
    pts_end: float
    audio_16k: np.ndarray
    preset_text: str = ""
    preset_lang: str = "auto"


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

    def to_wire_dict(self, include_audio_b64: bool = True) -> dict:
        meta = self.utterance.to_meta_dict()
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
            }
        )
        if include_audio_b64:
            meta["wav_b64"] = base64.b64encode(self.wav_bytes).decode("ascii")
        return meta


@dataclass
class _LookaheadJob:
    job_id: str
    source_id: str
    play_epoch: int
    window_start_s: float
    window_end_s: float
    task: asyncio.Task
    cancelled: bool = False
    created_mono: float = field(default_factory=time.monotonic)


_TERMINAL_PUNCT_RE = re.compile(r"[\.\!\?。！？…]+[\"'”’）」』]*\s*$")
_STRONG_CLAUSE_RE = re.compile(r"[;:；：][\"'”’]*\s*$")
_WEAK_COMMA_RE = re.compile(r"[,，、][\"'”’]*\s*$")
_TAG_STRIP_RE = re.compile(r"<[^>]+>|\{\\[^}]+\}")
_BRACKET_NOISE_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|[♪♫🎵🎶♯♭]+")
_HAS_ALNUM_UNICODE_RE = re.compile(r"\w", re.UNICODE)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_VTT_TS_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[\.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[\.,](\d{3})"
)

# Ported 125+ incomplete phrase endings from LiveTube-Voice-Dubber/src/utils/yt-dlp.ts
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
        "within", "without", "via", "per", "using", "via", "called", "named",
    }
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


def clean_caption_text(raw_text: str) -> str:
    """Clean VTT/JSON3 caption text: strip inline tags, `[Music]`, `(laughter)`, `*giggles*`, and music notes."""
    s = (raw_text or "").replace("&nbsp;", " ").replace("&amp;", "&").replace("&quot;", '"').replace("&#39;", "'")
    s = _TAG_STRIP_RE.sub("", s)
    s = _BRACKET_NOISE_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s or not _HAS_ALNUM_UNICODE_RE.search(s):
        return ""
    return s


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

    work = [SubCue(pts_start=c.pts_start, pts_end=c.pts_end, text=c.text.strip(), lang=c.lang) for c in cues if c.text.strip()]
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
                    )
                    if not curr.text:
                        continue
        deduped.append(curr)

    return deduped


def _last_normalized_word(text: str) -> str:
    tokens = (text or "").strip().split()
    if not tokens:
        return ""
    return re.sub(r"[^a-z']", "", tokens[-1].lower())


def should_split_on_speech_gap(accumulated_text: str, gap_s: float) -> bool:
    """
    Grammar-aware speech-gap split guard:
    - Terminal punctuation (`. ! ? 。 ！ ？ …`) -> split immediately.
    - Weak comma (`,`) or mid-phrase `INCOMPLETE_ENDINGS` word -> block split unless gap >= 3.0s!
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

    work = [SubCue(pts_start=c.pts_start, pts_end=c.pts_end, text=c.text, lang=c.lang) for c in cues]
    merged: list[SubCue] = []

    i = 0
    while i < len(work):
        curr = work[i]
        speaker_dash_curr = curr.text.startswith(("-", "—", "–", "「", "『"))

        if (
            merged
            and not speaker_dash_curr
            and _is_orphan_fragment(curr.text)
            and (curr.pts_start - merged[-1].pts_end) < max_orphan_gap_s
            and (curr.pts_end - merged[-1].pts_start) <= SENTENCE_HARD_DURATION_LIMIT
        ):
            prev = merged[-1]
            sep = "" if _CJK_CHAR_RE.search(prev.text[-1:]) else " "
            prev.text = re.sub(r"\s+", " ", f"{prev.text}{sep}{curr.text}").strip()
            prev.pts_end = max(prev.pts_end, curr.pts_end)
            i += 1
            continue

        if (
            i + 1 < len(work)
            and _is_orphan_fragment(curr.text)
            and not work[i + 1].text.startswith(("-", "—", "–", "「", "『"))
            and (work[i + 1].pts_start - curr.pts_end) < max_orphan_gap_s
            and (work[i + 1].pts_end - curr.pts_start) <= SENTENCE_HARD_DURATION_LIMIT
        ):
            nxt = work[i + 1]
            sep = "" if _CJK_CHAR_RE.search(curr.text[-1:]) else " "
            nxt.text = re.sub(r"\s+", " ", f"{curr.text}{sep}{nxt.text}").strip()
            nxt.pts_start = min(curr.pts_start, nxt.pts_start)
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
        text = clean_caption_text(raw_text)
        if not text or pts_end <= pts_start + 0.05:
            continue
        if cues and text.startswith(cues[-1].text) and len(text) > len(cues[-1].text):
            delta = text[len(cues[-1].text) :].strip()
            if delta:
                text = delta
        elif cues and text == cues[-1].text and abs(pts_start - cues[-1].pts_end) < 0.25:
            cues[-1].pts_end = max(cues[-1].pts_end, pts_end)
            continue
        cues.append(SubCue(pts_start=pts_start, pts_end=pts_end, text=text, lang=default_lang))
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
        text = clean_caption_text(raw_text)
        if not text:
            continue
        t_start = float(ev.get("tStartMs", 0)) / 1000.0
        dur = float(ev.get("dDurationMs", 2000)) / 1000.0
        t_end = t_start + dur
        if idx + 1 < len(events) and "tStartMs" in events[idx + 1]:
            next_start = float(events[idx + 1]["tStartMs"]) / 1000.0
            if next_start > t_start + 0.12:
                t_end = min(t_end, next_start)
        cues.append(SubCue(pts_start=t_start, pts_end=max(t_end, t_start + 0.25), text=text, lang=default_lang))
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
            stitched.append(
                SubCue(
                    pts_start=group[0].pts_start,
                    pts_end=max(g.pts_end for g in group),
                    text=combined,
                    lang=group[0].lang,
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

        if group:
            gap = cue.pts_start - group[-1].pts_end
            acc_text = " ".join(g.text.strip() for g in group)
            speaker_dash = txt.startswith(("-", "—", "–", "「", "『"))
            if speaker_dash:
                _flush_group()
            elif gap > max_gap_s and should_split_on_speech_gap(acc_text, gap):
                _flush_group()

        group.append(cue)
        acc_text = " ".join(g.text.strip() for g in group)
        acc_len = len(acc_text)
        acc_dur = max(g.pts_end for g in group) - group[0].pts_start
        last_w = _last_normalized_word(txt)
        incomplete_tail = bool(last_w and last_w in INCOMPLETE_ENDINGS) or bool(_WEAK_COMMA_RE.search(txt))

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
    """Decode fMP4 (`init+moof`), MPEG-TS (`.ts`), AAC, WebM, or WAV bytes into 16kHz float32 mono PCM."""
    if not media_bytes:
        return np.zeros(0, dtype=np.float32)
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
        input=media_bytes,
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
) -> list[LookaheadSpan]:
    """
    Fast offline-speed (~80x realtime) Silero VAD utterance scanner over a future PCM window.
    Uses exact sample-indexed `speech_onset_sample` & `end_sample` from `StreamingVADSegmenter`
    so scheduled dubbing aligns with the actor's lip opening within <20ms!
    """
    x = np.asarray(pcm_16k, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=-1)
    if len(x) < 1600:
        return []

    vad = StreamingVADSegmenter(
        threshold=vad_threshold,
        min_silence_ms=min_silence_ms,
        min_utterance_s=min_utterance_s,
        max_utterance_s=max_utterance_s,
    )
    sr = 16000.0
    emitted = vad.feed(x)
    tail = vad.flush()
    if tail is not None:
        emitted.append(tail)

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
    v4.1 Unified Zero-Delay Lookahead Engine:
    - Grammar-Aware Cue Stitcher + TermLedger Placeholder Protection + MQM Judge.
    - Persistent SQLite Translation & WAV Cache (`.vibedub_cache.sqlite3`) for `0ms` instant rewind/re-watch hits.
    - Out-of-window Seek Job Cancellation (`cancel_outside_window`) cancelling queued/in-flight tasks outside
      `[playhead - 2s, playhead + window_s]` immediately upon `SEEK`.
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

        self._scheduled: list[ScheduledDubSegment] = []
        self._covered_ranges: dict[tuple[str, int], list[tuple[float, float]]] = {}
        self._speaker_audio_cache: dict[str, list[tuple[float, float, np.ndarray]]] = {}
        self._media_context_corpus: dict[str, list[str]] = {}
        self._clocks: dict[str, _SourceClockState] = {}
        self._inflight_jobs: dict[str, _LookaheadJob] = {}
        self._job_counter = 0
        self._cancelled_jobs_count = 0
        self._seg_counter = 0
        self._lock = asyncio.Lock()
        self._wakeup = asyncio.Event()
        self._scheduler_task: Optional[asyncio.Task] = None

        self._on_segment_ready: list[Callable[[ScheduledDubSegment], Awaitable[None]]] = []
        self._on_segment_play: list[Callable[[ScheduledDubSegment, float], Awaitable[None]]] = []

        self.router.on_flush_source(self._handle_router_flush)

    def on_segment_ready(self, cb: Callable[[ScheduledDubSegment], Awaitable[None]]) -> None:
        self._on_segment_ready.append(cb)

    def on_segment_play(self, cb: Callable[[ScheduledDubSegment, float], Awaitable[None]]) -> None:
        self._on_segment_play.append(cb)

    def start_scheduler(self) -> None:
        if self._scheduler_task is None or self._scheduler_task.done():
            self._scheduler_task = asyncio.create_task(self._scheduler_loop())

    async def stop_scheduler(self) -> None:
        for job in list(self._inflight_jobs.values()):
            job.cancelled = True
            if not job.task.done():
                job.task.cancel()
        self._inflight_jobs.clear()
        if self._scheduler_task and not self._scheduler_task.done():
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass
        self._scheduler_task = None

    def stats(self) -> dict:
        active_jobs = sum(1 for j in self._inflight_jobs.values() if not j.task.done() and not j.cancelled)
        return {
            "scheduled_segments": len(self._scheduled),
            "inflight_jobs": active_jobs,
            "cancelled_jobs": self._cancelled_jobs_count,
            "window_s": self.lookahead_window_s,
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
                return await self.process_audio_window(
                    source_id=source_id,
                    source_kind=source_kind,
                    pts_offset_s=pts_offset_s,
                    pcm_16k=pcm_16k,
                    source_lang=source_lang,
                    dispatch_locally=dispatch_locally,
                    _job_id=jid,
                )
            except asyncio.CancelledError:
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
    ) -> asyncio.Task:
        win_start = min((c.pts_start for c in cues), default=window_pts_offset_s)
        win_end = max((c.pts_end for c in cues), default=win_start + 1.0)
        lease = self.router.active_lease
        epoch = lease.play_epoch if (lease and lease.source_id == source_id) else 0

        self._job_counter += 1
        jid = f"job_{self._job_counter}"

        async def _runner() -> list[ScheduledDubSegment]:
            try:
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
        )
        return task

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
                if any(s.source_id == source_id for s in self._scheduled):
                    cov = self._covered_ranges.setdefault((source_id, new_epoch), [])
                    for s in self._scheduled:
                        if s.source_id == source_id:
                            cov.append((s.pts_start, s.pts_end))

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
            if reason in ("released", "heartbeat_timeout", "reset"):
                self._clocks.pop(source_id, None)
                self._speaker_audio_cache.pop(source_id, None)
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

    def _is_duplicate_span(self, source_id: str, play_epoch: int, pts_start: float, pts_end: float) -> bool:
        key = (source_id, play_epoch)
        existing = self._covered_ranges.setdefault(key, [])
        dur = max(pts_end - pts_start, 1e-3)
        for a, b in existing:
            overlap = min(pts_end, b) - max(pts_start, a)
            if overlap > 0.45 * min(dur, max(b - a, 1e-3)):
                return True
        existing.append((pts_start, pts_end))
        if len(existing) > 400:
            del existing[:150]
        return False

    def _split_span_turns(self, span: LookaheadSpan) -> list[LookaheadSpan]:
        dur = span.pts_end - span.pts_start
        if span.preset_text or not self.pipeline.config.speaker_tracking or dur < 1.25 or len(span.audio_16k) < 16000:
            return [span]
        sub_wavs = self.pipeline.speakers.split_turn_changes(span.audio_16k)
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
        _job_id: Optional[str] = None,
    ) -> list[ScheduledDubSegment]:
        lease = self.router.active_lease
        if lease is None or lease.source_id != source_id:
            return []
        play_epoch = lease.play_epoch

        raw_spans = await asyncio.to_thread(
            scan_utterances_with_pts,
            pcm_16k,
            pts_offset_s,
            self.pipeline.config.vad_threshold,
            self.pipeline.config.min_silence_ms,
            self.pipeline.config.min_utterance_s,
            self.pipeline.config.max_utterance_s,
        )
        if not raw_spans or self._is_job_aborted(source_id, play_epoch, _job_id):
            return []

        split_spans: list[LookaheadSpan] = []
        for sp in raw_spans:
            split_spans.extend(await asyncio.to_thread(self._split_span_turns, sp))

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
        lease = self.router.active_lease
        if lease is None or lease.source_id != source_id or not cues:
            return []
        play_epoch = lease.play_epoch

        clean_cues = stitch_subtitle_cues(cues) if stitch else list(cues)
        if len(clean_cues) > 20 and window_pcm_16k is None:
            cur_pts = max(self.get_playhead(source_id), lease.playhead_s)
            clean_cues = [
                c for c in clean_cues if c.pts_end >= (cur_pts - 2.0) and c.pts_start <= (cur_pts + self.lookahead_window_s)
            ][:20]
            if not clean_cues:
                return []

        spans: list[LookaheadSpan] = []
        for c in clean_cues:
            audio_slice = np.zeros(0, dtype=np.float32)
            if window_pcm_16k is not None and len(window_pcm_16k) > 0:
                s0 = max(int(round((c.pts_start - window_pts_offset_s) * 16000)), 0)
                s1 = min(int(round((c.pts_end - window_pts_offset_s) * 16000)), len(window_pcm_16k))
                if s1 - s0 >= 1600:
                    audio_slice = window_pcm_16k[s0:s1]
            if len(audio_slice) < 1600:
                audio_slice = self._slice_cached_speaker_audio(source_id, c.pts_start, c.pts_end)
            spans.append(
                LookaheadSpan(
                    pts_start=c.pts_start,
                    pts_end=c.pts_end,
                    audio_16k=audio_slice,
                    preset_text=c.text,
                    preset_lang=c.lang,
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
        cfg = self.pipeline.config
        lang_cfg = source_lang or cfg.source_lang

        unique_spans: list[LookaheadSpan] = []
        async with self._lock:
            eff_ep = self._effective_job_epoch(source_id, play_epoch, job_id)
            cur_lease_chk = self.router.active_lease
            min_valid_pts = (cur_lease_chk.playhead_s - 2.0) if (cur_lease_chk and cur_lease_chk.source_id == source_id) else -2.0
            for sp in spans:
                if sp.pts_end < min_valid_pts:
                    continue
                if not self._is_duplicate_span(source_id, eff_ep, sp.pts_start, sp.pts_end):
                    unique_spans.append(sp)
        if not unique_spans:
            return []

        prepared: list[tuple[LookaheadSpan, AcousticProfile, ASRResult, Optional[SpeakerMatch]]] = []
        cast_changed = False
        prompt_carry: Optional[str] = None

        for sp in unique_spans:
            if self._is_job_aborted(source_id, play_epoch, job_id):
                return []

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
                        return await asyncio.to_thread(
                            self.pipeline.asr.transcribe,
                            audio_arr,
                            lang_cfg,
                            pr,
                            cfg.whisper_model,
                        )

                (acoustic, emb), asr_res = await asyncio.gather(
                    asyncio.to_thread(self.pipeline._profile_and_embed_sync, sp.audio_16k),
                    _run_asr(sp.audio_16k, prompt_carry),
                )
                if not asr_res.text or asr_res.is_hallucination:
                    continue
                prompt_carry = asr_res.text if asr_res.confidence >= 0.58 else prompt_carry

            spk_match: Optional[SpeakerMatch] = None
            if cfg.speaker_tracking and emb is not None:
                avail = self.pipeline.tts.list_voice_ids(cfg.tts_engine)
                spk_match = self.pipeline.speakers.match_or_enroll(
                    emb=emb,
                    acoustic=acoustic,
                    tts_engine=cfg.tts_engine,
                    available_voices=avail,
                )
                if spk_match.is_new:
                    cast_changed = True

            prepared.append((sp, acoustic, asr_res, spk_match))

        if cast_changed and self.pipeline._on_cast_change is not None:
            try:
                await self.pipeline._on_cast_change()
            except Exception:
                pass

        if not prepared or self._is_job_aborted(source_id, play_epoch, job_id):
            return []

        batch_inputs: list[BatchTurnInput] = []
        speaker_meta_list: list[tuple[str, str, str, str, float, Optional[str], float]] = []

        for sp, acoustic, asr_res, spk_match in prepared:
            if spk_match is not None:
                prof = spk_match.profile
                sid = prof.speaker_id
                sname = prof.name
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
            else:
                sid = "spk_1"
                sname = "NV1"
                scolor = "#38bdf8"
                sgender = acoustic.gender if acoustic.gender in ("male", "female") else "female"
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
            speaker_meta_list.append((sid, sname, scolor, sgender, ssim, pvoice, poff))

        cur_lease_now = self.router.active_lease
        media_key = normalize_media_key(cur_lease_now.media_ref if cur_lease_now else "", source_id)
        enrolled_names = [c["name"] for c in self.pipeline.speakers.list_characters()]

        # Accumulate per-media context corpus so domain classification (`ai_systems` / `technical_tutorial` /
        # `entertainment`) stays stable across arbitrary sliding windows & rewinds!
        corpus = self._media_context_corpus.setdefault(media_key, [])
        for b in batch_inputs:
            clean_txt = b.text.strip()
            if clean_txt and clean_txt not in corpus:
                corpus.append(clean_txt)
        if len(corpus) > 48:
            del corpus[:-48]
        if len(self._media_context_corpus) > 16:
            oldest_mk = next(iter(self._media_context_corpus))
            if oldest_mk != media_key:
                self._media_context_corpus.pop(oldest_mk, None)

        ctx_analysis = analyze_translation_context(
            texts=corpus or [b.text.strip() for b in batch_inputs if b.text.strip()],
            media_id=media_key,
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
                # Keep RelationshipTracker warm on cached dialogue cues so adjacent uncached turns inherit pronouns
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
                window_size=8,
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
            tr_results = [r if r is not None else TranslationResult("", lang_cfg, "", "neutral", "", 0.0, "sqlite_cache") for r in cached_tr_results]

        # Stage 3: Synthesize Expressive Vietnamese TTS (or 0ms SQLite WAV Cache hit!)
        created_segments: list[ScheduledDubSegment] = []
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

            sid, sname, scolor, sgender, ssim, pvoice, poff = smeta
            ac_tts = b_in.acoustic or analyze_utterance(sp.audio_16k, 16000)

            slot_dur = max(sp.pts_end - sp.pts_start, 0.65)
            if idx + 1 < len(prepared):
                next_pts = prepared[idx + 1][0].pts_start
                if next_pts > sp.pts_start + 0.55:
                    slot_dur = min(max(slot_dur, (next_pts - sp.pts_start) * 0.96), next_pts - sp.pts_start - 0.03)

            target_speed = self.pipeline._compute_sync_speed(
                tr_res.vi_text, ac_tts, backlog=0, source_text=asr_res.text
            )
            max_dur_budget = max(slot_dur * 0.96, 0.60) if cfg.auto_time_sync else None

            seg_k = build_segment_key(
                b_in.text,
                speaker_id=b_in.speaker_id,
                pronoun_pair=f"{b_in.manual_pronoun_self}:{b_in.manual_pronoun_addr}",
            )
            voice_cache_id = f"{cfg.tts_engine}:{pvoice or cfg.voice_mode}:{sgender}:{poff:.1f}:{cfg.emotion_intensity:.2f}"
            speed_bkt = quantize_speed_bucket(target_speed)

            can_use_audio_cache = cfg.voice_mode != "clone_actor"
            cached_wav = (
                self.dub_cache.get_audio(media_key, seg_k, seg_ctx_h, voice_cache_id, speed_bkt)
                if can_use_audio_cache
                else None
            )

            if cached_wav is not None:
                wav_bytes = cached_wav.wav_bytes
                sample_rate = cached_wav.sample_rate
                duration_s = cached_wav.duration_s
                voice_used = cached_wav.voice_used
                engine_used = cached_wav.tts_engine
                tts_ms = 0
                is_cache_hit = True
            else:
                tts_res = await self.pipeline.tts.synthesize(
                    vi_text=tr_res.vi_text,
                    emotion=tr_res.emotion,
                    inline_cue=tr_res.inline_cue,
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
                )
                wav_bytes = tts_res.wav_bytes
                sample_rate = tts_res.sample_rate
                duration_s = tts_res.duration_s
                voice_used = tts_res.voice_used
                engine_used = tts_res.engine_used
                tts_ms = int(tts_res.latency_s * 1000)
                is_cache_hit = False

                if can_use_audio_cache and wav_bytes:
                    self.dub_cache.put_audio(
                        media_key=media_key,
                        segment_key=seg_k,
                        context_hash=seg_ctx_h,
                        voice_id=voice_cache_id,
                        speed_bucket=speed_bkt,
                        vi_text=tr_res.vi_text,
                        emotion=tr_res.emotion,
                        voice_used=voice_used,
                        tts_engine=engine_used,
                        sample_rate=sample_rate,
                        duration_s=duration_s,
                        wav_bytes=wav_bytes,
                    )

            if self._is_job_aborted(source_id, play_epoch, job_id):
                return created_segments
            eff_seg_epoch = self._effective_job_epoch(source_id, play_epoch, job_id)

            self.pipeline._seq += 1
            self._seg_counter += 1
            asr_ms = int(asr_res.latency_s * 1000)
            tr_ms = int(tr_res.latency_s * 1000)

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
                sample_rate=sample_rate,
                duration_s=duration_s,
                utterance=utt,
                cache_hit=is_cache_hit,
            )
            created_segments.append(seg)

            async with self._lock:
                self._covered_ranges.setdefault((source_id, eff_seg_epoch), []).append((sp.pts_start, sp.pts_end))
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
                        if dt_wall <= 0.003:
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

                self._wakeup.clear()
                try:
                    await asyncio.wait_for(
                        self._wakeup.wait(),
                        timeout=max(min(next_sleep - 0.002, 0.035), 0.001),
                    )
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
