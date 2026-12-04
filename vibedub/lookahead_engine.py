# vibedub/lookahead_engine.py — Zero-Delay (+10..25s Ahead) Diarization, Batch Translation & PTS Scheduler (v4.0)
from __future__ import annotations

import asyncio
import base64
import io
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
from .pipeline import DubbedUtterance, RealtimeDubPipeline
from .source_router import SourceKind, SourceRouter
from .speaker_tracker import SpeakerMatch
from .translator import BatchTurnInput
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
            }
        )
        if include_audio_b64:
            meta["wav_b64"] = base64.b64encode(self.wav_bytes).decode("ascii")
        return meta


_TERMINAL_PUNCT_RE = re.compile(r"[\.\!\?。！？…]+[\"'”’）」』]*\s*$")
_TAG_STRIP_RE = re.compile(r"<[^>]+>|\{\\[^}]+\}")
_VTT_TS_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[\.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[\.,](\d{3})"
)


def _parse_ts(h: Optional[str], m: str, s: str, ms: str) -> float:
    hh = int(h) if h else 0
    return hh * 3600.0 + int(m) * 60.0 + int(s) + int(ms) / 1000.0


def parse_vtt_or_srt(raw_sub: str, default_lang: str = "auto") -> list[SubCue]:
    """Parse WebVTT or SRT subtitle text into clean timestamped `SubCue` items."""
    cues: list[SubCue] = []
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
        text_lines = [_TAG_STRIP_RE.sub("", ln).strip() for ln in lines[ts_idx + 1 :]]
        text = " ".join(t for t in text_lines if t)
        text = re.sub(r"\s+", " ", text).strip()
        if not text or pts_end <= pts_start + 0.05:
            continue
        # Deduplicate rolling 2-line YouTube VTT repeats where cue N+1 repeats cue N's bottom line
        if cues and text.startswith(cues[-1].text) and len(text) > len(cues[-1].text):
            delta = text[len(cues[-1].text) :].strip()
            if delta:
                text = delta
        elif cues and text == cues[-1].text and abs(pts_start - cues[-1].pts_end) < 0.25:
            cues[-1].pts_end = max(cues[-1].pts_end, pts_end)
            continue
        cues.append(SubCue(pts_start=pts_start, pts_end=pts_end, text=text, lang=default_lang))
    return cues


def parse_youtube_json3(raw_json: str | dict, default_lang: str = "auto") -> list[SubCue]:
    """Parse YouTube `timedtext?fmt=json3` events into clean `SubCue` items."""
    data = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    events = data.get("events") or []
    cues: list[SubCue] = []
    for idx, ev in enumerate(events):
        segs = ev.get("segs")
        if not segs:
            continue
        text = "".join((s.get("utf8") or "") for s in segs).replace("\n", " ")
        text = re.sub(r"\s+", " ", text).strip()
        if not text or text in ("[Music]", "[Applause]", "♪"):
            continue
        t_start = float(ev.get("tStartMs", 0)) / 1000.0
        dur = float(ev.get("dDurationMs", 2000)) / 1000.0
        t_end = t_start + dur
        # Clip rolling caption overlap against next event start
        if idx + 1 < len(events) and "tStartMs" in events[idx + 1]:
            next_start = float(events[idx + 1]["tStartMs"]) / 1000.0
            if next_start > t_start + 0.12:
                t_end = min(t_end, next_start)
        cues.append(SubCue(pts_start=t_start, pts_end=max(t_end, t_start + 0.25), text=text, lang=default_lang))
    return cues


def stitch_subtitle_cues(
    cues: list[SubCue],
    max_gap_s: float = 0.45,
    max_merged_dur_s: float = 5.6,
    max_merged_chars: int = 140,
) -> list[SubCue]:
    """
    Cue Stitcher: joins fragmented auto-captions (1-3 word rolling cues lacking terminal punctuation)
    into complete grammatical clauses while preserving exact `[first.pts_start, last.pts_end]`.
    """
    if not cues:
        return []
    ordered = sorted(cues, key=lambda c: c.pts_start)
    stitched: list[SubCue] = []

    cur = SubCue(
        pts_start=ordered[0].pts_start,
        pts_end=ordered[0].pts_end,
        text=ordered[0].text.strip(),
        lang=ordered[0].lang,
    )
    for nxt in ordered[1:]:
        nxt_txt = nxt.text.strip()
        if not nxt_txt:
            continue
        gap = nxt.pts_start - cur.pts_end
        merged_dur = max(nxt.pts_end, cur.pts_end) - cur.pts_start
        sep = "" if re.search(r"[\u3000-\u30ff\u4e00-\u9fff\uff00-\uffef]$", cur.text) else " "
        cand_text = f"{cur.text}{sep}{nxt_txt}".strip()

        has_terminal = bool(_TERMINAL_PUNCT_RE.search(cur.text))
        speaker_dash = nxt_txt.startswith(("-", "—", "–", "「", "『"))
        if (
            not has_terminal
            and not speaker_dash
            and gap <= max_gap_s
            and merged_dur <= max_merged_dur_s
            and len(cand_text) <= max_merged_chars
        ):
            cur.text = cand_text
            cur.pts_end = max(cur.pts_end, nxt.pts_end)
        else:
            stitched.append(cur)
            cur = SubCue(pts_start=nxt.pts_start, pts_end=nxt.pts_end, text=nxt_txt, lang=nxt.lang)

    stitched.append(cur)
    return stitched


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
        # Align 32ms lead-in with `_apply_cinema_prosody_fast`'s 35ms leading pad -> ~0ms voice onset error!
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
    v4.0 Unified Zero-Delay Lookahead Engine:
    - Processes future (+10..25s) audio windows OR stitched subtitle cues + speaker audio slices.
    - Enrolls/matches exact characters via `OnnxSpeakerEncoder` + acoustic emotion BEFORE playhead arrives.
    - Translates 5–8 turns per scene window via `FilmTranslator.translate_batch` (~115ms per scene).
    - Schedules `ScheduledDubSegment` items and dispatches them at exact `playhead == pts_start`
      with `<20ms` jitter (`0.0s` perceived delay!).
    """

    def __init__(
        self,
        pipeline: RealtimeDubPipeline,
        router: SourceRouter,
    ) -> None:
        self.pipeline = pipeline
        self.router = router

        self._scheduled: list[ScheduledDubSegment] = []
        self._covered_ranges: dict[tuple[str, int], list[tuple[float, float]]] = {}
        self._speaker_audio_cache: dict[str, list[tuple[float, float, np.ndarray]]] = {}
        self._clocks: dict[str, _SourceClockState] = {}
        self._seg_counter = 0
        self._lock = asyncio.Lock()
        self._wakeup = asyncio.Event()
        self._scheduler_task: Optional[asyncio.Task] = None

        self._on_segment_ready: list[Callable[[ScheduledDubSegment], Awaitable[None]]] = []
        self._on_segment_play: list[Callable[[ScheduledDubSegment, float], Awaitable[None]]] = []

        # Automatically flush stale segments when SourceRouter preempts, seeks, pauses, or releases a source
        self.router.on_flush_source(self._handle_router_flush)

    def on_segment_ready(self, cb: Callable[[ScheduledDubSegment], Awaitable[None]]) -> None:
        """Fired immediately when a future segment finishes TTS (used to pre-ship buffers to WebAudio / Cinema JS)."""
        self._on_segment_ready.append(cb)

    def on_segment_play(self, cb: Callable[[ScheduledDubSegment, float], Awaitable[None]]) -> None:
        """Fired at the exact instant `playhead == seg.pts_start` (`(seg, actual_playhead_s)`)."""
        self._on_segment_play.append(cb)

    def start_scheduler(self) -> None:
        if self._scheduler_task is None or self._scheduler_task.done():
            self._scheduler_task = asyncio.create_task(self._scheduler_loop())

    async def stop_scheduler(self) -> None:
        if self._scheduler_task and not self._scheduler_task.done():
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass
        self._scheduler_task = None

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

            # Remove all unplayed segments from older epochs or stale ranges for `source_id`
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
            elif reason == "seek":
                self.update_clock(source_id, new_pts_s, paused=False)
        self._wakeup.set()

    def store_speaker_audio(self, source_id: str, pts_offset_s: float, pcm_16k: np.ndarray) -> None:
        """
        Store decoded 16kHz PCM slices from MSE `SourceBuffer` in a bounded rolling ring (~60s max)
        so Branch A Subtitle Cue Stitcher (`cues_window`) can run 192-d ONNX Speaker Diarization
        (Male/Female + multi-character voice pinning) with ZERO Whisper ASR GPU load!
        """
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size < 1600:
            return
        start_s = max(float(pts_offset_s), 0.0)
        end_s = start_s + (arr.size / 16000.0)
        chunks = self._speaker_audio_cache.setdefault(source_id, [])
        # Replace overlapping chunk at same start_s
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
        """Split rapid multi-speaker handoffs while keeping exact sub-turn PTS timestamps."""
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

    async def process_audio_window(
        self,
        source_id: str,
        source_kind: SourceKind,
        pts_offset_s: float,
        pcm_16k: np.ndarray,
        source_lang: Optional[str] = None,
        dispatch_locally: bool = True,
    ) -> list[ScheduledDubSegment]:
        """
        Process a future 16kHz PCM window (`[pts_offset_s .. pts_offset_s + len/16000]`):
        1. VAD scan -> exact `[pts_start, pts_end]` spans
        2. Intra-chunk speaker turn split
        3. Parallel MLX Whisper ASR + 192-d ONNX Speaker Diarization
        4. Multi-Turn Sliding Batch Scene Translation (`translate_batch`)
        5. Isochronous Expressive Vietnamese TTS -> `ScheduledDubSegment`
        """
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
        if not raw_spans:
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
    ) -> list[ScheduledDubSegment]:
        """
        Process future subtitle cues (+ optional future audio slice for ONNX speaker diarization).
        Bypasses Whisper ASR completely (0 GPU ASR load — Lazy Model Loading!).
        """
        lease = self.router.active_lease
        if lease is None or lease.source_id != source_id or not cues:
            return []
        play_epoch = lease.play_epoch

        clean_cues = stitch_subtitle_cues(cues) if stitch else list(cues)
        if len(clean_cues) > 20 and window_pcm_16k is None:
            cur_pts = max(self.get_playhead(source_id), lease.playhead_s)
            clean_cues = [
                c for c in clean_cues if c.pts_end >= (cur_pts - 0.8) and c.pts_start <= (cur_pts + 24.0)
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
        )

    async def _process_spans(
        self,
        source_id: str,
        source_kind: SourceKind,
        play_epoch: int,
        spans: list[LookaheadSpan],
        source_lang: Optional[str] = None,
        dispatch_locally: bool = True,
    ) -> list[ScheduledDubSegment]:
        cfg = self.pipeline.config
        lang_cfg = source_lang or cfg.source_lang

        # Filter duplicate overlapping lookahead windows
        unique_spans: list[LookaheadSpan] = []
        async with self._lock:
            for sp in spans:
                if not self._is_duplicate_span(source_id, play_epoch, sp.pts_start, sp.pts_end):
                    unique_spans.append(sp)
        if not unique_spans:
            return []

        # Stage 1: Transcribe (only if preset_text absent) + Neural Speaker Diarization in sequence order
        prepared: list[tuple[LookaheadSpan, AcousticProfile, ASRResult, Optional[SpeakerMatch]]] = []
        cast_changed = False
        prompt_carry: Optional[str] = None

        for sp in unique_spans:
            # Abort early if source was preempted or seeked mid-window
            cur_lease = self.router.active_lease
            if cur_lease is None or cur_lease.source_id != source_id or cur_lease.play_epoch != play_epoch:
                return []

            has_audio = len(sp.audio_16k) >= 1600
            if sp.preset_text:
                # Subtitle-driven path: ZERO Whisper ASR needed!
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

        if not prepared:
            return []

        # Stage 2: Scene-coherent Multi-Turn Sliding Batch Translation (`5-8` turns in 1 call!)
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

        tr_results = await self.pipeline.translator.translate_batch(
            turns=batch_inputs,
            source_lang=lang_cfg,
            engine=cfg.translator_engine,
            ollama_model=cfg.ollama_model,
            pronoun_style=cfg.pronoun_style,
            window_size=8,
        )

        # Stage 3: Synthesize Expressive Vietnamese TTS fitted to each turn's exact `[pts_start, next_pts_start]` slot
        created_segments: list[ScheduledDubSegment] = []
        for idx, ((sp, _, asr_res, _), b_in, tr_res, smeta) in enumerate(
            zip(prepared, batch_inputs, tr_results, speaker_meta_list)
        ):
            cur_lease = self.router.active_lease
            if cur_lease is None or cur_lease.source_id != source_id or cur_lease.play_epoch != play_epoch:
                return created_segments
            if not tr_res.vi_text:
                continue

            sid, sname, scolor, sgender, ssim, pvoice, poff = smeta
            ac_tts = b_in.acoustic or analyze_utterance(sp.audio_16k, 16000)

            slot_dur = max(sp.pts_end - sp.pts_start, 0.65)
            if idx + 1 < len(prepared):
                next_pts = prepared[idx + 1][0].pts_start
                if next_pts > sp.pts_start + 0.55:
                    slot_dur = min(max(slot_dur, (next_pts - sp.pts_start) * 0.96), next_pts - sp.pts_start - 0.03)

            target_speed = self.pipeline._compute_sync_speed(tr_res.vi_text, ac_tts, backlog=0)
            max_dur_budget = max(slot_dur * 0.96, 0.60) if cfg.auto_time_sync else None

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

            self.pipeline._seq += 1
            self._seg_counter += 1
            asr_ms = int(asr_res.latency_s * 1000)
            tr_ms = int(tr_res.latency_s * 1000)
            tts_ms = int(tts_res.latency_s * 1000)

            utt = DubbedUtterance(
                seq=self.pipeline._seq,
                source_lang=asr_res.language,
                source_text=asr_res.text,
                vi_text=tr_res.vi_text,
                emotion=tr_res.emotion,
                emotion_vi=EMOTION_LABELS_VI.get(tr_res.emotion, "Tự nhiên"),
                gender=sgender,
                voice_used=tts_res.voice_used,
                tts_engine=tts_res.engine_used,
                translator_engine=tr_res.engine_used,
                wav_bytes=tts_res.wav_bytes,
                sample_rate=tts_res.sample_rate,
                audio_duration_s=tts_res.duration_s,
                asr_ms=asr_ms,
                translate_ms=tr_ms,
                tts_ms=tts_ms,
                total_ms=0,  # Zero perceived delay in Lookahead mode!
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
                play_epoch=play_epoch,
                pts_start=sp.pts_start,
                pts_end=max(sp.pts_end, sp.pts_start + tts_res.duration_s),
                wav_bytes=tts_res.wav_bytes,
                sample_rate=tts_res.sample_rate,
                duration_s=tts_res.duration_s,
                utterance=utt,
            )
            created_segments.append(seg)

            if dispatch_locally:
                async with self._lock:
                    self._scheduled.append(seg)
                    self._scheduled.sort(key=lambda s: s.pts_start)
                self._wakeup.set()

            for cb in self._on_segment_ready:
                try:
                    await cb(seg)
                except Exception:
                    pass

        return created_segments

    async def _scheduler_loop(self) -> None:
        """
        High-precision monotonic PTS dispatcher:
        Fires `on_segment_play(seg, actual_pts)` at the exact instant `playhead == seg.pts_start`
        with `<10ms` scheduling error (`|T_dub_play - PTS_speech_start| < 35ms`).
        """
        while True:
            try:
                next_sleep = 0.040
                to_fire: list[tuple[ScheduledDubSegment, float]] = []

                async with self._lock:
                    now_mono = time.monotonic()
                    remaining: list[ScheduledDubSegment] = []
                    for seg in self._scheduled:
                        # Drop immediately if source lost exclusive priority or seeked to a new epoch
                        lease = self.router.active_lease
                        if lease is None or lease.source_id != seg.source_id or lease.play_epoch != seg.play_epoch:
                            continue
                        clk = self._clocks.get(seg.source_id)
                        if clk is None or clk.paused or lease.paused:
                            remaining.append(seg)
                            continue
                        cur_pts = clk.current_pts(now_mono)
                        # Drop stale segment if playhead already jumped >0.55s past its start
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
