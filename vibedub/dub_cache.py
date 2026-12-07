# vibedub/dub_cache.py — v5.0 DB-First VOD State-Machine (FLAC Lossless) & Persistent Bounded SQLite Cache
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_PATH = ROOT_DIR / ".vibedub_cache.sqlite3"
DEFAULT_TTL_SECONDS = 7 * 24 * 3600  # 7 days
DEFAULT_MAX_MB = 256.0

VODSegmentState = Literal[
    "CUE_PARSED",
    "DIARIZED",
    "TRANSLATED",
    "SYNTHESIZING",
    "AUDIO_READY",
    "MUSIC_PASSTHROUGH",
    "NATIVE_VI_PASSTHROUGH",
]

VALID_VOD_STATES: frozenset[str] = frozenset(
    {
        "CUE_PARSED",
        "DIARIZED",
        "TRANSLATED",
        "SYNTHESIZING",
        "AUDIO_READY",
        "MUSIC_PASSTHROUGH",
        "NATIVE_VI_PASSTHROUGH",
    }
)


def pack_binary_ws_frame(meta: dict, audio_bytes: bytes) -> bytes:
    """Pack a Binary WebSocket Frame: `[4-byte big-endian JSON len][UTF-8 JSON meta][FLAC/audio bytes]`."""
    header_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + (audio_bytes or b"")


def unpack_binary_ws_frame(frame: bytes) -> tuple[dict, bytes]:
    """Unpack a Binary WebSocket Frame `[4-byte header_len][UTF-8 JSON][audio bytes]`."""
    if not frame or len(frame) < 4:
        raise ValueError("Invalid binary WS frame (<4 bytes)")
    hdr_len = struct.unpack(">I", frame[:4])[0]
    if hdr_len <= 0 or 4 + hdr_len > len(frame):
        raise ValueError(f"Corrupted binary WS frame header length: {hdr_len} vs {len(frame)}")
    meta = json.loads(frame[4 : 4 + hdr_len].decode("utf-8"))
    audio_bytes = frame[4 + hdr_len :]
    return meta, audio_bytes


def _try_compress_real_wav_to_flac(raw_bytes: bytes) -> bytes:
    """Losslessly compress valid WAV audio bytes into FLAC (~6x smaller); leave synthetic/FLAC bytes untouched."""
    if not raw_bytes or raw_bytes[:4] == b"fLaC":
        return raw_bytes
    if raw_bytes[:4] != b"RIFF" or len(raw_bytes) < 44 or raw_bytes[8:12] != b"WAVE":
        return raw_bytes
    try:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        buf = io.BytesIO()
        sf.write(buf, np.asarray(arr, dtype=np.float32), int(sr), format="FLAC", subtype="PCM_16")
        compressed = buf.getvalue()
        return compressed if len(compressed) < len(raw_bytes) else raw_bytes
    except Exception:
        return raw_bytes


def _ensure_wav_bytes(blob: bytes) -> bytes:
    if not blob or blob[:4] != b"fLaC":
        return blob
    try:
        arr, sr = sf.read(io.BytesIO(blob), dtype="float32")
        out = io.BytesIO()
        sf.write(out, np.asarray(arr, dtype=np.float32), int(sr), format="WAV", subtype="PCM_16")
        return out.getvalue()
    except Exception:
        return blob


@dataclass
class VODMediaRecord:
    media_key: str
    canonical_url: str = ""
    title: str = ""
    duration_s: float = 0.0
    source_lang: str = "auto"
    timeline_source: str = "unknown"
    genre_profile: str = "conversation"
    context_hash: str = ""
    term_ledger_json: str = "[]"
    cast_locked: bool = False
    is_native_vi: bool = False
    created_at: float = 0.0
    last_access_at: float = 0.0


def encode_ref_codes_blob(codes: Optional[np.ndarray]) -> bytes:
    """Serialize `(T, n_vq)` int64 actor voice clone ref codes into a compact self-describing BLOB (zero pickle)."""
    if codes is None:
        return b""
    arr = np.asarray(codes, dtype=np.int64)
    if arr.size == 0:
        return b""
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    return struct.pack(">II", rows, cols) + np.ascontiguousarray(arr, dtype="<i8").tobytes()


def decode_ref_codes_blob(blob: bytes) -> Optional[np.ndarray]:
    """Deserialize `(T, n_vq)` int64 ref codes from `vod_cast.ref_codes_blob`."""
    if not blob or len(blob) < 8:
        return None
    rows, cols = struct.unpack(">II", blob[:8])
    expected_bytes = rows * cols * 8
    if rows <= 0 or cols <= 0 or len(blob) - 8 != expected_bytes:
        return None
    return np.frombuffer(blob[8:], dtype="<i8").reshape(rows, cols).astype(np.int64, copy=True)


@dataclass
class VODCastRecord:
    media_key: str
    speaker_id: str
    display_name: str
    gender: str
    voice_id: str
    pitch_st: float = 0.0
    centroid_f32: bytes = b""
    clone_emb_blob: bytes = b""
    ref_codes_blob: bytes = b""
    golden_ref_flac: bytes = b""
    golden_snr_db: float = 0.0
    pronoun_self: str = ""
    pronoun_addr: str = ""


@dataclass
class VODSegmentRecord:
    media_key: str
    seg_index: int
    start_s: float
    end_s: float
    next_start_s: Optional[float] = None
    raw_speaker_hint: str = ""
    source_text: str = ""
    speaker_id: str = ""
    addressee_id: str = ""
    vi_text: str = ""
    emotion: str = "neutral"
    inline_cue: str = ""
    pronoun_pair: str = ""
    state: VODSegmentState = "CUE_PARSED"
    budget_s: float = 0.0
    engine_used: str = ""
    audio_flac: bytes = b""
    audio_dur_s: float = 0.0
    voice_used: str = ""
    speaker_name: str = ""
    speaker_color: str = "#38bdf8"
    gender: str = ""
    source_lang: str = "auto"


@dataclass
class CachedTranslationRecord:
    media_key: str
    segment_key: str
    context_hash: str
    source_lang: str
    source_text: str
    vi_text: str
    emotion: str
    inline_cue: str
    pronoun_pair: str
    quality_score: float


@dataclass
class CachedAudioRecord:
    media_key: str
    segment_key: str
    context_hash: str
    voice_id: str
    speed_bucket: str
    vi_text: str
    emotion: str
    voice_used: str
    tts_engine: str
    sample_rate: int
    duration_s: float
    wav_bytes: bytes


_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YT_PATH_ID_RE = re.compile(r"/(?:shorts|embed|live|v)/([A-Za-z0-9_-]{11})")
_VK_ID_RE = re.compile(r"video(-?\d+_\d+)")


def normalize_media_key(media_ref: str = "", source_id: str = "") -> str:
    """
    Build a stable media cache key across rewinds and re-opens (fixes F11):
    - Extracts canonical YouTube (`/watch?v=`, `/shorts/`, `/embed/`, `youtu.be/`), Bilibili (`BV...`),
      and VK (`video-123_456`) video IDs.
    - Rejects ephemeral `blob:` UUIDs and bare YouTube homepage (`url:www.youtube.com/`), falling back to `source_id`.
    """
    raw = (media_ref or "").strip()
    fallback = (source_id or "default_media").strip()
    if not raw:
        return fallback

    # Reject ephemeral MediaSource `blob:` URLs that change UUID on every page reload!
    if raw.lower().startswith("blob:"):
        return fallback

    if raw.startswith(("yt:", "bili:", "vk:")):
        return raw

    if raw.startswith(("http://", "https://")):
        try:
            parsed = urlparse(raw)
            host = (parsed.netloc or "").lower()
            path = parsed.path or ""
            qs = parse_qs(parsed.query)
            if "youtube.com" in host or "youtube-nocookie.com" in host:
                v_list = qs.get("v")
                if v_list and _YT_ID_RE.match(v_list[0]):
                    return f"yt:{v_list[0]}"
                m_path = _YT_PATH_ID_RE.search(path)
                if m_path:
                    return f"yt:{m_path.group(1)}"
                # Bare YouTube homepage / feed has no canonical video ID
                if path in ("", "/"):
                    return fallback
            if "youtu.be" in host and path.strip("/"):
                cand = path.strip("/").split("/")[0]
                if _YT_ID_RE.match(cand):
                    return f"yt:{cand}"
            if "bilibili.com" in host:
                m_bv = re.search(r"(BV[0-9A-Za-z]+)", path)
                if m_bv:
                    return f"bili:{m_bv.group(1)}"
            if "vk.com" in host or "vkvideo.ru" in host:
                m_vk = _VK_ID_RE.search(raw)
                if m_vk:
                    return f"vk:{m_vk.group(1)}"
            # Strip volatile auth/range query params, keep origin + path
            return f"url:{host}{path}"
        except Exception:
            pass

    return f"ref:{raw}"


def build_segment_key(source_text: str, speaker_id: str = "", pronoun_pair: str = "") -> str:
    norm = re.sub(r"\s+", " ", (source_text or "").strip())
    raw = f"{norm}|{speaker_id.strip()}|{pronoun_pair.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def quantize_speed_bucket(speed: float) -> str:
    if not (0.25 <= speed <= 4.0):
        speed = 1.0
    quantized = round(float(speed) * 20.0) / 20.0
    return f"{quantized:.2f}"


class DubCache:
    """
    Bounded Persistent SQLite Translation & Synthesized Audio Cache (`.vibedub_cache.sqlite3`):
    - Stores translated segments + synthesized 48kHz WAV blobs keyed by
      `(media_key, segment_key, context_hash, voice_id, speed_bucket)` for `0ms` instant hits on rewind/re-watch.
    - Auto-prunes expired entries (`ttl_seconds`) and enforces `max_mb` budget via LRU (`last_access_at`).
    """

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        max_mb: float = DEFAULT_MAX_MB,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
    ) -> None:
        env_path = os.environ.get("VIBEDUB_CACHE_DB")
        chosen = Path(db_path) if db_path is not None else (Path(env_path) if env_path else DEFAULT_CACHE_PATH)
        self.db_path = chosen
        self.max_bytes = max(int(float(max_mb) * 1024 * 1024), 64 * 1024)
        self.ttl_seconds = max(float(ttl_seconds), 1.0)
        self._lock = threading.RLock()

        self._hits_translation = 0
        self._hits_audio = 0
        self._misses_translation = 0
        self._misses_audio = 0
        self._evictions = 0
        self._writes_since_prune = 0
        self._pinned_media_keys: set[str] = set()

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def pin_media(self, media_key: str) -> None:
        """Pin active `media_key` so LRU eviction NEVER deletes segments of the currently playing movie (F15)."""
        if media_key:
            with self._lock:
                self._pinned_media_keys.add(media_key)

    def unpin_media(self, media_key: str) -> None:
        if media_key:
            with self._lock:
                self._pinned_media_keys.discard(media_key)

    @property
    def pinned_media_keys(self) -> set[str]:
        with self._lock:
            return set(self._pinned_media_keys)

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS translation_cache (
                    media_key TEXT NOT NULL,
                    segment_key TEXT NOT NULL,
                    context_hash TEXT NOT NULL,
                    source_lang TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    vi_text TEXT NOT NULL,
                    emotion TEXT NOT NULL,
                    inline_cue TEXT NOT NULL DEFAULT '',
                    pronoun_pair TEXT NOT NULL DEFAULT '',
                    quality_score REAL NOT NULL DEFAULT 100.0,
                    created_at REAL NOT NULL,
                    last_access_at REAL NOT NULL,
                    PRIMARY KEY (media_key, segment_key, context_hash)
                );

                CREATE TABLE IF NOT EXISTS audio_cache (
                    media_key TEXT NOT NULL,
                    segment_key TEXT NOT NULL,
                    context_hash TEXT NOT NULL,
                    voice_id TEXT NOT NULL,
                    speed_bucket TEXT NOT NULL,
                    vi_text TEXT NOT NULL,
                    emotion TEXT NOT NULL,
                    voice_used TEXT NOT NULL,
                    tts_engine TEXT NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    duration_s REAL NOT NULL,
                    wav_blob BLOB NOT NULL,
                    byte_size INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    last_access_at REAL NOT NULL,
                    PRIMARY KEY (media_key, segment_key, context_hash, voice_id, speed_bucket)
                );

                CREATE TABLE IF NOT EXISTS vod_media (
                    media_key TEXT PRIMARY KEY,
                    canonical_url TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    duration_s REAL NOT NULL DEFAULT 0.0,
                    source_lang TEXT NOT NULL DEFAULT 'auto',
                    timeline_source TEXT NOT NULL DEFAULT 'unknown',
                    genre_profile TEXT NOT NULL DEFAULT 'conversation',
                    context_hash TEXT NOT NULL DEFAULT '',
                    term_ledger_json TEXT NOT NULL DEFAULT '[]',
                    cast_locked INTEGER NOT NULL DEFAULT 0,
                    is_native_vi INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_access_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vod_cast (
                    media_key TEXT NOT NULL,
                    speaker_id TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    gender TEXT NOT NULL,
                    voice_id TEXT NOT NULL,
                    pitch_st REAL NOT NULL DEFAULT 0.0,
                    centroid_f32 BLOB NOT NULL DEFAULT X'',
                    clone_emb_blob BLOB NOT NULL DEFAULT X'',
                    ref_codes_blob BLOB NOT NULL DEFAULT X'',
                    golden_ref_flac BLOB NOT NULL DEFAULT X'',
                    golden_snr_db REAL NOT NULL DEFAULT 0.0,
                    pronoun_self TEXT NOT NULL DEFAULT '',
                    pronoun_addr TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (media_key, speaker_id)
                );

                CREATE TABLE IF NOT EXISTS vod_segments (
                    media_key TEXT NOT NULL,
                    seg_index INTEGER NOT NULL,
                    start_s REAL NOT NULL,
                    end_s REAL NOT NULL,
                    next_start_s REAL,
                    raw_speaker_hint TEXT NOT NULL DEFAULT '',
                    source_text TEXT NOT NULL DEFAULT '',
                    speaker_id TEXT NOT NULL DEFAULT '',
                    addressee_id TEXT NOT NULL DEFAULT '',
                    vi_text TEXT NOT NULL DEFAULT '',
                    emotion TEXT NOT NULL DEFAULT 'neutral',
                    inline_cue TEXT NOT NULL DEFAULT '',
                    pronoun_pair TEXT NOT NULL DEFAULT '',
                    state TEXT NOT NULL DEFAULT 'CUE_PARSED',
                    budget_s REAL NOT NULL DEFAULT 0.0,
                    engine_used TEXT NOT NULL DEFAULT '',
                    audio_flac BLOB NOT NULL DEFAULT X'',
                    audio_dur_s REAL NOT NULL DEFAULT 0.0,
                    audio_byte_size INTEGER NOT NULL DEFAULT 0,
                    voice_used TEXT NOT NULL DEFAULT '',
                    speaker_name TEXT NOT NULL DEFAULT '',
                    speaker_color TEXT NOT NULL DEFAULT '#38bdf8',
                    gender TEXT NOT NULL DEFAULT '',
                    source_lang TEXT NOT NULL DEFAULT 'auto',
                    created_at REAL NOT NULL,
                    last_access_at REAL NOT NULL,
                    PRIMARY KEY (media_key, seg_index)
                );

                CREATE INDEX IF NOT EXISTS idx_audio_cache_lru
                ON audio_cache(last_access_at ASC);

                CREATE INDEX IF NOT EXISTS idx_translation_cache_lru
                ON translation_cache(last_access_at ASC);

                CREATE INDEX IF NOT EXISTS idx_vod_segments_time
                ON vod_segments(media_key, start_s ASC);

                CREATE INDEX IF NOT EXISTS idx_vod_segments_state
                ON vod_segments(media_key, state);

                CREATE INDEX IF NOT EXISTS idx_vod_media_lru
                ON vod_media(last_access_at ASC);
                """
            )
            self._conn.commit()
            # Safe migration for pre-existing `.vibedub_cache.sqlite3` created without `clone_emb_blob`
            vc_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(vod_cast)").fetchall()}
            if "clone_emb_blob" not in vc_cols:
                self._conn.execute("ALTER TABLE vod_cast ADD COLUMN clone_emb_blob BLOB NOT NULL DEFAULT X''")
                self._conn.commit()
            self.prune()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def get_translation(
        self,
        media_key: str,
        segment_key: str,
        context_hash: str,
        now: Optional[float] = None,
    ) -> Optional[CachedTranslationRecord]:
        ts = now if now is not None else time.time()
        cutoff = ts - self.ttl_seconds
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM translation_cache
                WHERE media_key = ? AND segment_key = ? AND context_hash = ?
                """,
                (media_key, segment_key, context_hash),
            ).fetchone()
            if row is None:
                self._misses_translation += 1
                return None
            if float(row["last_access_at"]) < cutoff:
                self._conn.execute(
                    "DELETE FROM translation_cache WHERE media_key = ? AND segment_key = ? AND context_hash = ?",
                    (media_key, segment_key, context_hash),
                )
                self._conn.commit()
                self._evictions += 1
                self._misses_translation += 1
                return None

            self._conn.execute(
                """
                UPDATE translation_cache SET last_access_at = ?
                WHERE media_key = ? AND segment_key = ? AND context_hash = ?
                """,
                (ts, media_key, segment_key, context_hash),
            )
            self._conn.commit()
            self._hits_translation += 1
            return CachedTranslationRecord(
                media_key=row["media_key"],
                segment_key=row["segment_key"],
                context_hash=row["context_hash"],
                source_lang=row["source_lang"],
                source_text=row["source_text"],
                vi_text=row["vi_text"],
                emotion=row["emotion"],
                inline_cue=row["inline_cue"],
                pronoun_pair=row["pronoun_pair"],
                quality_score=float(row["quality_score"]),
            )

    def put_translation(
        self,
        media_key: str,
        segment_key: str,
        context_hash: str,
        source_lang: str,
        source_text: str,
        vi_text: str,
        emotion: str = "neutral",
        inline_cue: str = "",
        pronoun_pair: str = "",
        quality_score: float = 100.0,
        now: Optional[float] = None,
    ) -> None:
        if not vi_text:
            return
        ts = now if now is not None else time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO translation_cache (
                    media_key, segment_key, context_hash, source_lang, source_text,
                    vi_text, emotion, inline_cue, pronoun_pair, quality_score,
                    created_at, last_access_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(media_key, segment_key, context_hash) DO UPDATE SET
                    vi_text = excluded.vi_text,
                    emotion = excluded.emotion,
                    inline_cue = excluded.inline_cue,
                    pronoun_pair = excluded.pronoun_pair,
                    quality_score = excluded.quality_score,
                    last_access_at = excluded.last_access_at
                """,
                (
                    media_key,
                    segment_key,
                    context_hash,
                    source_lang,
                    source_text,
                    vi_text,
                    emotion,
                    inline_cue,
                    pronoun_pair,
                    float(quality_score),
                    ts,
                    ts,
                ),
            )
            self._conn.commit()
            self._writes_since_prune += 1
            if self._writes_since_prune >= 12:
                self.prune(now=ts)

    def get_audio(
        self,
        media_key: str,
        segment_key: str,
        context_hash: str,
        voice_id: str,
        speed_bucket: str,
        now: Optional[float] = None,
    ) -> Optional[CachedAudioRecord]:
        ts = now if now is not None else time.time()
        cutoff = ts - self.ttl_seconds
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM audio_cache
                WHERE media_key = ? AND segment_key = ? AND context_hash = ?
                  AND voice_id = ? AND speed_bucket = ?
                """,
                (media_key, segment_key, context_hash, voice_id, speed_bucket),
            ).fetchone()
            if row is None:
                self._misses_audio += 1
                return None
            if float(row["last_access_at"]) < cutoff:
                self._conn.execute(
                    """
                    DELETE FROM audio_cache
                    WHERE media_key = ? AND segment_key = ? AND context_hash = ?
                      AND voice_id = ? AND speed_bucket = ?
                    """,
                    (media_key, segment_key, context_hash, voice_id, speed_bucket),
                )
                self._conn.commit()
                self._evictions += 1
                self._misses_audio += 1
                return None

            self._conn.execute(
                """
                UPDATE audio_cache SET last_access_at = ?
                WHERE media_key = ? AND segment_key = ? AND context_hash = ?
                  AND voice_id = ? AND speed_bucket = ?
                """,
                (ts, media_key, segment_key, context_hash, voice_id, speed_bucket),
            )
            self._conn.commit()
            self._hits_audio += 1
            raw_blob = bytes(row["wav_blob"])
            return CachedAudioRecord(
                media_key=row["media_key"],
                segment_key=row["segment_key"],
                context_hash=row["context_hash"],
                voice_id=row["voice_id"],
                speed_bucket=row["speed_bucket"],
                vi_text=row["vi_text"],
                emotion=row["emotion"],
                voice_used=row["voice_used"],
                tts_engine=row["tts_engine"],
                sample_rate=int(row["sample_rate"]),
                duration_s=float(row["duration_s"]),
                wav_bytes=_ensure_wav_bytes(raw_blob),
            )

    def get_audio_raw(
        self,
        media_key: str,
        segment_key: str,
        context_hash: str,
        voice_id: str,
        speed_bucket: str,
        now: Optional[float] = None,
    ) -> Optional[CachedAudioRecord]:
        """Same as `get_audio`, but returns raw stored bytes (lossless FLAC when available) without WAV expansion."""
        ts = now if now is not None else time.time()
        cutoff = ts - self.ttl_seconds
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM audio_cache
                WHERE media_key = ? AND segment_key = ? AND context_hash = ?
                  AND voice_id = ? AND speed_bucket = ?
                """,
                (media_key, segment_key, context_hash, voice_id, speed_bucket),
            ).fetchone()
            if row is None or float(row["last_access_at"]) < cutoff:
                return None
            self._conn.execute(
                """
                UPDATE audio_cache SET last_access_at = ?
                WHERE media_key = ? AND segment_key = ? AND context_hash = ?
                  AND voice_id = ? AND speed_bucket = ?
                """,
                (ts, media_key, segment_key, context_hash, voice_id, speed_bucket),
            )
            self._conn.commit()
            self._hits_audio += 1
            return CachedAudioRecord(
                media_key=row["media_key"],
                segment_key=row["segment_key"],
                context_hash=row["context_hash"],
                voice_id=row["voice_id"],
                speed_bucket=row["speed_bucket"],
                vi_text=row["vi_text"],
                emotion=row["emotion"],
                voice_used=row["voice_used"],
                tts_engine=row["tts_engine"],
                sample_rate=int(row["sample_rate"]),
                duration_s=float(row["duration_s"]),
                wav_bytes=bytes(row["wav_blob"]),
            )

    def put_audio(
        self,
        media_key: str,
        segment_key: str,
        context_hash: str,
        voice_id: str,
        speed_bucket: str,
        vi_text: str,
        emotion: str,
        voice_used: str,
        tts_engine: str,
        sample_rate: int,
        duration_s: float,
        wav_bytes: bytes,
        now: Optional[float] = None,
    ) -> None:
        if not wav_bytes:
            return
        stored_blob = _try_compress_real_wav_to_flac(wav_bytes)
        if len(stored_blob) > self.max_bytes:
            return
        ts = now if now is not None else time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audio_cache (
                    media_key, segment_key, context_hash, voice_id, speed_bucket,
                    vi_text, emotion, voice_used, tts_engine, sample_rate,
                    duration_s, wav_blob, byte_size, created_at, last_access_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(media_key, segment_key, context_hash, voice_id, speed_bucket) DO UPDATE SET
                    vi_text = excluded.vi_text,
                    emotion = excluded.emotion,
                    voice_used = excluded.voice_used,
                    tts_engine = excluded.tts_engine,
                    sample_rate = excluded.sample_rate,
                    duration_s = excluded.duration_s,
                    wav_blob = excluded.wav_blob,
                    byte_size = excluded.byte_size,
                    last_access_at = excluded.last_access_at
                """,
                (
                    media_key,
                    segment_key,
                    context_hash,
                    voice_id,
                    speed_bucket,
                    vi_text,
                    emotion,
                    voice_used,
                    tts_engine,
                    int(sample_rate),
                    float(duration_s),
                    sqlite3.Binary(stored_blob),
                    len(stored_blob),
                    ts,
                    ts,
                ),
            )
            self._conn.commit()
            self._writes_since_prune += 1
            total_b = self._total_audio_bytes_unlocked()
            if total_b > self.max_bytes or self._writes_since_prune >= 8:
                self.prune(now=ts)

    def _total_audio_bytes_unlocked(self) -> int:
        r1 = self._conn.execute("SELECT COALESCE(SUM(byte_size), 0) AS total FROM audio_cache").fetchone()
        r2 = self._conn.execute("SELECT COALESCE(SUM(audio_byte_size), 0) AS total FROM vod_segments").fetchone()
        return (int(r1["total"]) if r1 else 0) + (int(r2["total"]) if r2 else 0)

    def prune(self, now: Optional[float] = None) -> int:
        ts = now if now is not None else time.time()
        cutoff = ts - self.ttl_seconds
        evicted = 0
        with self._lock:
            self._writes_since_prune = 0
            pinned = set(self._pinned_media_keys)

            if pinned:
                ph = ",".join("?" for _ in pinned)
                p_list = list(pinned)
                cur1 = self._conn.execute(
                    f"DELETE FROM translation_cache WHERE last_access_at < ? AND media_key NOT IN ({ph})",
                    [cutoff, *p_list],
                )
                cur2 = self._conn.execute(
                    f"DELETE FROM audio_cache WHERE last_access_at < ? AND media_key NOT IN ({ph})",
                    [cutoff, *p_list],
                )
                cur_vod = self._conn.execute(
                    f"DELETE FROM vod_segments WHERE last_access_at < ? AND media_key NOT IN ({ph})",
                    [cutoff, *p_list],
                )
            else:
                cur1 = self._conn.execute("DELETE FROM translation_cache WHERE last_access_at < ?", (cutoff,))
                cur2 = self._conn.execute("DELETE FROM audio_cache WHERE last_access_at < ?", (cutoff,))
                cur_vod = self._conn.execute("DELETE FROM vod_segments WHERE last_access_at < ?", (cutoff,))
            evicted += max(cur1.rowcount, 0) + max(cur2.rowcount, 0) + max(cur_vod.rowcount, 0)

            # Enforce max_bytes budget via oldest last_access_at LRU eviction, NEVER evicting pinned `media_key`s!
            total_b = self._total_audio_bytes_unlocked()
            if total_b > self.max_bytes:
                target_b = int(self.max_bytes * 0.85)
                rows_ac = self._conn.execute(
                    """
                    SELECT rowid, media_key, byte_size FROM audio_cache
                    ORDER BY last_access_at ASC, created_at ASC
                    """
                ).fetchall()
                to_del_ac: list[int] = []
                for r in rows_ac:
                    if total_b <= target_b:
                        break
                    if r["media_key"] in pinned:
                        continue
                    to_del_ac.append(int(r["rowid"]))
                    total_b -= int(r["byte_size"])
                if to_del_ac:
                    placeholders = ",".join("?" for _ in to_del_ac)
                    self._conn.execute(f"DELETE FROM audio_cache WHERE rowid IN ({placeholders})", to_del_ac)
                    evicted += len(to_del_ac)

                if total_b > self.max_bytes:
                    rows_vod = self._conn.execute(
                        """
                        SELECT rowid, media_key, audio_byte_size FROM vod_segments
                        WHERE audio_byte_size > 0
                        ORDER BY last_access_at ASC, created_at ASC
                        """
                    ).fetchall()
                    to_del_vod: list[int] = []
                    for r in rows_vod:
                        if total_b <= target_b:
                            break
                        if r["media_key"] in pinned:
                            continue
                        to_del_vod.append(int(r["rowid"]))
                        total_b -= int(r["audio_byte_size"])
                    if to_del_vod:
                        placeholders = ",".join("?" for _ in to_del_vod)
                        self._conn.execute(f"DELETE FROM vod_segments WHERE rowid IN ({placeholders})", to_del_vod)
                        evicted += len(to_del_vod)

            # Cap translation_cache rows at 8,000 max
            t_count_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM translation_cache").fetchone()
            t_count = int(t_count_row["cnt"]) if t_count_row else 0
            if t_count > 8000:
                excess = t_count - 7000
                cur3 = self._conn.execute(
                    """
                    DELETE FROM translation_cache WHERE rowid IN (
                        SELECT rowid FROM translation_cache ORDER BY last_access_at ASC LIMIT ?
                    )
                    """,
                    (excess,),
                )
                evicted += max(cur3.rowcount, 0)

            self._conn.commit()
            self._evictions += evicted
        return evicted

    # -----------------------------------------------------------------------
    # v5.0 DB-First VOD State-Machine Operations (`vod_media`, `vod_cast`, `vod_segments`)
    # -----------------------------------------------------------------------

    def upsert_vod_media(self, rec: VODMediaRecord, now: Optional[float] = None) -> VODMediaRecord:
        ts = now if now is not None else time.time()
        created = rec.created_at or ts
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO vod_media (
                    media_key, canonical_url, title, duration_s, source_lang, timeline_source,
                    genre_profile, context_hash, term_ledger_json, cast_locked, is_native_vi,
                    created_at, last_access_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(media_key) DO UPDATE SET
                    canonical_url = CASE WHEN excluded.canonical_url != '' THEN excluded.canonical_url ELSE vod_media.canonical_url END,
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE vod_media.title END,
                    duration_s = CASE WHEN excluded.duration_s > 0 THEN excluded.duration_s ELSE vod_media.duration_s END,
                    source_lang = CASE WHEN excluded.source_lang != 'auto' THEN excluded.source_lang ELSE vod_media.source_lang END,
                    timeline_source = CASE WHEN excluded.timeline_source != 'unknown' THEN excluded.timeline_source ELSE vod_media.timeline_source END,
                    genre_profile = CASE WHEN excluded.genre_profile != '' THEN excluded.genre_profile ELSE vod_media.genre_profile END,
                    context_hash = CASE WHEN excluded.context_hash != '' THEN excluded.context_hash ELSE vod_media.context_hash END,
                    term_ledger_json = CASE WHEN excluded.term_ledger_json != '[]' THEN excluded.term_ledger_json ELSE vod_media.term_ledger_json END,
                    cast_locked = CASE WHEN excluded.cast_locked != 0 THEN excluded.cast_locked ELSE vod_media.cast_locked END,
                    is_native_vi = CASE WHEN excluded.is_native_vi != 0 THEN excluded.is_native_vi ELSE vod_media.is_native_vi END,
                    last_access_at = excluded.last_access_at
                """,
                (
                    rec.media_key,
                    rec.canonical_url,
                    rec.title,
                    float(rec.duration_s),
                    rec.source_lang,
                    rec.timeline_source,
                    rec.genre_profile,
                    rec.context_hash,
                    rec.term_ledger_json,
                    1 if rec.cast_locked else 0,
                    1 if rec.is_native_vi else 0,
                    created,
                    ts,
                ),
            )
            self._conn.commit()
        rec.created_at = created
        rec.last_access_at = ts
        return rec

    def get_vod_media(self, media_key: str) -> Optional[VODMediaRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM vod_media WHERE media_key = ?", (media_key,)).fetchone()
            if row is None:
                return None
            return VODMediaRecord(
                media_key=row["media_key"],
                canonical_url=row["canonical_url"],
                title=row["title"],
                duration_s=float(row["duration_s"]),
                source_lang=row["source_lang"],
                timeline_source=row["timeline_source"],
                genre_profile=row["genre_profile"],
                context_hash=row["context_hash"],
                term_ledger_json=row["term_ledger_json"],
                cast_locked=bool(row["cast_locked"]),
                is_native_vi=bool(row["is_native_vi"]),
                created_at=float(row["created_at"]),
                last_access_at=float(row["last_access_at"]),
            )

    def upsert_vod_cast(self, cast_records: list[VODCastRecord]) -> None:
        if not cast_records:
            return
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO vod_cast (
                    media_key, speaker_id, display_name, gender, voice_id, pitch_st,
                    centroid_f32, clone_emb_blob, ref_codes_blob, golden_ref_flac, golden_snr_db,
                    pronoun_self, pronoun_addr
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(media_key, speaker_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    gender = excluded.gender,
                    voice_id = excluded.voice_id,
                    pitch_st = excluded.pitch_st,
                    centroid_f32 = CASE WHEN length(excluded.centroid_f32) > 0 THEN excluded.centroid_f32 ELSE vod_cast.centroid_f32 END,
                    clone_emb_blob = CASE WHEN length(excluded.clone_emb_blob) > 0 THEN excluded.clone_emb_blob ELSE vod_cast.clone_emb_blob END,
                    ref_codes_blob = CASE WHEN length(excluded.ref_codes_blob) > 0 THEN excluded.ref_codes_blob ELSE vod_cast.ref_codes_blob END,
                    golden_ref_flac = CASE WHEN length(excluded.golden_ref_flac) > 0 THEN excluded.golden_ref_flac ELSE vod_cast.golden_ref_flac END,
                    golden_snr_db = CASE WHEN excluded.golden_snr_db > vod_cast.golden_snr_db THEN excluded.golden_snr_db ELSE vod_cast.golden_snr_db END,
                    pronoun_self = excluded.pronoun_self,
                    pronoun_addr = excluded.pronoun_addr
                """,
                [
                    (
                        c.media_key,
                        c.speaker_id,
                        c.display_name,
                        c.gender,
                        c.voice_id,
                        float(c.pitch_st),
                        sqlite3.Binary(c.centroid_f32 or b""),
                        sqlite3.Binary(c.clone_emb_blob or b""),
                        sqlite3.Binary(c.ref_codes_blob or b""),
                        sqlite3.Binary(c.golden_ref_flac or b""),
                        float(c.golden_snr_db),
                        c.pronoun_self,
                        c.pronoun_addr,
                    )
                    for c in cast_records
                ],
            )
            self._conn.commit()

    def get_vod_cast(self, media_key: str) -> list[VODCastRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM vod_cast WHERE media_key = ? ORDER BY speaker_id ASC", (media_key,)
            ).fetchall()
            return [
                VODCastRecord(
                    media_key=r["media_key"],
                    speaker_id=r["speaker_id"],
                    display_name=r["display_name"],
                    gender=r["gender"],
                    voice_id=r["voice_id"],
                    pitch_st=float(r["pitch_st"]),
                    centroid_f32=bytes(r["centroid_f32"] or b""),
                    clone_emb_blob=bytes(r["clone_emb_blob"] or b"") if "clone_emb_blob" in r.keys() else b"",
                    ref_codes_blob=bytes(r["ref_codes_blob"] or b""),
                    golden_ref_flac=bytes(r["golden_ref_flac"] or b""),
                    golden_snr_db=float(r["golden_snr_db"]),
                    pronoun_self=r["pronoun_self"],
                    pronoun_addr=r["pronoun_addr"],
                )
                for r in rows
            ]

    def upsert_vod_segments(self, segments: list[VODSegmentRecord], now: Optional[float] = None) -> None:
        if not segments:
            return
        ts = now if now is not None else time.time()
        with self._lock:
            rows = []
            for s in segments:
                st = s.state if s.state in VALID_VOD_STATES else "CUE_PARSED"
                flac_b = _try_compress_real_wav_to_flac(s.audio_flac) if s.audio_flac else b""
                rows.append(
                    (
                        s.media_key,
                        int(s.seg_index),
                        float(s.start_s),
                        float(s.end_s),
                        float(s.next_start_s) if s.next_start_s is not None else None,
                        s.raw_speaker_hint,
                        s.source_text,
                        s.speaker_id,
                        s.addressee_id,
                        s.vi_text,
                        s.emotion,
                        s.inline_cue,
                        s.pronoun_pair,
                        st,
                        float(s.budget_s),
                        s.engine_used,
                        sqlite3.Binary(flac_b),
                        float(s.audio_dur_s),
                        len(flac_b),
                        s.voice_used,
                        s.speaker_name,
                        s.speaker_color,
                        s.gender,
                        s.source_lang,
                        ts,
                        ts,
                    )
                )
            self._conn.executemany(
                """
                INSERT INTO vod_segments (
                    media_key, seg_index, start_s, end_s, next_start_s, raw_speaker_hint,
                    source_text, speaker_id, addressee_id, vi_text, emotion, inline_cue,
                    pronoun_pair, state, budget_s, engine_used, audio_flac, audio_dur_s,
                    audio_byte_size, voice_used, speaker_name, speaker_color, gender,
                    source_lang, created_at, last_access_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(media_key, seg_index) DO UPDATE SET
                    start_s = excluded.start_s,
                    end_s = excluded.end_s,
                    next_start_s = excluded.next_start_s,
                    raw_speaker_hint = CASE WHEN excluded.raw_speaker_hint != '' THEN excluded.raw_speaker_hint ELSE vod_segments.raw_speaker_hint END,
                    source_text = CASE WHEN excluded.source_text != '' THEN excluded.source_text ELSE vod_segments.source_text END,
                    speaker_id = CASE WHEN excluded.speaker_id != '' THEN excluded.speaker_id ELSE vod_segments.speaker_id END,
                    addressee_id = CASE WHEN excluded.addressee_id != '' THEN excluded.addressee_id ELSE vod_segments.addressee_id END,
                    vi_text = CASE WHEN excluded.vi_text != '' THEN excluded.vi_text ELSE vod_segments.vi_text END,
                    emotion = excluded.emotion,
                    inline_cue = excluded.inline_cue,
                    pronoun_pair = CASE WHEN excluded.pronoun_pair != '' THEN excluded.pronoun_pair ELSE vod_segments.pronoun_pair END,
                    state = excluded.state,
                    budget_s = CASE WHEN excluded.budget_s > 0 THEN excluded.budget_s ELSE vod_segments.budget_s END,
                    engine_used = CASE WHEN excluded.engine_used != '' THEN excluded.engine_used ELSE vod_segments.engine_used END,
                    audio_flac = CASE WHEN length(excluded.audio_flac) > 0 THEN excluded.audio_flac ELSE vod_segments.audio_flac END,
                    audio_dur_s = CASE WHEN excluded.audio_dur_s > 0 THEN excluded.audio_dur_s ELSE vod_segments.audio_dur_s END,
                    audio_byte_size = CASE WHEN excluded.audio_byte_size > 0 THEN excluded.audio_byte_size ELSE vod_segments.audio_byte_size END,
                    voice_used = CASE WHEN excluded.voice_used != '' THEN excluded.voice_used ELSE vod_segments.voice_used END,
                    speaker_name = CASE WHEN excluded.speaker_name != '' THEN excluded.speaker_name ELSE vod_segments.speaker_name END,
                    speaker_color = CASE WHEN excluded.speaker_color != '' THEN excluded.speaker_color ELSE vod_segments.speaker_color END,
                    gender = CASE WHEN excluded.gender != '' THEN excluded.gender ELSE vod_segments.gender END,
                    source_lang = CASE WHEN excluded.source_lang != 'auto' THEN excluded.source_lang ELSE vod_segments.source_lang END,
                    last_access_at = excluded.last_access_at
                """,
                rows,
            )
            self._conn.commit()
            if self._total_audio_bytes_unlocked() > self.max_bytes:
                self.prune(now=ts)

    def transition_vod_segment_state(
        self,
        media_key: str,
        seg_index: int,
        new_state: VODSegmentState,
        *,
        audio_flac: Optional[bytes] = None,
        audio_dur_s: Optional[float] = None,
        engine_used: Optional[str] = None,
        voice_used: Optional[str] = None,
        vi_text: Optional[str] = None,
        speaker_id: Optional[str] = None,
        speaker_name: Optional[str] = None,
        speaker_color: Optional[str] = None,
        gender: Optional[str] = None,
        emotion: Optional[str] = None,
        pronoun_pair: Optional[str] = None,
        now: Optional[float] = None,
    ) -> None:
        if new_state not in VALID_VOD_STATES:
            raise ValueError(f"Invalid VOD segment state: {new_state}")
        ts = now if now is not None else time.time()
        sets = ["state = ?", "last_access_at = ?"]
        params: list[object] = [new_state, ts]
        if audio_flac is not None:
            comp = _try_compress_real_wav_to_flac(audio_flac)
            sets.extend(["audio_flac = ?", "audio_byte_size = ?"])
            params.extend([sqlite3.Binary(comp), len(comp)])
        if audio_dur_s is not None:
            sets.append("audio_dur_s = ?")
            params.append(float(audio_dur_s))
        if engine_used is not None:
            sets.append("engine_used = ?")
            params.append(engine_used)
        if voice_used is not None:
            sets.append("voice_used = ?")
            params.append(voice_used)
        if vi_text is not None:
            sets.append("vi_text = ?")
            params.append(vi_text)
        if speaker_id is not None:
            sets.append("speaker_id = ?")
            params.append(speaker_id)
        if speaker_name is not None:
            sets.append("speaker_name = ?")
            params.append(speaker_name)
        if speaker_color is not None:
            sets.append("speaker_color = ?")
            params.append(speaker_color)
        if gender is not None:
            sets.append("gender = ?")
            params.append(gender)
        if emotion is not None:
            sets.append("emotion = ?")
            params.append(emotion)
        if pronoun_pair is not None:
            sets.append("pronoun_pair = ?")
            params.append(pronoun_pair)
        params.extend([media_key, int(seg_index)])
        with self._lock:
            self._conn.execute(
                f"UPDATE vod_segments SET {', '.join(sets)} WHERE media_key = ? AND seg_index = ?",
                params,
            )
            self._conn.commit()

    def get_vod_segments(
        self,
        media_key: str,
        *,
        start_s: Optional[float] = None,
        end_s: Optional[float] = None,
        states: Optional[list[str]] = None,
        include_audio: bool = True,
    ) -> list[VODSegmentRecord]:
        clauses = ["media_key = ?"]
        params: list[object] = [media_key]
        if start_s is not None:
            clauses.append("end_s >= ?")
            params.append(float(start_s))
        if end_s is not None:
            clauses.append("start_s <= ?")
            params.append(float(end_s))
        if states:
            ph = ",".join("?" for _ in states)
            clauses.append(f"state IN ({ph})")
            params.extend(states)
        cols = (
            "*"
            if include_audio
            else (
                "media_key, seg_index, start_s, end_s, next_start_s, raw_speaker_hint, source_text, "
                "speaker_id, addressee_id, vi_text, emotion, inline_cue, pronoun_pair, state, budget_s, "
                "engine_used, X'' AS audio_flac, audio_dur_s, voice_used, speaker_name, speaker_color, "
                "gender, source_lang"
            )
        )
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {cols} FROM vod_segments WHERE {' AND '.join(clauses)} ORDER BY seg_index ASC",
                params,
            ).fetchall()
            return [
                VODSegmentRecord(
                    media_key=r["media_key"],
                    seg_index=int(r["seg_index"]),
                    start_s=float(r["start_s"]),
                    end_s=float(r["end_s"]),
                    next_start_s=float(r["next_start_s"]) if r["next_start_s"] is not None else None,
                    raw_speaker_hint=r["raw_speaker_hint"],
                    source_text=r["source_text"],
                    speaker_id=r["speaker_id"],
                    addressee_id=r["addressee_id"],
                    vi_text=r["vi_text"],
                    emotion=r["emotion"],
                    inline_cue=r["inline_cue"],
                    pronoun_pair=r["pronoun_pair"],
                    state=r["state"],
                    budget_s=float(r["budget_s"]),
                    engine_used=r["engine_used"],
                    audio_flac=bytes(r["audio_flac"] or b""),
                    audio_dur_s=float(r["audio_dur_s"]),
                    voice_used=r["voice_used"],
                    speaker_name=r["speaker_name"],
                    speaker_color=r["speaker_color"],
                    gender=r["gender"],
                    source_lang=r["source_lang"],
                )
                for r in rows
            ]

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM translation_cache")
            self._conn.execute("DELETE FROM audio_cache")
            self._conn.execute("DELETE FROM vod_segments")
            self._conn.execute("DELETE FROM vod_cast")
            self._conn.execute("DELETE FROM vod_media")
            self._conn.commit()

    def stats(self) -> dict:
        with self._lock:
            t_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM translation_cache").fetchone()
            a_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(byte_size), 0) AS bytes FROM audio_cache"
            ).fetchone()
            vm_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM vod_media").fetchone()
            vs_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(audio_byte_size), 0) AS bytes FROM vod_segments"
            ).fetchone()
            return {
                "db_path": str(self.db_path),
                "translation_entries": int(t_row["cnt"]) if t_row else 0,
                "audio_entries": int(a_row["cnt"]) if a_row else 0,
                "audio_bytes": (int(a_row["bytes"]) if a_row else 0) + (int(vs_row["bytes"]) if vs_row else 0),
                "vod_media_count": int(vm_row["cnt"]) if vm_row else 0,
                "vod_segments_count": int(vs_row["cnt"]) if vs_row else 0,
                "vod_flac_bytes": int(vs_row["bytes"]) if vs_row else 0,
                "pinned_media_keys": sorted(self._pinned_media_keys),
                "max_bytes": self.max_bytes,
                "ttl_seconds": self.ttl_seconds,
                "hits_translation": self._hits_translation,
                "hits_audio": self._hits_audio,
                "misses_translation": self._misses_translation,
                "misses_audio": self._misses_audio,
                "evictions": self._evictions,
            }
