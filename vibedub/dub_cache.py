# vibedub/dub_cache.py — Persistent Bounded SQLite Translation & Synthesized WAV Cache (v4.1)
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_PATH = ROOT_DIR / ".vibedub_cache.sqlite3"
DEFAULT_TTL_SECONDS = 7 * 24 * 3600  # 7 days
DEFAULT_MAX_MB = 256.0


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


def normalize_media_key(media_ref: str = "", source_id: str = "") -> str:
    """
    Build a stable media cache key across rewinds and re-opens:
    - Extracts canonical YouTube/Bilibili video ID when URL has transient session/token query params.
    - Uses canonical path for local files, falling back to `source_id`.
    """
    raw = (media_ref or "").strip()
    if not raw:
        return (source_id or "default_media").strip()

    if raw.startswith(("http://", "https://")):
        try:
            parsed = urlparse(raw)
            host = (parsed.netloc or "").lower()
            qs = parse_qs(parsed.query)
            if "youtube.com" in host and "v" in qs and qs["v"]:
                return f"yt:{qs['v'][0]}"
            if "youtu.be" in host and parsed.path.strip("/"):
                return f"yt:{parsed.path.strip('/').split('/')[0]}"
            if "bilibili.com" in host:
                m_bv = re.search(r"(BV[0-9A-Za-z]+)", parsed.path)
                if m_bv:
                    return f"bili:{m_bv.group(1)}"
            # Strip volatile auth/range query params, keep origin + path
            return f"url:{host}{parsed.path}"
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

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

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

                CREATE INDEX IF NOT EXISTS idx_audio_cache_lru
                ON audio_cache(last_access_at ASC);

                CREATE INDEX IF NOT EXISTS idx_translation_cache_lru
                ON translation_cache(last_access_at ASC);
                """
            )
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
        if not wav_bytes or len(wav_bytes) > self.max_bytes:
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
                    sqlite3.Binary(wav_bytes),
                    len(wav_bytes),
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
        row = self._conn.execute("SELECT COALESCE(SUM(byte_size), 0) AS total FROM audio_cache").fetchone()
        return int(row["total"]) if row else 0

    def prune(self, now: Optional[float] = None) -> int:
        ts = now if now is not None else time.time()
        cutoff = ts - self.ttl_seconds
        evicted = 0
        with self._lock:
            self._writes_since_prune = 0
            cur1 = self._conn.execute("DELETE FROM translation_cache WHERE last_access_at < ?", (cutoff,))
            cur2 = self._conn.execute("DELETE FROM audio_cache WHERE last_access_at < ?", (cutoff,))
            evicted += max(cur1.rowcount, 0) + max(cur2.rowcount, 0)

            # Enforce max_bytes budget via oldest last_access_at LRU eviction
            total_b = self._total_audio_bytes_unlocked()
            if total_b > self.max_bytes:
                rows = self._conn.execute(
                    """
                    SELECT rowid, byte_size FROM audio_cache
                    ORDER BY last_access_at ASC, created_at ASC
                    """
                ).fetchall()
                to_delete: list[int] = []
                for r in rows:
                    if total_b <= int(self.max_bytes * 0.85):
                        break
                    to_delete.append(int(r["rowid"]))
                    total_b -= int(r["byte_size"])
                if to_delete:
                    placeholders = ",".join("?" for _ in to_delete)
                    self._conn.execute(f"DELETE FROM audio_cache WHERE rowid IN ({placeholders})", to_delete)
                    evicted += len(to_delete)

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

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM translation_cache")
            self._conn.execute("DELETE FROM audio_cache")
            self._conn.commit()

    def stats(self) -> dict:
        with self._lock:
            t_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM translation_cache").fetchone()
            a_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(byte_size), 0) AS bytes FROM audio_cache"
            ).fetchone()
            return {
                "db_path": str(self.db_path),
                "translation_entries": int(t_row["cnt"]) if t_row else 0,
                "audio_entries": int(a_row["cnt"]) if a_row else 0,
                "audio_bytes": int(a_row["bytes"]) if a_row else 0,
                "max_bytes": self.max_bytes,
                "ttl_seconds": self.ttl_seconds,
                "hits_translation": self._hits_translation,
                "hits_audio": self._hits_audio,
                "misses_translation": self._misses_translation,
                "misses_audio": self._misses_audio,
                "evictions": self._evictions,
            }
