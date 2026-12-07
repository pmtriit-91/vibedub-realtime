# vibedub/cinema_scout.py — Built-in Zero-Delay Cinema Player Scout (+18s Ahead, Accurate MKV Seek & 5.1 Center Split, v5.0)
from __future__ import annotations

import asyncio
import json
import os
import ssl
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import certifi
import httpx
import numpy as np

from .dub_cache import normalize_media_key
from .lookahead_engine import (
    LookaheadEngine,
    ScheduledDubSegment,
    SubCue,
    parse_vtt_or_srt,
    parse_youtube_json3,
    stitch_subtitle_cues,
)
from .source_router import SourceKind, SourceRouter
from .vod_extractor import (
    extract_youtube_video_id,
    fetch_youtube_innertube_bundle,
    parse_caption_payload_to_extracted_cues,
)


@dataclass
class CinemaMediaInfo:
    session_id: str
    title: str
    media_source: str              # local file path or resolved stream URL
    audio_source: str              # separate audio URL if DASH/yt-dlp split streams, else media_source
    is_local_file: bool
    duration_s: float
    audio_channels: int = 2
    has_surround_center: bool = False
    video_codec: str = "h264"
    audio_codec: str = "aac"
    needs_fmp4_remux: bool = False
    has_embedded_subs: bool = False
    cues: list[SubCue] = field(default_factory=list)
    canonical_media_key: str = ""
    initial_segments: list[ScheduledDubSegment] = field(default_factory=list)

    def to_dict(self, include_initial_segments: bool = True) -> dict:
        out = {
            "session_id": self.session_id,
            "title": self.title,
            "media_key": self.canonical_media_key or self.session_id,
            "is_local_file": self.is_local_file,
            "duration_s": round(self.duration_s, 2),
            "audio_channels": self.audio_channels,
            "has_surround_center": self.has_surround_center,
            "vocal_isolation_mode": "5.1_center_split" if self.has_surround_center else "mid_side_vocal_cut",
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "needs_fmp4_remux": self.needs_fmp4_remux,
            "has_subtitles": len(self.cues) > 0,
            "subtitle_cues_count": len(self.cues),
            "first_cue_pts_s": round(self.cues[0].pts_start, 3) if self.cues else None,
            "stream_url": f"/api/cinema/stream?session_id={self.session_id}",
        }
        if include_initial_segments:
            out["initial_ready_segments"] = [
                s.to_wire_dict(include_audio_b64=True) for s in self.initial_segments
            ]
        return out


def _probe_media(path_or_url: str, timeout_s: float = 12.0) -> dict:
    proc = subprocess.run(
        [
            "ffprobe",
            "-hide_banner",
            "-loglevel",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            path_or_url,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_s,
    )
    if proc.returncode != 0 or not proc.stdout:
        return {}
    try:
        return json.loads(proc.stdout)
    except Exception:
        return {}


def _extract_embedded_subtitles(path_or_url: str, sub_stream_index: int, lang: str = "auto") -> list[SubCue]:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            path_or_url,
            "-map",
            f"0:{sub_stream_index}",
            "-f",
            "webvtt",
            "pipe:1",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15.0,
    )
    if proc.returncode != 0 or not proc.stdout:
        return []
    return stitch_subtitle_cues(parse_vtt_or_srt(proc.stdout, default_lang=lang))


def decode_scout_audio_slice(
    audio_src: str,
    start_s: float,
    duration_s: float,
    isolate_center_51: bool = False,
    timeout_s: float = 15.0,
) -> np.ndarray:
    """
    Decode `[start_s .. start_s + duration_s]` at ~15x–50x realtime speed into 16kHz mono float32 PCM.
    If `isolate_center_51=True` (5.1 / 7.1 MKV/MP4), extracts pure `FC` (Front Center) channel
    so ASR & Speaker Diarization receive 100% isolated dialogue free of surround BGM/SFX!
    """
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(start_s, 0.0):.3f}",
        "-t",
        f"{max(duration_s, 0.5):.3f}",
        "-i",
        audio_src,
        "-vn",
    ]
    if isolate_center_51:
        cmd += ["-af", "pan=mono|c0=FC"]
    cmd += ["-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"]

    proc = subprocess.run(cmd, capture_output=True, check=False, timeout=timeout_s)
    if proc.returncode != 0 or not proc.stdout:
        if isolate_center_51:
            # Fallback to standard downmix if stream lacks explicit FC channel layout tag
            return decode_scout_audio_slice(audio_src, start_s, duration_s, isolate_center_51=False, timeout_s=timeout_s)
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


class CinemaScout:
    """
    v4.0 Built-in Cinema Player AI Scout (`SourceKind.CINEMA_OR_MPV`, Priority 1):
    - Decodes local `.mp4/.mkv/.webm/.mov` or `yt-dlp` URLs `+15..18s` ahead of current playhead at `10x+` speed.
    - Separates `5.1 / 7.1` Front Center dialogue channel when available.
    - Feeds `LookaheadEngine` so every dubbed line is ready in WebAudio/CoreAudio BEFORE the actor opens their mouth (`0.0s delay`).
    """

    SOURCE_ID = "cinema_player"
    LOOKAHEAD_TARGET_S = 18.0
    WINDOW_STEP_S = 7.5

    def __init__(self, lookahead: LookaheadEngine, router: SourceRouter) -> None:
        self.lookahead = lookahead
        self.router = router
        self.current_media: Optional[CinemaMediaInfo] = None
        self._scout_cursor_s: float = 0.0
        self._playhead_s: float = 0.0
        self._paused: bool = True
        self._scout_task: Optional[asyncio.Task] = None
        self._temp_files: list[str] = []
        self._wakeup = asyncio.Event()
        self._first_ready_evt = asyncio.Event()
        self._session_seq = 0

    def cleanup_temp_files(self) -> None:
        for p in self._temp_files:
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass
        self._temp_files.clear()

    async def stop(self) -> None:
        if self._scout_task and not self._scout_task.done():
            self._scout_task.cancel()
            try:
                await self._scout_task
            except asyncio.CancelledError:
                pass
        self._scout_task = None
        self.current_media = None
        await self.router.release(self.SOURCE_ID)

    async def load_local_file(self, file_path: str, title: Optional[str] = None, is_temp: bool = False) -> CinemaMediaInfo:
        path_obj = Path(file_path).expanduser().resolve()
        if not path_obj.exists():
            raise FileNotFoundError(f"Không tìm thấy file phim: {file_path}")
        if is_temp:
            self._temp_files.append(str(path_obj))

        probe = await asyncio.to_thread(_probe_media, str(path_obj))
        streams = probe.get("streams") or []
        fmt = probe.get("format") or {}
        dur = float(fmt.get("duration") or 0.0)

        v_codec = "h264"
        a_codec = "aac"
        a_channels = 2
        sub_idx: Optional[int] = None
        sub_lang = "auto"

        for st in streams:
            ctype = st.get("codec_type")
            if ctype == "video" and v_codec == "h264":
                v_codec = (st.get("codec_name") or "h264").lower()
            elif ctype == "audio":
                a_codec = (st.get("codec_name") or "aac").lower()
                a_channels = int(st.get("channels") or 2)
            elif ctype == "subtitle" and sub_idx is None:
                cname = (st.get("codec_name") or "").lower()
                if cname in ("subrip", "srt", "ass", "ssa", "webvtt", "mov_text"):
                    tags = st.get("tags") or {}
                    slang = (tags.get("language") or "").lower()
                    # Only pick foreign source subtitle track (skip Vietnamese target track)
                    if not slang.startswith("vi"):
                        sub_idx = int(st.get("index", 0))
                        if slang.startswith("en"):
                            sub_lang = "en"
                        elif slang.startswith(("ja", "jpn")):
                            sub_lang = "ja"
                        elif slang.startswith(("zh", "chi")):
                            sub_lang = "zh"
                        elif slang.startswith("ru"):
                            sub_lang = "ru"

        ext = path_obj.suffix.lower()
        has_center = a_channels >= 6
        needs_remux = (
            ext in (".mkv", ".avi", ".ts", ".flv")
            or has_center
            or a_codec not in ("aac", "mp3", "opus", "vorbis", "pcm_s16le")
        )

        cues: list[SubCue] = []
        if sub_idx is not None:
            cues = await asyncio.to_thread(_extract_embedded_subtitles, str(path_obj), sub_idx, sub_lang)

        self._session_seq += 1
        media_key = normalize_media_key(str(path_obj), f"file:{path_obj.name}")
        info = CinemaMediaInfo(
            session_id=f"cin_{self._session_seq}_{int(time.time())}",
            title=title or path_obj.name,
            media_source=str(path_obj),
            audio_source=str(path_obj),
            is_local_file=True,
            duration_s=dur,
            audio_channels=a_channels,
            has_surround_center=has_center,
            video_codec=v_codec,
            audio_codec=a_codec,
            needs_fmp4_remux=needs_remux,
            has_embedded_subs=len(cues) > 0,
            cues=cues,
            canonical_media_key=media_key,
        )
        await self._activate_session(info)
        return info

    async def load_uploaded_bytes(self, filename: str, raw_bytes: bytes) -> CinemaMediaInfo:
        suffix = Path(filename or "movie.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(prefix="vibedub_cinema_", suffix=suffix, delete=False) as tf:
            tf.write(raw_bytes)
            tmp_path = tf.name
        return await self.load_local_file(tmp_path, title=filename, is_temp=True)

    async def load_url(self, url: str) -> CinemaMediaInfo:
        clean_url = url.strip()
        if not clean_url:
            raise ValueError("URL trống")

        # Direct local path pasted into URL bar convenience
        if clean_url.startswith("/") or clean_url.startswith("file://"):
            local_p = clean_url.replace("file://", "")
            return await self.load_local_file(local_p)

        def _resolve_ytdlp(u: str) -> dict:
            # F17: Run `.venv` python `-m yt_dlp` with certifi SSL bundle (never broken bare `yt-dlp`)
            # Use `tv_embedded` / `android_sdkless` / `tv_simply,android` clients resilient to YouTube JS challenges
            env = dict(os.environ)
            env["SSL_CERT_FILE"] = certifi.where()
            env["REQUESTS_CA_BUNDLE"] = certifi.where()
            for client_arg in ("tv_embedded", "android_sdkless", "tv_simply,android"):
                try:
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "yt_dlp",
                            "--no-playlist",
                            "--dump-single-json",
                            "--extractor-args",
                            f"youtube:player_client={client_arg}",
                            "-f",
                            "best[ext=mp4][height<=1080]/best[height<=1080]/best",
                            u,
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=25.0,
                        env=env,
                    )
                    if proc.returncode == 0 and proc.stdout and proc.stdout.strip().startswith("{"):
                        return json.loads(proc.stdout)
                except Exception:
                    continue
            return {}

        meta = await asyncio.to_thread(_resolve_ytdlp, clean_url)
        cues: list[SubCue] = []
        if meta:
            stream_url = meta.get("url") or clean_url
            audio_url = stream_url
            req_fmts = meta.get("requested_formats") or []
            if len(req_fmts) >= 2:
                stream_url = req_fmts[0].get("url") or stream_url
                audio_url = req_fmts[1].get("url") or stream_url
            title = meta.get("title") or clean_url
            dur = float(meta.get("duration") or 0.0)
            cues = await self._fetch_ytdlp_subtitles(meta)
            needs_remux = ".m3u8" in stream_url or (len(req_fmts) >= 2)
        else:
            probe = await asyncio.to_thread(_probe_media, clean_url)
            fmt = probe.get("format") or {}
            stream_url = clean_url
            audio_url = clean_url
            title = Path(clean_url.split("?")[0]).name or "Web Stream"
            dur = float(fmt.get("duration") or 0.0)
            needs_remux = ".m3u8" in clean_url or ".mkv" in clean_url

        # Tier-1A Active InnerTube fallback for YouTube URLs if yt-dlp returned no subtitles
        if not cues and extract_youtube_video_id(clean_url):
            try:
                bundle = await fetch_youtube_innertube_bundle(clean_url)
                if bundle:
                    if bundle.title and title in (clean_url, "Web Stream", "watch"):
                        title = bundle.title
                    if bundle.duration_s > 0 and dur <= 0:
                        dur = bundle.duration_s
                    if bundle.audio_url and audio_url == clean_url:
                        audio_url = bundle.audio_url
                    if bundle.cues:
                        cues = stitch_subtitle_cues(
                            [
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
                        )
            except Exception:
                pass

        self._session_seq += 1
        media_key = normalize_media_key(clean_url, f"url:{self._session_seq}")
        info = CinemaMediaInfo(
            session_id=f"cin_{self._session_seq}_{int(time.time())}",
            title=title,
            media_source=stream_url,
            audio_source=audio_url,
            is_local_file=False,
            duration_s=dur,
            audio_channels=2,
            has_surround_center=False,
            needs_fmp4_remux=needs_remux,
            has_embedded_subs=len(cues) > 0,
            cues=cues,
            canonical_media_key=media_key,
        )
        await self._activate_session(info)
        return info

    async def _fetch_ytdlp_subtitles(self, meta: dict) -> list[SubCue]:
        subs = meta.get("subtitles") or {}
        auto_caps = meta.get("automatic_captions") or {}
        orig_lang = (meta.get("language") or "").split("-")[0].lower()
        cand_langs = [orig_lang] if orig_lang and orig_lang != "vi" else []
        for lg in ("ja", "en", "en-GB", "en-US", "zh-Hans", "zh-CN", "ru"):
            if lg not in cand_langs:
                cand_langs.append(lg)

        chosen_tracks = None
        chosen_lang = "auto"
        for pool in (subs, auto_caps):
            for lg in cand_langs:
                if lg in pool and pool[lg]:
                    chosen_tracks = pool[lg]
                    chosen_lang = lg.split("-")[0].lower()
                    break
            if chosen_tracks:
                break
        if not chosen_tracks:
            return []

        track_url = None
        ext_picked = "vtt"
        for ext_pref in ("json3", "vtt", "srv3"):
            for trk in chosen_tracks:
                if trk.get("ext") == ext_pref and trk.get("url"):
                    track_url = trk["url"]
                    ext_picked = ext_pref
                    break
            if track_url:
                break
        if not track_url:
            return []

        try:
            ssl_ctx = ssl.create_default_context(cafile=certifi.where())
            async with httpx.AsyncClient(verify=ssl_ctx, timeout=6.0, proxy=None, trust_env=False) as client:
                r = await client.get(track_url)
                if r.status_code == 200 and r.text:
                    ext_cues, _fmt = parse_caption_payload_to_extracted_cues(r.text, default_lang=chosen_lang)
                    if ext_cues:
                        return stitch_subtitle_cues(
                            [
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
                                for c in ext_cues
                            ]
                        )
        except Exception:
            pass
        return []

    async def _activate_session(self, info: CinemaMediaInfo) -> None:
        if self._scout_task and not self._scout_task.done():
            self._scout_task.cancel()
            try:
                await self._scout_task
            except asyncio.CancelledError:
                pass

        self.current_media = info
        self._playhead_s = 0.0
        self._scout_cursor_s = 0.0
        self._paused = False
        self._first_ready_evt.clear()
        self.lookahead.set_session_id(self.SOURCE_ID, info.session_id)

        # Immutable whole-video context pre-pass before first cue is translated (F11)
        if info.cues:
            self.lookahead.prepass_media_context(
                media_key=info.canonical_media_key or info.session_id,
                texts=[c.text for c in info.cues if not c.is_music],
                canonical_url=info.media_source,
                title=info.title,
                duration_s=info.duration_s,
                source_lang=info.cues[0].lang or "auto",
                timeline_source="embedded_subs" if info.is_local_file else "ytdlp_subs",
            )

        await self.router.acquire_or_heartbeat(
            source_id=self.SOURCE_ID,
            kind=SourceKind.CINEMA_OR_MPV,
            label=f"Cinema: {info.title[:36]}",
            media_ref=info.canonical_media_key or info.session_id,
            has_subtitles=info.has_embedded_subs,
            playhead_s=0.0,
            paused=False,
            takeover=True,
        )
        self.lookahead.update_clock(self.SOURCE_ID, 0.0, paused=False, playback_rate=1.0)
        self._scout_task = asyncio.create_task(self._scout_loop(info))
        # Wait up to 3.0s for initial window so opening 0..7.5s segments are returned in HTTP response (fixes F05!)
        try:
            await asyncio.wait_for(self._first_ready_evt.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            pass

    async def sync_playback(self, playhead_s: float, paused: bool, playback_rate: float = 1.0, seeked: bool = False) -> dict:
        self._playhead_s = max(float(playhead_s), 0.0)
        self._paused = bool(paused)
        if self.current_media is None:
            return {"ok": False}

        if seeked or self._playhead_s > self._scout_cursor_s + 1.0 or self._playhead_s + 22.0 < self._scout_cursor_s:
            self._scout_cursor_s = self._playhead_s
            self._first_ready_evt.clear()
            await self.router.on_seek(self.SOURCE_ID, self._playhead_s)

        await self.router.acquire_or_heartbeat(
            source_id=self.SOURCE_ID,
            kind=SourceKind.CINEMA_OR_MPV,
            label=f"Cinema: {self.current_media.title[:36]}",
            media_ref=self.current_media.canonical_media_key or self.current_media.session_id,
            has_subtitles=self.current_media.has_embedded_subs,
            playhead_s=self._playhead_s,
            playback_rate=playback_rate,
            paused=self._paused,
        )
        self.lookahead.update_clock(self.SOURCE_ID, self._playhead_s, paused=self._paused, playback_rate=playback_rate)
        self._wakeup.set()
        return {
            "ok": True,
            "buffered_ahead_s": round(max(self._scout_cursor_s - self._playhead_s, 0.0), 2),
            "badge": self.router.active_badge,
        }

    async def _scout_loop(self, info: CinemaMediaInfo) -> None:
        while self.current_media is info:
            try:
                # Stay +18s ahead of playhead without decoding the entire 2-hour movie at once (<2.2GB RAM!)
                dur_limit = info.duration_s if info.duration_s > 0 else 1e9
                if self._scout_cursor_s >= dur_limit - 0.15:
                    self._first_ready_evt.set()
                    await self.router.acquire_or_heartbeat(
                        source_id=self.SOURCE_ID,
                        kind=SourceKind.CINEMA_OR_MPV,
                        label=f"Cinema: {info.title[:36]}",
                        media_ref=info.canonical_media_key or info.session_id,
                        has_subtitles=info.has_embedded_subs,
                        playhead_s=self._playhead_s,
                        paused=self._paused,
                    )
                    await asyncio.sleep(0.5)
                    continue

                ahead = self._scout_cursor_s - self._playhead_s
                if ahead >= self.LOOKAHEAD_TARGET_S:
                    self._first_ready_evt.set()
                    await self.router.acquire_or_heartbeat(
                        source_id=self.SOURCE_ID,
                        kind=SourceKind.CINEMA_OR_MPV,
                        label=f"Cinema: {info.title[:36]}",
                        media_ref=info.canonical_media_key or info.session_id,
                        has_subtitles=info.has_embedded_subs,
                        playhead_s=self._playhead_s,
                        paused=self._paused,
                    )
                    self._wakeup.clear()
                    try:
                        await asyncio.wait_for(self._wakeup.wait(), timeout=0.45)
                    except asyncio.TimeoutError:
                        pass
                    continue

                win_start = self._scout_cursor_s
                win_dur = min(self.WINDOW_STEP_S, max(dur_limit - win_start, 0.5))
                # Overlap 0.35s so boundary words are never cut between scout windows
                decode_dur = min(win_dur + 0.35, max(dur_limit - win_start, 0.5))

                pcm_16k = await asyncio.to_thread(
                    decode_scout_audio_slice,
                    info.audio_source,
                    win_start,
                    decode_dur,
                    info.has_surround_center,
                )

                # Check if user seeked while ffmpeg was decoding
                if abs(self._scout_cursor_s - win_start) > 0.5:
                    continue

                self._scout_cursor_s = win_start + win_dur

                if info.cues:
                    win_cues = [
                        c for c in info.cues if c.pts_end > win_start and c.pts_start < (win_start + decode_dur)
                    ]
                    if win_cues:
                        emitted_segs = await self.lookahead.submit_cues_window(
                            source_id=self.SOURCE_ID,
                            source_kind=SourceKind.CINEMA_OR_MPV,
                            cues=win_cues,
                            window_pcm_16k=pcm_16k,
                            window_pts_offset_s=win_start,
                            stitch=False,
                            dispatch_locally=False,  # Cinema WebAudio schedules buffers sample-accurately on video clock!
                        )
                        if win_start < 1.0 and emitted_segs:
                            info.initial_segments.extend(emitted_segs)
                elif len(pcm_16k) >= 1600:
                    emitted_segs = await self.lookahead.submit_audio_window(
                        source_id=self.SOURCE_ID,
                        source_kind=SourceKind.CINEMA_OR_MPV,
                        pts_offset_s=win_start,
                        pcm_16k=pcm_16k,
                        dispatch_locally=False,
                        vod_mode=True,
                    )
                    if win_start < 1.0 and emitted_segs:
                        info.initial_segments.extend(emitted_segs)

                self._first_ready_evt.set()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[VibeDub CinemaScout] Error: {exc}", flush=True)
                self._first_ready_evt.set()
                await asyncio.sleep(0.3)

    def build_fmp4_remux_cmd(self, start_s: float = 0.0) -> list[str]:
        """
        Build live fragmented-MP4 remux command for `.mkv` / `5.1` surround streams (v5.0 F05 fix):
        - At `start_s <= 0.1` on H.264: zero-CPU `-c:v copy`.
        - On mid-movie seek (`start_s > 0.1`): uses hybrid fast+accurate seek (`-ss coarse` before `-i`,
          `-ss fine` after `-i` + `libx264 -preset ultrafast -tune zerolatency`) so `.mkv` seeks land
          within `±0.05s` instead of snapping `+2..8s` backward to the previous keyframe!
        - On `5.1 / 7.1` movies, keeps Surround/LFE at cinema depth while recessing ONLY Front Center (`0.16*FC`).
        """
        info = self.current_media
        if info is None:
            return []
        accurate_seek = start_s > 0.1
        coarse_ss = max(float(start_s) - 4.0, 0.0) if accurate_seek else 0.0
        fine_ss = (float(start_s) - coarse_ss) if accurate_seek else 0.0

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
        ]
        if accurate_seek and coarse_ss > 0.0:
            cmd += ["-ss", f"{coarse_ss:.3f}"]
        cmd += ["-i", info.media_source]
        if info.audio_source != info.media_source:
            if accurate_seek and coarse_ss > 0.0:
                cmd += ["-ss", f"{coarse_ss:.3f}"]
            cmd += ["-i", info.audio_source, "-map", "0:v:0", "-map", "1:a:0"]
        else:
            cmd += ["-map", "0:v:0", "-map", "0:a:0?"]

        if accurate_seek and fine_ss > 0.001:
            cmd += ["-ss", f"{fine_ss:.3f}"]

        if (not accurate_seek) and info.video_codec in ("h264", "avc1"):
            cmd += ["-c:v", "copy"]
        else:
            cmd += [
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
            ]

        if info.has_surround_center:
            cmd += [
                "-af",
                "pan=stereo|c0=0.85*FL+0.70*SL+0.50*LFE+0.16*FC|c1=0.85*FR+0.70*SR+0.50*LFE+0.16*FC",
            ]
        cmd += [
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "frag_keyframe+empty_moov+default_base_moof",
            "-f",
            "mp4",
            "pipe:1",
        ]
        return cmd
