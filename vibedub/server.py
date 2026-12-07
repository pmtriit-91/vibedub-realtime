# vibedub/server.py — Unified v5.0 DB-First VOD Zero-Delay & Pure 48kHz Studio FastAPI/WebSocket Coordinator
from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import os
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __release__, __version__
from .cinema_scout import CinemaScout
from .config import DubConfig, EMOTION_LABELS_VI, LATENCY_PRESETS
from .dub_cache import normalize_media_key, pack_binary_ws_frame
from .lookahead_engine import (
    LookaheadEngine,
    PriorityLevel,
    ScheduledDubSegment,
    SubCue,
    decode_media_bytes_to_16k,
    parse_vtt_or_srt,
    parse_youtube_json3,
)
from .mpv_ipc import MPVIPCBridge
from .pipeline import DubbedUtterance, RealtimeDubPipeline
from .source_router import SourceKind, SourceRouter
from .stream_sniffer import AppStreamSniffer
from .vad import UtteranceChunk
from .vod_extractor import extract_youtube_video_id, parse_m3u8_subtitle_tracks

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT_DIR / "web"
CONFIG_FILE = Path(os.environ.get("VIBEDUB_CONFIG_FILE") or (ROOT_DIR / ".vibedub_config.json"))


class ServerState:
    def __init__(self) -> None:
        self.config = DubConfig()
        if CONFIG_FILE.exists():
            try:
                self.config.migrate_from_disk(json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
                self.save_config()
            except Exception:
                pass
        self.pipeline = RealtimeDubPipeline(self.config)
        self.router = SourceRouter(heartbeat_timeout_s=2.6)
        self.lookahead = LookaheadEngine(self.pipeline, self.router)
        self.cinema = CinemaScout(self.lookahead, self.router)
        self.mpv = MPVIPCBridge(self.lookahead, self.router)
        self.sniffer = AppStreamSniffer(self.lookahead, self.router)

        self.ui_clients: set[WebSocket] = set()
        self.ui_binary_clients: set[WebSocket] = set()
        self.web_ext_clients: dict[str, WebSocket] = {}
        self.web_ext_binary_mode: dict[str, bool] = {}
        self._active_ingest_tasks: dict[str, asyncio.Task] = {}
        self._active_ingest_media_key: dict[str, str] = {}
        self._pending_caption_fetches: dict[str, tuple[str, str, asyncio.Future[Optional[str]]]] = {}
        self._browser_caption_cache: dict[str, tuple[str, str, str, float]] = {}
        self._caption_fetch_seq: int = 0
        self.audio_client: Optional[WebSocket] = None
        self.audio_client_v4: bool = False
        self.dubbing_active = False
        self.history: list[dict] = []
        self.warmup_task: Optional[asyncio.Task] = None

        # Wire SourceRouter, LookaheadEngine & Live Stream Chunk callbacks
        self.router.on_state_change(self._on_router_state_change)
        self.router.on_native_control(self._on_router_native_control)
        self.router.on_flush_source(self._on_router_flush)
        self.lookahead.on_segment_ready(self._on_lookahead_segment_ready)
        self.lookahead.on_segment_play(self._on_lookahead_segment_play)
        self.pipeline.set_stream_chunk_callback(self.on_dubbed_stream_chunk)

    @staticmethod
    def _pick_non_auto_lang(*vals: object) -> str:
        for v in vals:
            s = str(v or "").strip().lower().split("-")[0]
            if s and s != "auto":
                return s
        return "auto"

    def cache_browser_caption(self, media_key: str, raw_body: str, lang: str = "auto", url: str = "") -> None:
        if not media_key or not raw_body:
            return
        self._browser_caption_cache[media_key] = (raw_body, self._pick_non_auto_lang(lang), url or "", time.time())
        if len(self._browser_caption_cache) > 24:
            self._browser_caption_cache.pop(next(iter(self._browser_caption_cache)), None)

    def get_cached_browser_caption(self, media_key: str, max_age_s: float = 600.0) -> Optional[tuple[str, str, str]]:
        if not media_key:
            return None
        entry = self._browser_caption_cache.get(media_key)
        if not entry:
            return None
        raw_body, lang, url, ts = entry
        if (time.time() - ts) > max_age_s:
            self._browser_caption_cache.pop(media_key, None)
            return None
        return raw_body, lang, url

    def resolve_caption_fetch(self, req_id: str, body: Optional[str]) -> None:
        entry = self._pending_caption_fetches.get(req_id)
        if entry is not None:
            _sid, _mk, fut = entry
            if not fut.done():
                fut.set_result(body or None)

    def resolve_caption_fetch_for_media(self, source_id: str, media_key: str, body: str) -> None:
        if not media_key or not body:
            return
        for _rid, (p_sid, p_mk, fut) in list(self._pending_caption_fetches.items()):
            if p_sid == source_id and p_mk == media_key and not fut.done():
                fut.set_result(body)

    def cancel_caption_fetches_for_source(self, source_id: str) -> None:
        for _rid, (p_sid, _p_mk, fut) in list(self._pending_caption_fetches.items()):
            if p_sid == source_id and not fut.done():
                fut.set_result(None)

    async def request_browser_caption_fetch(
        self,
        source_id: str,
        url: str,
        media_key: str,
        source_lang: str = "auto",
        timeout_s: float = 5.0,
    ) -> Optional[str]:
        """
        Backend-to-Browser Relay Fallback:
        First checks authenticated browser caption cache (`subtitle_payload`), otherwise asks the
        connected Chrome extension tab (`source_id`) over `/ws/web-lookahead` to fetch `url` via
        in-page `origFetch(url, { credentials: "include" })` (real Chrome cookies + TLS -> zero 429!).
        """
        cached = self.get_cached_browser_caption(media_key)
        if cached and cached[0]:
            return cached[0]
        ws = self.web_ext_clients.get(source_id)
        if ws is None or (not url and not media_key):
            return None
        self._caption_fetch_seq += 1
        req_id = f"cap_{self._caption_fetch_seq}_{int(time.time() * 1000)}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Optional[str]] = loop.create_future()
        self._pending_caption_fetches[req_id] = (source_id, media_key, fut)
        try:
            await ws.send_text(
                json.dumps(
                    {
                        "type": "fetch_caption_url",
                        "req_id": req_id,
                        "url": url,
                        "media_key": media_key,
                        "source_lang": source_lang,
                    },
                    ensure_ascii=False,
                )
            )
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            return None
        except Exception:
            return None
        finally:
            self._pending_caption_fetches.pop(req_id, None)

    def save_config(self) -> None:
        try:
            CONFIG_FILE.write_text(json.dumps(self.config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    async def broadcast_ui(self, payload: dict) -> None:
        dead: list[WebSocket] = []
        msg = json.dumps(payload, ensure_ascii=False)
        for ws in list(self.ui_clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ui_clients.discard(ws)
            self.ui_binary_clients.discard(ws)

    async def broadcast_ui_segment(self, seg: ScheduledDubSegment) -> None:
        """Send Binary `[4-byte len][JSON][FLAC]` frame to binary UI clients & JSON fallback to legacy clients."""
        dead: list[WebSocket] = []
        bin_frame: Optional[bytes] = None
        json_msg: Optional[str] = None
        for ws in list(self.ui_clients):
            try:
                if ws in self.ui_binary_clients:
                    if bin_frame is None:
                        bin_frame = pack_binary_ws_frame(
                            seg.to_wire_dict(include_audio_b64=False),
                            seg.binary_audio_payload(),
                        )
                    await ws.send_bytes(bin_frame)
                else:
                    if json_msg is None:
                        json_msg = json.dumps(seg.to_wire_dict(include_audio_b64=True), ensure_ascii=False)
                    await ws.send_text(json_msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ui_clients.discard(ws)
            self.ui_binary_clients.discard(ws)

    async def send_native_control(self, payload: dict) -> None:
        if self.audio_client is not None and self.audio_client_v4:
            try:
                await self.audio_client.send_text(json.dumps(payload, ensure_ascii=False))
            except Exception:
                pass

    async def _on_router_state_change(self, snap: dict) -> None:
        await self.broadcast_ui(snap)
        # Notify connected web extension tabs of active source status
        msg = json.dumps(snap, ensure_ascii=False)
        for sid, ws in list(self.web_ext_clients.items()):
            try:
                await ws.send_text(msg)
            except Exception:
                self.web_ext_clients.pop(sid, None)

    async def _on_router_native_control(self, ctrl: dict) -> None:
        await self.send_native_control(ctrl)

    async def _on_router_flush(self, source_id: str, reason: str, new_pts_s: float, play_epoch: int) -> None:
        flush_msg = {
            "type": "flush_audio",
            "source_id": source_id,
            "reason": reason,
            "playhead_s": round(new_pts_s, 3),
            "play_epoch": play_epoch,
        }
        await self.send_native_control(flush_msg)
        await self.broadcast_ui(flush_msg)
        ext_ws = self.web_ext_clients.get(source_id)
        if ext_ws is not None:
            try:
                await ext_ws.send_text(json.dumps(flush_msg, ensure_ascii=False))
            except Exception:
                pass

    async def _on_lookahead_segment_ready(self, seg: ScheduledDubSegment) -> None:
        """
        Pre-ship ready `ScheduledDubSegment` buffers (Binary FLAC WS when negotiated, or JSON wav_b64 legacy)
        to Browser Extension or Built-in Cinema Player for sample-accurate 0.0ms WebAudio playback!
        """
        if seg.source_kind == SourceKind.WEB_EXTENSION:
            ws = self.web_ext_clients.get(seg.source_id)
            if ws is not None:
                try:
                    if self.web_ext_binary_mode.get(seg.source_id, False):
                        frame = pack_binary_ws_frame(
                            seg.to_wire_dict(include_audio_b64=False),
                            seg.binary_audio_payload(),
                        )
                        await ws.send_bytes(frame)
                    else:
                        await ws.send_text(json.dumps(seg.to_wire_dict(include_audio_b64=True), ensure_ascii=False))
                except Exception:
                    pass
            await self._record_subtitle_ui_only(seg.utterance, mode_tag="Web 0.0s")
        elif seg.source_id == CinemaScout.SOURCE_ID:
            await self.broadcast_ui_segment(seg)
            await self._record_subtitle_ui_only(seg.utterance, mode_tag="Cinema 0.0s")

    async def _on_lookahead_segment_play(self, seg: ScheduledDubSegment, actual_pts_s: float) -> None:
        """
        Exact PTS playback callback for Native-Audio Lookahead sources (`mpv_ipc` & `app_hls_sync`):
        - Triggers dynamic speech-gated MPV vocal filter (`F16`) ONLY for spoken dialogue.
        - Skips audio emission on `MUSIC_PASSTHROUGH` / `NATIVE_VI_PASSTHROUGH` (keeps original singer/audio!).
        """
        if not self.router.can_emit(seg.source_id, seg.play_epoch):
            return
        if seg.is_music_passthrough or seg.is_native_vi_passthrough or not seg.wav_bytes:
            await self._record_subtitle_ui_only(seg.utterance, mode_tag="Passthrough")
            return
        if seg.source_id == MPVIPCBridge.SOURCE_ID:
            await self.mpv.pulse_vocal_cut(seg.duration_s)
        await self.on_dubbed_utterance(seg.utterance, source_id=seg.source_id)

    async def _record_subtitle_ui_only(self, utt: DubbedUtterance, mode_tag: str = "") -> None:
        meta = utt.to_meta_dict()
        if mode_tag:
            meta["mode_tag"] = mode_tag
        self.history.append(meta)
        if len(self.history) > 80:
            self.history = self.history[-80:]
        await self.broadcast_ui(meta)
        await self.broadcast_cast()

    def cast_payload(self) -> dict:
        return {
            "type": "cast",
            "characters": self.pipeline.speakers.list_characters(),
            "relationships": self.pipeline.translator.relationships.list_relationships(),
        }

    async def broadcast_cast(self) -> None:
        await self.broadcast_ui(self.cast_payload())

    async def on_dubbed_stream_chunk(self, meta: dict, wav_bytes: bytes, is_first: bool) -> bool:
        if not self.router.is_live_tap_allowed():
            return False
        if self.audio_client is not None and self.audio_client_v4:
            try:
                await self.audio_client.send_text(json.dumps(meta, ensure_ascii=False))
                await self.audio_client.send_bytes(wav_bytes)
                return True
            except Exception:
                return False
        return False

    async def on_dubbed_utterance(self, utt: DubbedUtterance, source_id: str = "live_tap") -> None:
        # Gate Live Tap emissions if a higher-priority Zero-Delay source took exclusive control mid-synthesis!
        if source_id == "live_tap" and not self.router.is_live_tap_allowed():
            return

        meta = utt.to_meta_dict()
        self.history.append(meta)
        if len(self.history) > 80:
            self.history = self.history[-80:]

        # 1. Send metadata + raw WAV bytes to native Swift audio player (skip if already streamed chunk-by-chunk!)
        if self.audio_client is not None and not utt.streamed_to_native:
            try:
                await self.audio_client.send_text(json.dumps(meta, ensure_ascii=False))
                await self.audio_client.send_bytes(utt.wav_bytes)
            except Exception:
                pass

        # 2. Send subtitle event to Web UI (plus audio base64 only if browser-mode fallback)
        ui_meta = dict(meta)
        if self.audio_client is None:
            ui_meta["wav_b64"] = base64.b64encode(utt.wav_bytes).decode("ascii")
        await self.broadcast_ui(ui_meta)
        await self.broadcast_cast()


state = ServerState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.router.start_watchdog(interval_s=0.10)
    state.lookahead.start_scheduler()

    async def _run_warmup():
        try:
            async def _status(msg: str):
                await state.broadcast_ui({"type": "loading", "ready": False, "message": msg})

            state.pipeline.set_cast_callback(state.broadcast_cast)
            info = await state.pipeline.warmup(status_cb=_status)
            await state.broadcast_ui({
                "type": "loading",
                "ready": True,
                "message": "Sẵn sàng lồng tiếng Zero-Delay v5.0 (DB-First VOD · 48kHz Studio · CIT Bridge)!",
                "warmup": info,
                "voices": state.pipeline.tts.list_voices(state.config.tts_engine),
                "router": state.router.snapshot(),
            })
        except Exception as e:
            await state.broadcast_ui({"type": "error", "message": f"Lỗi nạp AI: {e}"})

    state.warmup_task = asyncio.create_task(_run_warmup())
    yield
    if state.warmup_task and not state.warmup_task.done():
        state.warmup_task.cancel()
    for tsk in list(state._active_ingest_tasks.values()):
        if not tsk.done():
            tsk.cancel()
    state._active_ingest_tasks.clear()
    await state.cinema.stop()
    state.cinema.cleanup_temp_files()
    await state.mpv.stop()
    await state.sniffer.close()
    await state.lookahead.stop_scheduler()
    state.lookahead.dub_cache.close()
    await state.router.stop_watchdog()
    await state.pipeline.close()


app = FastAPI(title="VibeDub v5.0 DB-First VOD Zero-Delay & 48kHz Studio Server", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "app": "vibedub",
        "version": __version__,
        "release": __release__,
        "ready": state.pipeline.is_ready,
        "stage": state.pipeline.loading_stage,
        "dubbing_active": state.dubbing_active,
        "native_audio_connected": state.audio_client is not None,
        "active_badge": state.router.active_badge,
        "router": state.router.snapshot(),
        "lookahead": state.lookahead.stats(),
    }


@app.get("/api/status")
async def status():
    voicestudio = await state.pipeline.tts.check_voicestudio(state.config.voicestudio_url)
    ollama_models = await state.pipeline.translator.list_ollama_models()
    return {
        "version": __version__,
        "release": __release__,
        "ready": state.pipeline.is_ready,
        "stage": state.pipeline.loading_stage,
        "dubbing_active": state.dubbing_active,
        "native_audio_connected": state.audio_client is not None,
        "active_badge": state.router.active_badge,
        "router": state.router.snapshot(),
        "lookahead": state.lookahead.stats(),
        "cinema": state.cinema.current_media.to_dict() if state.cinema.current_media else None,
        "sniffer_active": state.sniffer.is_active,
        "config": state.config.to_dict(),
        "voices": state.pipeline.tts.list_voices(state.config.tts_engine),
        "voicestudio": voicestudio,
        "ollama_models": ollama_models,
        "emotions": EMOTION_LABELS_VI,
        "latency_presets": LATENCY_PRESETS,
        "cast": state.pipeline.speakers.list_characters(),
        "relationships": state.pipeline.translator.relationships.list_relationships(),
        "history": state.history[-30:],
    }


@app.get("/api/router")
async def get_router_state():
    return {"ok": True, "router": state.router.snapshot()}


@app.get("/api/vod/status")
async def get_vod_status(media_key: str = ""):
    mk = media_key.strip() or state.lookahead._active_pinned_media
    media_rec = state.lookahead.dub_cache.get_vod_media(mk) if mk else None
    cast_recs = state.lookahead.dub_cache.get_vod_cast(mk) if mk else []
    segs = state.lookahead.dub_cache.get_vod_segments(mk, include_audio=False) if mk else []
    by_state: dict[str, int] = {}
    for s in segs:
        by_state[s.state] = by_state.get(s.state, 0) + 1
    return {
        "ok": True,
        "version": __version__,
        "release": __release__,
        "media_key": mk,
        "media": {
            "title": media_rec.title,
            "duration_s": media_rec.duration_s,
            "source_lang": media_rec.source_lang,
            "timeline_source": media_rec.timeline_source,
            "genre_profile": media_rec.genre_profile,
            "context_hash": media_rec.context_hash,
            "is_native_vi": media_rec.is_native_vi,
        }
        if media_rec
        else None,
        "cast_count": len(cast_recs),
        "segments_total": len(segs),
        "segments_by_state": by_state,
        "cit_bridge": {
            "custom_voices": list(state.pipeline.tts._cit_custom_voice_names),
            "pronunciation_entries": state.pipeline.tts.pronunciation.entry_count(),
        },
        "lookahead": state.lookahead.stats(),
    }


@app.post("/api/config")
async def update_config(patch: dict):
    cfg = state.pipeline.apply_config(patch)
    state.save_config()
    voices = state.pipeline.tts.list_voices(cfg.tts_engine)
    await state.broadcast_ui({"type": "config", "config": cfg.to_dict(), "voices": voices})
    await state.broadcast_cast()
    if state.audio_client is not None:
        try:
            await state.audio_client.send_text(json.dumps({"type": "config", "config": cfg.to_dict()}))
        except Exception:
            pass
    return {"ok": True, "config": cfg.to_dict(), "voices": voices}


@app.get("/api/cast")
async def get_cast():
    return {
        "ok": True,
        "characters": state.pipeline.speakers.list_characters(),
        "relationships": state.pipeline.translator.relationships.list_relationships(),
        "voices": state.pipeline.tts.list_voices(state.config.tts_engine),
    }


@app.post("/api/cast/update")
async def update_cast_character(body: dict):
    speaker_id = str(body.get("speaker_id") or "").strip()
    if not speaker_id:
        return JSONResponse({"ok": False, "error": "Thiếu speaker_id"}, status_code=400)

    prev_char = state.pipeline.speakers.get_character(speaker_id)
    prev_gender = prev_char.gender if prev_char is not None else None

    avail = state.pipeline.tts.list_voice_ids(state.config.tts_engine)
    updated = state.pipeline.speakers.update_character(
        speaker_id=speaker_id,
        name=body.get("name"),
        gender=body.get("gender"),
        voice_id=body.get("voice_id"),
        pronoun_self=body.get("pronoun_self"),
        pronoun_addr=body.get("pronoun_addr"),
        locked=body.get("locked"),
        tts_engine=state.config.tts_engine,
        available_voices=avail,
    )
    if updated is None:
        return JSONResponse({"ok": False, "error": f"Không tìm thấy nhân vật {speaker_id}"}, status_code=404)

    if updated.get("name"):
        state.pipeline.translator.register_character_names([str(updated["name"])])

    if prev_gender is not None and updated.get("gender") != prev_gender:
        state.pipeline.translator.relationships.clear_auto_for_speaker(speaker_id)

    p_self = updated.get("pronoun_self") or ""
    p_addr = updated.get("pronoun_addr") or ""
    if p_self and p_addr:
        state.pipeline.translator.relationships.apply_user_pin(speaker_id, p_self, p_addr)
    elif "pronoun_self" in body or "pronoun_addr" in body:
        state.pipeline.translator.relationships.clear_user_pin(speaker_id)

    await state.broadcast_cast()
    return {
        "ok": True,
        "character": updated,
        "characters": state.pipeline.speakers.list_characters(),
        "relationships": state.pipeline.translator.relationships.list_relationships(),
    }


@app.post("/api/cast/merge")
async def merge_cast_characters(body: dict):
    source_id = str(body.get("source_id") or "").strip()
    target_id = str(body.get("target_id") or "").strip()
    if not source_id or not target_id or source_id == target_id:
        return JSONResponse({"ok": False, "error": "Cần chọn 2 nhân vật khác nhau để gộp"}, status_code=400)

    merged = state.pipeline.speakers.merge_characters(source_id, target_id)
    if merged is None:
        return JSONResponse({"ok": False, "error": "Không tìm thấy nhân vật để gộp"}, status_code=404)

    state.pipeline.translator.relationships.merge_speaker(source_id, target_id)
    await state.broadcast_cast()
    return {"ok": True, "character": merged, "characters": state.pipeline.speakers.list_characters()}


@app.post("/api/cast/reset")
async def reset_cast():
    state.pipeline.reset_cast()
    await state.broadcast_cast()
    return {"ok": True, "characters": []}


@app.post("/api/session/start")
async def start_session():
    if not state.pipeline.is_ready:
        return JSONResponse({"ok": False, "error": "Mô hình AI đang nạp, chờ vài giây..."}, status_code=503)
    state.dubbing_active = True
    await state.router.acquire_or_heartbeat("live_tap", SourceKind.LIVE_TAP, label="CoreAudio Live Tap")
    await state.pipeline.start(on_result=state.on_dubbed_utterance, on_cast_change=state.broadcast_cast)
    await state.broadcast_ui({"type": "session", "active": True, "badge": state.router.active_badge})
    return {"ok": True, "active": True, "badge": state.router.active_badge}


@app.post("/api/session/stop")
async def stop_session():
    state.dubbing_active = False
    await state.pipeline.stop()
    await state.router.release("live_tap")
    await state.broadcast_ui({"type": "session", "active": False, "badge": state.router.active_badge})
    return {"ok": True, "active": False, "badge": state.router.active_badge}


@app.post("/api/history/clear")
async def clear_history():
    state.history.clear()
    state.pipeline.translator.clear_history(clear_relationships=False)
    await state.broadcast_ui({"type": "history_cleared"})
    return {"ok": True}


# ---------------------------------------------------------------------------
# Phase 3: Built-in Zero-Delay Cinema Player & IINA/MPV Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/cinema/open-path")
async def cinema_open_path(body: dict):
    if not state.pipeline.is_ready:
        return JSONResponse({"ok": False, "error": "Mô hình AI đang nạp, chờ vài giây..."}, status_code=503)
    file_path = str(body.get("path") or "").strip()
    if not file_path:
        return JSONResponse({"ok": False, "error": "Thiếu đường dẫn file phim"}, status_code=400)
    try:
        info = await state.cinema.load_local_file(file_path, title=body.get("title"))
        return {"ok": True, "media": info.to_dict(), "router": state.router.snapshot()}
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/cinema/upload")
async def cinema_upload(file: UploadFile = File(...)):
    if not state.pipeline.is_ready:
        return JSONResponse({"ok": False, "error": "Mô hình AI đang nạp, chờ vài giây..."}, status_code=503)
    raw = await file.read()
    try:
        info = await state.cinema.load_uploaded_bytes(file.filename or "movie.mp4", raw)
        return {"ok": True, "media": info.to_dict(), "router": state.router.snapshot()}
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/cinema/open-url")
async def cinema_open_url(body: dict):
    if not state.pipeline.is_ready:
        return JSONResponse({"ok": False, "error": "Mô hình AI đang nạp, chờ vài giây..."}, status_code=503)
    url = str(body.get("url") or "").strip()
    if not url:
        return JSONResponse({"ok": False, "error": "Thiếu URL video"}, status_code=400)
    try:
        info = await state.cinema.load_url(url)
        return {"ok": True, "media": info.to_dict(), "router": state.router.snapshot()}
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/cinema/sync")
async def cinema_sync(body: dict):
    res = await state.cinema.sync_playback(
        playhead_s=float(body.get("playhead_s") or 0.0),
        paused=bool(body.get("paused", False)),
        playback_rate=float(body.get("playback_rate") or 1.0),
        seeked=bool(body.get("seeked", False)),
    )
    return res


@app.post("/api/cinema/stop")
async def cinema_stop():
    await state.cinema.stop()
    return {"ok": True, "router": state.router.snapshot()}


@app.get("/api/cinema/stream")
async def cinema_stream(request: Request, session_id: str = "", start: float = 0.0):
    info = state.cinema.current_media
    if info is None or (session_id and info.session_id != session_id):
        return JSONResponse({"ok": False, "error": "Chưa mở video trong Cinema Player"}, status_code=404)

    # 1. Live fragmented-MP4 remux for `.mkv`, `5.1/7.1` Center-Split surround, or HLS/DASH URLs
    if info.needs_fmp4_remux or not info.is_local_file:
        if not info.needs_fmp4_remux and not info.is_local_file:
            # Redirect or stream direct MP4 URL cleanly
            from fastapi.responses import RedirectResponse
            return RedirectResponse(info.media_source)

        cmd = state.cinema.build_fmp4_remux_cmd(start_s=max(float(start), 0.0))

        async def _stream_fmp4():
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                assert proc.stdout is not None
                while True:
                    chunk = await proc.stdout.read(65536)
                    if not chunk:
                        break
                    yield chunk
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()

        return StreamingResponse(_stream_fmp4(), media_type="video/mp4")

    # 2. Byte-range HTTP 206 Partial Content for local `.mp4` / `.webm` / `.mov` -> 0ms native seeking!
    file_path = Path(info.media_source)
    if not file_path.exists():
        return JSONResponse({"ok": False, "error": "File không tồn tại"}, status_code=404)

    file_size = file_path.stat().st_size
    mime, _ = mimetypes.guess_type(str(file_path))
    content_type = mime or "video/mp4"
    range_header = request.headers.get("range")

    if not range_header:
        return FileResponse(file_path, media_type=content_type, headers={"Accept-Ranges": "bytes"})

    try:
        unit, rng = range_header.strip().split("=", 1)
        if unit != "bytes":
            raise ValueError("Invalid unit")
        start_str, end_str = rng.split("-", 1)
        byte_start = int(start_str) if start_str else 0
        byte_end = int(end_str) if end_str else min(byte_start + 4 * 1024 * 1024 - 1, file_size - 1)
        byte_start = max(0, min(byte_start, file_size - 1))
        byte_end = max(byte_start, min(byte_end, file_size - 1))
    except Exception:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})

    length = byte_end - byte_start + 1

    def _iter_range():
        with open(file_path, "rb") as f:
            f.seek(byte_start)
            rem = length
            while rem > 0:
                buf = f.read(min(65536, rem))
                if not buf:
                    break
                rem -= len(buf)
                yield buf

    return StreamingResponse(
        _iter_range(),
        status_code=206,
        media_type=content_type,
        headers={
            "Content-Range": f"bytes {byte_start}-{byte_end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(length),
        },
    )


@app.post("/api/mpv/sync")
async def mpv_sync(body: dict):
    sock_path = str(body.get("socket_path") or "").strip()
    if sock_path and os.path.exists(sock_path) and (state.mpv._ipc_task is None or state.mpv._ipc_task.done()):
        await state.mpv.attach_socket(sock_path)
    res = await state.mpv.handle_state_update(
        path=body.get("path"),
        time_pos=body.get("time_pos"),
        paused=body.get("paused"),
        speed=body.get("speed"),
        event=str(body.get("event") or "tick"),
    )
    return res


# ---------------------------------------------------------------------------
# Phase 4: Closed-App (`Phim 4K.app`, `MuMuPlayer`) HLS Stream Sniffer Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/app-stream/attach")
async def app_stream_attach(body: dict):
    url = str(body.get("url") or "").strip()
    label = str(body.get("label") or "App Stream (.m3u8)")
    return await state.sniffer.attach_playlist(url, label=label)


@app.post("/api/app-stream/stop")
async def app_stream_stop():
    await state.sniffer.stop()
    return {"ok": True, "router": state.router.snapshot()}


@app.post("/api/app-stream/proxy")
async def app_stream_proxy(body: dict):
    enable = bool(body.get("enable", True))
    port = int(body.get("port") or 18766)
    if enable:
        bound_port = await state.sniffer.start_proxy(port=port)
        return {"ok": True, "enabled": True, "proxy": f"http://127.0.0.1:{bound_port}"}
    await state.sniffer.stop_proxy()
    return {"ok": True, "enabled": False}


# ---------------------------------------------------------------------------
# Voice Test & Clip Dubbing Endpoints (v1-v3 Compatible)
# ---------------------------------------------------------------------------

@app.post("/api/test-voice")
async def test_voice(body: dict):
    """Synthesize a quick sample line with current voice & emotion settings and return WAV."""
    if not state.pipeline.is_ready:
        return JSONResponse({"ok": False, "error": "Đang nạp mô hình..."}, status_code=503)
    text = body.get("text") or "Đừng sợ, có anh ở đây rồi, không ai có thể làm hại em được đâu!"
    emotion = body.get("emotion") or "tender"
    gender = body.get("gender") or "male"
    pinned_voice = body.get("voice_id") or None
    from .audio_analysis import AcousticProfile

    fake_acoustic = AcousticProfile(
        duration_s=3.0, rms_db=-20.0, peak_db=-5.0, dynamic_range_db=10.0,
        f0_median_hz=120.0 if gender == "male" else 220.0, f0_std_hz=20.0,
        voiced_ratio=0.8, speech_rate_wps=3.5, gender=gender,
        acoustic_emotion=emotion, energy_norm=0.6,
    )
    res = await state.pipeline.tts.synthesize(
        vi_text=text,
        emotion=emotion,
        inline_cue="[cười]" if emotion == "happy" else ("[thở dài]" if emotion == "sad" else ""),
        acoustic=fake_acoustic,
        engine=state.config.tts_engine,
        voice_mode=body.get("voice_mode") or state.config.voice_mode,
        emotion_intensity=float(body.get("emotion_intensity", state.config.emotion_intensity)),
        target_speed=float(state.config.speech_speed_base),
        volume_scale=float(state.config.dub_volume),
        voicestudio_url=state.config.voicestudio_url,
        pinned_voice=pinned_voice,
        nano_steps=state.config.tts_nano_steps,
        turbo_temperature=state.config.tts_turbo_temperature,
        allow_d3_download=state.config.tts_blaze_d3_opt_in,
    )
    try:
        res.voice_used.encode("latin-1")
        safe_voice_hdr = res.voice_used
    except UnicodeEncodeError:
        import unicodedata

        safe_voice_hdr = (
            unicodedata.normalize("NFKD", res.voice_used.replace("Đ", "D").replace("đ", "d"))
            .encode("ascii", "ignore")
            .decode("ascii")
        )
    return Response(
        content=res.wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Voice-Used": safe_voice_hdr,
            "X-Latency-Ms": str(int(res.latency_s * 1000)),
        },
    )


@app.post("/api/dub-clip")
async def dub_clip(file: UploadFile = File(...)):
    """Upload a short video/audio clip (EN/ZH/JA/RU) to test full end-to-end dubbing instantly."""
    if not state.pipeline.is_ready:
        return JSONResponse({"ok": False, "error": "Đang nạp mô hình..."}, status_code=503)
    raw = await file.read()
    with tempfile.NamedTemporaryFile(suffix=Path(file.filename or "clip.wav").suffix, delete=False) as tf:
        tf.write(raw)
        in_path = tf.name
    try:
        import io

        def _decode_clip(path: str) -> np.ndarray:
            proc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path, "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
                capture_output=True,
                check=True,
                timeout=15.0,
            )
            arr, _ = sf.read(io.BytesIO(proc.stdout), dtype="float32")
            return np.asarray(arr, dtype=np.float32)

        audio = await asyncio.to_thread(_decode_clip, in_path)
    finally:
        try:
            os.unlink(in_path)
        except OSError:
            pass

    from .vad import StreamingVADSegmenter

    audio_f32 = np.asarray(audio, dtype=np.float32)
    if len(audio_f32) > int(16000 * 6.5):
        clip_vad = StreamingVADSegmenter(
            threshold=state.config.vad_threshold,
            min_silence_ms=state.config.min_silence_ms,
            min_utterance_s=state.config.min_utterance_s,
            max_utterance_s=state.config.max_utterance_s,
        )
        chunks = clip_vad.feed(audio_f32)
        tail_ch = clip_vad.flush()
        if tail_ch is not None:
            chunks.append(tail_ch)
        if not chunks:
            chunks = [UtteranceChunk(audio=audio_f32[: int(16000 * 15)], duration_s=min(len(audio_f32) / 16000.0, 15.0))]
    else:
        chunks = [UtteranceChunk(audio=audio_f32, duration_s=len(audio_f32) / 16000.0)]

    all_utts: list[DubbedUtterance] = []
    for ch in chunks[:20]:
        utts = await state.pipeline.process_utterance_multi(ch, backlog=0)
        all_utts.extend(utts)

    if not all_utts:
        return JSONResponse({"ok": False, "error": "Không phát hiện lời thoại rõ ràng trong đoạn âm thanh."}, status_code=422)
    for u in all_utts:
        await state.on_dubbed_utterance(u, source_id="dub_clip")
    last_utt = all_utts[-1]
    meta = last_utt.to_meta_dict()
    meta["wav_b64"] = base64.b64encode(last_utt.wav_bytes).decode("ascii")
    meta["utterances_count"] = len(all_utts)
    return {"ok": True, "result": meta}


# ---------------------------------------------------------------------------
# Phase 2: Manifest V3 Browser Extension Zero-Delay WebSocket (`/ws/web-lookahead`)
# ---------------------------------------------------------------------------

@app.websocket("/ws/web-lookahead")
async def ws_web_lookahead(ws: WebSocket):
    """
    Bidirectional Zero-Delay WebSocket for `VibeDub Web Zero-Delay` MV3 Browser Extension:
    - Receives future subtitle cues (`vtt` / `json3` / `cues`) + MSE `SourceBuffer` future audio/media chunks (`+10..25s`).
    - Registers exclusive `SourceKind.WEB_EXTENSION` (Priority 2) in `SourceRouter`, automatically muting duplicate CoreAudio Tap!
    - Streams back `ScheduledDubSegment` items (`pts_start`, `pts_end`, `wav_b64`) for sample-accurate WebAudio playback.
    """
    await ws.accept()
    bound_source_id: Optional[str] = None
    pending_binary_header: Optional[dict] = None

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("bytes") is not None and pending_binary_header is not None:
                hdr = pending_binary_header
                pending_binary_header = None
                sid = str(hdr.get("source_id") or bound_source_id or "web_tab_default")
                bound_source_id = sid
                state.web_ext_clients[sid] = ws
                pts_off = float(hdr.get("pts_offset_s") or 0.0)
                fmt = str(hdr.get("format") or "media_bytes")
                raw_bytes = msg["bytes"]

                dec = await state.router.acquire_or_heartbeat(
                    source_id=sid,
                    kind=SourceKind.WEB_EXTENSION,
                    label=str(hdr.get("label") or "Web Zero-Delay"),
                    browser_pid=hdr.get("browser_pid"),
                    media_ref=str(hdr.get("media_url") or ""),
                    playhead_s=hdr.get("playhead_s"),
                    playback_rate=hdr.get("playback_rate"),
                    paused=hdr.get("paused"),
                )
                if not dec.granted or not state.pipeline.is_ready:
                    continue

                if fmt == "f32le_16k":
                    pcm_16k = np.frombuffer(raw_bytes, dtype=np.float32).copy()
                else:
                    pcm_16k = await asyncio.to_thread(decode_media_bytes_to_16k, raw_bytes)

                if len(pcm_16k) >= 1600:
                    state.lookahead.store_speaker_audio(sid, pts_off, pcm_16k)
                    if not bool(hdr.get("diarize_only", False)):
                        state.lookahead.submit_audio_window(
                            source_id=sid,
                            source_kind=SourceKind.WEB_EXTENSION,
                            pts_offset_s=pts_off,
                            pcm_16k=pcm_16k,
                            source_lang=hdr.get("source_lang"),
                            dispatch_locally=False,
                            contiguous_stream=True,
                        )
                continue

            if msg.get("text") is None:
                continue

            data = json.loads(msg["text"])
            mtype = data.get("type")
            sid = str(data.get("source_id") or bound_source_id or "web_tab_default")
            bound_source_id = sid
            state.web_ext_clients[sid] = ws

            if mtype in ("hello", "heartbeat", "sync"):
                if mtype == "hello" and "binary_audio" in data:
                    state.web_ext_binary_mode[sid] = bool(data.get("binary_audio"))
                dec = await state.router.acquire_or_heartbeat(
                    source_id=sid,
                    kind=SourceKind.WEB_EXTENSION,
                    label=str(data.get("label") or "Trình duyệt Web"),
                    browser_pid=data.get("browser_pid"),
                    media_ref=str(data.get("media_url") or ""),
                    has_subtitles=bool(data.get("has_subtitles", False)),
                    playhead_s=data.get("playhead_s"),
                    playback_rate=data.get("playback_rate"),
                    paused=data.get("paused"),
                    takeover=bool(data.get("takeover", mtype == "hello")),
                )
                if data.get("playhead_s") is not None:
                    ph_now = float(data["playhead_s"])
                    state.lookahead.update_clock(
                        sid,
                        ph_now,
                        paused=bool(data.get("paused", False)),
                        playback_rate=float(data.get("playback_rate") or 1.0),
                    )
                    if dec.granted and state.pipeline.is_ready and mtype in ("heartbeat", "sync"):
                        await state.lookahead.dispatch_vod_window_from_db(
                            sid, SourceKind.WEB_EXTENSION, ph_now, dispatch_locally=False
                        )
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "lease_ack",
                            "granted": dec.granted,
                            "badge": dec.active_badge,
                            "play_epoch": dec.play_epoch,
                            "ready": state.pipeline.is_ready,
                            "binary_audio": state.web_ext_binary_mode.get(sid, False),
                            "config": state.config.to_dict(),
                        },
                        ensure_ascii=False,
                    )
                )

            elif mtype == "ad_state":
                is_ad = bool(data.get("is_ad", False))
                state.lookahead.set_ad_state(sid, is_ad)
                await ws.send_text(json.dumps({"type": "ad_state_ack", "is_ad": is_ad}))

            elif mtype == "active_media_info":
                # F01: Active YouTube/Bilibili/VK extractor triggered even when CC is OFF!
                media_url = str(data.get("media_url") or data.get("video_id") or "")
                playhead_s = float(data.get("playhead_s") or 0.0)
                vid_in = extract_youtube_video_id(media_url)
                mk_in = f"yt:{vid_in}" if vid_in else ""
                dec = await state.router.acquire_or_heartbeat(
                    source_id=sid,
                    kind=SourceKind.WEB_EXTENSION,
                    label=str(data.get("label") or data.get("title") or "Web Zero-Delay"),
                    browser_pid=data.get("browser_pid"),
                    media_ref=media_url,
                    has_subtitles=True,
                    playhead_s=playhead_s,
                    paused=bool(data.get("paused", False)),
                )
                if dec.granted and state.pipeline.is_ready and vid_in:
                    pref_lang = str(state.config.source_lang or "auto").lower().split("-")[0]
                    if bool(data.get("is_native_vi", False)) and pref_lang in ("", "auto", "vi"):
                        prev_task = state._active_ingest_tasks.pop(sid, None)
                        state._active_ingest_media_key.pop(sid, None)
                        if prev_task and not prev_task.done():
                            prev_task.cancel()
                        state.lookahead.prepass_media_context(
                            media_key=mk_in,
                            texts=[str(data.get("title") or "")] if data.get("title") else [],
                            canonical_url=f"https://www.youtube.com/watch?v={vid_in}",
                            title=str(data.get("title") or ""),
                            duration_s=float(data.get("duration_s") or 0.0),
                            source_lang="vi",
                            timeline_source="browser_native_vi",
                            is_native_vi=True,
                        )
                        await ws.send_text(
                            json.dumps(
                                {
                                    "type": "active_ingest_status",
                                    "ok": True,
                                    "media_key": mk_in,
                                    "title": str(data.get("title") or ""),
                                    "native_vi_passthrough": True,
                                    "caption_http_status": 0,
                                    "timeline_source": "browser_native_vi",
                                    "total_cues": 0,
                                    "first_cue_pts_s": None,
                                },
                                ensure_ascii=False,
                            )
                        )
                        continue

                    prev_task = state._active_ingest_tasks.get(sid)
                    prev_mk = state._active_ingest_media_key.get(sid, "")
                    if prev_task and not prev_task.done():
                        if prev_mk == mk_in:
                            # Same video is already ingesting (e.g. Play clicked right after page-load auto-probe) -> keep running!
                            continue
                        prev_task.cancel()

                    # Fast DB-First replay if this exact YouTube video is already persisted in SQLite `vod_segments`!
                    existing_vod = state.lookahead.dub_cache.get_vod_segments(mk_in, include_audio=False)
                    if existing_vod:
                        disp_db = await state.lookahead.dispatch_vod_window_from_db(
                            sid, SourceKind.WEB_EXTENSION, playhead_s, dispatch_locally=False
                        )
                        first_pts = next((r.start_s for r in existing_vod if r.state != "MUSIC_PASSTHROUGH"), existing_vod[0].start_s)
                        await ws.send_text(
                            json.dumps(
                                {
                                    "type": "active_ingest_status",
                                    "ok": True,
                                    "media_key": mk_in,
                                    "title": str(data.get("title") or ""),
                                    "native_vi_passthrough": False,
                                    "timeline_source": "vod_sqlite_db",
                                    "caption_http_status": 200,
                                    "total_cues": len(existing_vod),
                                    "first_cue_pts_s": round(first_pts, 3),
                                    **disp_db,
                                },
                                ensure_ascii=False,
                            )
                        )
                        continue

                    async def _bg_ingest(source_key: str, target_url: str, ph_s: float, mk_k: str) -> None:
                        try:
                            cached_cap = state.get_cached_browser_caption(mk_k) if mk_k else None

                            async def _relay_fetcher(cap_url: str, m_key: str, s_lang: str) -> Optional[str | tuple[str, str]]:
                                body_rx = await state.request_browser_caption_fetch(
                                    source_key, cap_url, m_key, s_lang
                                )
                                if not body_rx:
                                    return None
                                c_meta = state.get_cached_browser_caption(m_key)
                                if c_meta and c_meta[1] and c_meta[1] != "auto":
                                    return (body_rx, c_meta[1])
                                return body_rx

                            res = await state.lookahead.ingest_active_youtube(
                                source_id=source_key,
                                source_kind=SourceKind.WEB_EXTENSION,
                                video_id_or_url=target_url,
                                playhead_s=ph_s,
                                preferred_lang=state.config.source_lang,
                                dispatch_locally=False,
                                browser_caption_fetcher=_relay_fetcher,
                                prefetched_caption_body=cached_cap[0] if cached_cap else None,
                                prefetched_caption_lang=cached_cap[1] if cached_cap else "",
                            )
                            ext_ws = state.web_ext_clients.get(source_key)
                            if ext_ws is not None:
                                await ext_ws.send_text(
                                    json.dumps(
                                        {
                                            "type": "active_ingest_status",
                                            "native_vi_passthrough": bool(res.get("native_vi_passthrough", False)),
                                            **res,
                                        },
                                        ensure_ascii=False,
                                    )
                                )
                        except asyncio.CancelledError:
                            pass
                        except Exception as exc:
                            print(f"[VibeDub ActiveIngest] {source_key} error: {exc}", flush=True)

                    state._active_ingest_media_key[sid] = mk_in
                    state._active_ingest_tasks[sid] = asyncio.create_task(_bg_ingest(sid, media_url, playhead_s, mk_in))

            elif mtype == "subtitle_payload":
                # Browser-First authenticated caption payload (Chrome cookies + TLS -> zero backend 429!)
                raw_body = str(data.get("raw") or "")
                sub_lang = state._pick_non_auto_lang(data.get("caption_lang"), data.get("lang"), data.get("source_lang"))
                sub_url = str(data.get("url") or "")
                media_url_sp = str(data.get("media_url") or "")
                mk_sp = str(data.get("media_key") or "")
                vid_sp = extract_youtube_video_id(mk_sp) or extract_youtube_video_id(media_url_sp)
                if not mk_sp and vid_sp:
                    mk_sp = f"yt:{vid_sp}"
                if raw_body and mk_sp:
                    state.cache_browser_caption(mk_sp, raw_body, lang=sub_lang, url=sub_url)
                    state.resolve_caption_fetch_for_media(sid, mk_sp, raw_body)
                    # If YouTube DB ingest hasn't started yet and pipeline is ready, launch it now with cached payload
                    prev_t = state._active_ingest_tasks.get(sid)
                    if (
                        vid_sp
                        and state.pipeline.is_ready
                        and (prev_t is None or prev_t.done())
                        and not state.lookahead.dub_cache.get_vod_segments(mk_sp, include_audio=False)
                    ):
                        playhead_sp = float(data.get("playhead_s") or 0.0)
                        target_sp = media_url_sp or f"https://www.youtube.com/watch?v={vid_sp}"
                        dec_sp = await state.router.acquire_or_heartbeat(
                            source_id=sid,
                            kind=SourceKind.WEB_EXTENSION,
                            label=str(data.get("label") or "Web Zero-Delay"),
                            browser_pid=data.get("browser_pid"),
                            media_ref=target_sp,
                            has_subtitles=True,
                            playhead_s=playhead_sp,
                            paused=bool(data.get("paused", False)),
                        )
                        if dec_sp.granted:
                            async def _bg_sub_ingest(source_key: str, target_url: str, ph_s: float, raw_txt: str, lg: str) -> None:
                                try:
                                    async def _relay_fetcher(cap_url: str, m_key: str, s_lang: str) -> Optional[str | tuple[str, str]]:
                                        body_rx = await state.request_browser_caption_fetch(
                                            source_key, cap_url, m_key, s_lang
                                        )
                                        if not body_rx:
                                            return None
                                        c_meta = state.get_cached_browser_caption(m_key)
                                        if c_meta and c_meta[1] and c_meta[1] != "auto":
                                            return (body_rx, c_meta[1])
                                        return body_rx

                                    res = await state.lookahead.ingest_active_youtube(
                                        source_id=source_key,
                                        source_kind=SourceKind.WEB_EXTENSION,
                                        video_id_or_url=target_url,
                                        playhead_s=ph_s,
                                        preferred_lang=state.config.source_lang,
                                        dispatch_locally=False,
                                        browser_caption_fetcher=_relay_fetcher,
                                        prefetched_caption_body=raw_txt,
                                        prefetched_caption_lang=lg,
                                    )
                                    ext_ws = state.web_ext_clients.get(source_key)
                                    if ext_ws is not None:
                                        await ext_ws.send_text(
                                            json.dumps({"type": "active_ingest_status", **res}, ensure_ascii=False)
                                        )
                                except asyncio.CancelledError:
                                    pass
                                except Exception as exc:
                                    print(f"[VibeDub SubPayloadIngest] {source_key} error: {exc}", flush=True)

                            state._active_ingest_media_key[sid] = mk_sp
                            state._active_ingest_tasks[sid] = asyncio.create_task(
                                _bg_sub_ingest(sid, target_sp, playhead_sp, raw_body, sub_lang)
                            )

            elif mtype == "caption_url_result":
                req_id = str(data.get("req_id") or "")
                ok_cap = bool(data.get("ok", False))
                body_cap = str(data.get("body") or "") if ok_cap else ""
                mk_cap = str(data.get("media_key") or "")
                lang_cap = state._pick_non_auto_lang(data.get("caption_lang"), data.get("lang"), data.get("source_lang"))
                url_cap = str(data.get("url") or "")
                if body_cap and mk_cap:
                    state.cache_browser_caption(mk_cap, body_cap, lang=lang_cap, url=url_cap)
                if req_id:
                    state.resolve_caption_fetch(req_id, body_cap or None)

            elif mtype == "hls_manifest":
                manifest_text = str(data.get("manifest") or "")
                base_url = str(data.get("base_url") or "")
                sub_tracks = parse_m3u8_subtitle_tracks(manifest_text, base_url=base_url)
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "hls_subtitles_discovered",
                            "tracks": sub_tracks,
                        },
                        ensure_ascii=False,
                    )
                )

            elif mtype == "seek":
                new_pts = float(data.get("playhead_s") or 0.0)
                ep = await state.router.on_seek(sid, new_pts)
                await ws.send_text(json.dumps({"type": "seek_ack", "play_epoch": ep, "playhead_s": new_pts}))
                if state.pipeline.is_ready:
                    await state.lookahead.dispatch_vod_window_from_db(
                        sid, SourceKind.WEB_EXTENSION, new_pts, dispatch_locally=False
                    )

            elif mtype == "pause":
                await state.router.on_pause(sid, bool(data.get("paused", True)), playhead_s=data.get("playhead_s"))

            elif mtype == "stop":
                prev_ing_s = state._active_ingest_tasks.pop(sid, None)
                state._active_ingest_media_key.pop(sid, None)
                if prev_ing_s and not prev_ing_s.done():
                    prev_ing_s.cancel()
                state.cancel_caption_fetches_for_source(sid)
                await state.router.release(sid)
                state.web_ext_clients.pop(sid, None)

            elif mtype == "binary_segment_header":
                pending_binary_header = data

            elif mtype == "mse_segment":
                dec = await state.router.acquire_or_heartbeat(
                    source_id=sid,
                    kind=SourceKind.WEB_EXTENSION,
                    label=str(data.get("label") or "Web MSE Zero-Delay"),
                    browser_pid=data.get("browser_pid"),
                    media_ref=str(data.get("media_url") or ""),
                    playhead_s=data.get("playhead_s"),
                    playback_rate=data.get("playback_rate"),
                    paused=data.get("paused"),
                )
                if data.get("playhead_s") is not None:
                    ph_now = float(data["playhead_s"])
                    state.lookahead.update_clock(
                        sid,
                        ph_now,
                        paused=bool(data.get("paused", False)),
                        playback_rate=float(data.get("playback_rate") or 1.0),
                    )
                    if dec.granted and state.pipeline.is_ready and mtype in ("heartbeat", "sync"):
                        await state.lookahead.dispatch_vod_window_from_db(
                            sid, SourceKind.WEB_EXTENSION, ph_now, dispatch_locally=False
                        )
                if not dec.granted or not state.pipeline.is_ready:
                    continue
                pts_off = float(data.get("pts_offset_s") or 0.0)
                b64 = data.get("data_b64") or ""
                if not b64:
                    continue
                raw_bytes = base64.b64decode(b64)
                if data.get("format") == "f32le_16k":
                    pcm_16k = np.frombuffer(raw_bytes, dtype=np.float32).copy()
                else:
                    pcm_16k = await asyncio.to_thread(decode_media_bytes_to_16k, raw_bytes)
                if len(pcm_16k) >= 1600:
                    state.lookahead.store_speaker_audio(sid, pts_off, pcm_16k)
                    if not bool(data.get("diarize_only", False)):
                        state.lookahead.submit_audio_window(
                            source_id=sid,
                            source_kind=SourceKind.WEB_EXTENSION,
                            pts_offset_s=pts_off,
                            pcm_16k=pcm_16k,
                            source_lang=data.get("source_lang"),
                            dispatch_locally=False,
                            contiguous_stream=True,
                        )

            elif mtype == "cues_window":
                dec = await state.router.acquire_or_heartbeat(
                    source_id=sid,
                    kind=SourceKind.WEB_EXTENSION,
                    label=str(data.get("label") or "Web Sub Zero-Delay"),
                    browser_pid=data.get("browser_pid"),
                    media_ref=str(data.get("media_url") or ""),
                    has_subtitles=True,
                    playhead_s=data.get("playhead_s"),
                    playback_rate=data.get("playback_rate"),
                    paused=data.get("paused"),
                )
                if data.get("playhead_s") is not None:
                    ph_now = float(data["playhead_s"])
                    state.lookahead.update_clock(
                        sid,
                        ph_now,
                        paused=bool(data.get("paused", False)),
                        playback_rate=float(data.get("playback_rate") or 1.0),
                    )
                    if dec.granted and state.pipeline.is_ready and mtype in ("heartbeat", "sync"):
                        await state.lookahead.dispatch_vod_window_from_db(
                            sid, SourceKind.WEB_EXTENSION, ph_now, dispatch_locally=False
                        )
                if not dec.granted or not state.pipeline.is_ready:
                    continue

                sub_lang = str(data.get("lang") or state.config.source_lang or "auto")
                cues: list[SubCue] = []
                if data.get("raw_vtt"):
                    cues = parse_vtt_or_srt(str(data["raw_vtt"]), default_lang=sub_lang)
                elif data.get("raw_json3"):
                    cues = parse_youtube_json3(data["raw_json3"], default_lang=sub_lang)
                elif isinstance(data.get("cues"), list):
                    for c in data["cues"]:
                        txt = str(c.get("text") or "").strip()
                        ps = float(c.get("pts_start") or 0.0)
                        pe = float(c.get("pts_end") or (ps + 1.5))
                        if txt and pe > ps:
                            cues.append(SubCue(pts_start=ps, pts_end=pe, text=txt, lang=str(c.get("lang") or sub_lang)))

                pcm_slice: Optional[np.ndarray] = None
                pcm_off = float(data.get("pcm_offset_s") or 0.0)
                if data.get("pcm_16k_b64"):
                    pcm_slice = np.frombuffer(base64.b64decode(data["pcm_16k_b64"]), dtype=np.float32).copy()
                elif data.get("media_b64"):
                    pcm_slice = await asyncio.to_thread(decode_media_bytes_to_16k, base64.b64decode(data["media_b64"]))

                if cues:
                    state.lookahead.submit_cues_window(
                        source_id=sid,
                        source_kind=SourceKind.WEB_EXTENSION,
                        cues=cues,
                        window_pcm_16k=pcm_slice,
                        window_pts_offset_s=pcm_off,
                        stitch=bool(data.get("stitch", True)),
                        source_lang=sub_lang,
                        dispatch_locally=False,
                    )
    except WebSocketDisconnect:
        pass
    finally:
        if bound_source_id:
            if state.web_ext_clients.get(bound_source_id) is ws:
                state.web_ext_clients.pop(bound_source_id, None)
                state.web_ext_binary_mode.pop(bound_source_id, None)
            prev_ing = state._active_ingest_tasks.pop(bound_source_id, None)
            state._active_ingest_media_key.pop(bound_source_id, None)
            if prev_ing and not prev_ing.done():
                prev_ing.cancel()
            state.cancel_caption_fetches_for_source(bound_source_id)
            await state.router.release(bound_source_id)


# ---------------------------------------------------------------------------
# Native CoreAudio Process Tap WebSocket (`/ws/audio`)
# ---------------------------------------------------------------------------

@app.websocket("/ws/audio")
async def ws_audio(ws: WebSocket, v: int = 1):
    """High-speed binary WebSocket used by native macOS CoreAudio Process Tap + AVAudioEngine."""
    await ws.accept()
    state.audio_client = ws
    state.audio_client_v4 = int(v) >= 4
    await state.broadcast_ui({"type": "native_audio", "connected": True})
    if state.audio_client_v4:
        await state.send_native_control(state.router._build_native_control_payload())
    last_meter_t = 0.0
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                raw = msg["bytes"]
                if len(raw) >= 4:
                    pcm = np.frombuffer(raw, dtype=np.float32)

                    # Case 1: Closed-App HLS Sync (Priority 3) uses CoreAudio Tap strictly for ±15ms AcousticClockLock!
                    if state.router.needs_live_tap_acoustic_feed():
                        await state.sniffer.feed_live_tap_pcm(pcm)
                        rms = float(np.sqrt(np.mean(pcm * pcm)))
                        now = time.time()
                        if now - last_meter_t >= 0.12:
                            last_meter_t = now
                            await state.broadcast_ui({"type": "meter", "rms": round(min(rms * 5.0, 1.0), 3), "vad": 0.0})
                        continue

                    # Case 2: Higher-priority Zero-Delay source (Cinema/MPV/Web Extension) holds exclusive lease -> mute Live Tap!
                    if not state.router.is_live_tap_allowed():
                        continue

                    # Case 3: Live Clause-Streaming Fallback (Priority 4)
                    rms, vad_prob, in_speech, speech_started = state.pipeline.feed_pcm_16k_ex(pcm)
                    if speech_started and state.audio_client_v4:
                        # Trigger 32ms Mid-Side Vocal Cut confirmation on native Swift engine immediately!
                        try:
                            await ws.send_text(json.dumps({"type": "vocal_cut", "active": True}))
                        except Exception:
                            pass
                    now = time.time()
                    if now - last_meter_t >= 0.12:
                        last_meter_t = now
                        await state.broadcast_ui({
                            "type": "meter",
                            "rms": round(min(rms * 5.0, 1.0), 3),
                            "vad": round(vad_prob, 2),
                            "in_speech": in_speech,
                        })
            elif msg.get("text") is not None:
                data = json.loads(msg["text"])
                cmd = data.get("type")
                if cmd == "start":
                    state.dubbing_active = True
                    await state.router.acquire_or_heartbeat("live_tap", SourceKind.LIVE_TAP, label="CoreAudio Live Tap")
                    await state.pipeline.start(
                        on_result=state.on_dubbed_utterance, on_cast_change=state.broadcast_cast
                    )
                    await state.broadcast_ui({"type": "session", "active": True, "badge": state.router.active_badge})
                elif cmd == "stop":
                    state.dubbing_active = False
                    await state.pipeline.stop()
                    await state.router.release("live_tap")
                    await state.broadcast_ui({"type": "session", "active": False, "badge": state.router.active_badge})
    except WebSocketDisconnect:
        pass
    finally:
        if state.audio_client is ws:
            state.audio_client = None
            state.audio_client_v4 = False
        state.dubbing_active = False
        await state.pipeline.stop()
        await state.router.release("live_tap")
        await state.broadcast_ui({"type": "native_audio", "connected": False})
        await state.broadcast_ui({"type": "session", "active": False, "badge": state.router.active_badge})


@app.websocket("/ws/ui")
async def ws_ui(ws: WebSocket, binary: int = 0):
    await ws.accept()
    state.ui_clients.add(ws)
    if int(binary) >= 1:
        state.ui_binary_clients.add(ws)
    try:
        await ws.send_text(json.dumps({
            "type": "init",
            "version": __version__,
            "release": __release__,
            "ready": state.pipeline.is_ready,
            "stage": state.pipeline.loading_stage,
            "dubbing_active": state.dubbing_active,
            "native_audio_connected": state.audio_client is not None,
            "active_badge": state.router.active_badge,
            "router": state.router.snapshot(),
            "cinema": state.cinema.current_media.to_dict() if state.cinema.current_media else None,
            "config": state.config.to_dict(),
            "voices": state.pipeline.tts.list_voices(state.config.tts_engine),
            "cast": state.pipeline.speakers.list_characters(),
            "relationships": state.pipeline.translator.relationships.list_relationships(),
            "history": state.history[-30:],
        }, ensure_ascii=False))
        while True:
            _ = await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        state.ui_clients.discard(ws)
        state.ui_binary_clients.discard(ws)


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


def main():
    port = int(os.environ.get("VIBEDUB_PORT", "18765"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
