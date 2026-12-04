from __future__ import annotations

import asyncio
import base64
import json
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
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import DubConfig, EMOTION_LABELS_VI, LATENCY_PRESETS
from .pipeline import DubbedUtterance, RealtimeDubPipeline
from .vad import UtteranceChunk

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT_DIR / "web"
CONFIG_FILE = ROOT_DIR / ".vibedub_config.json"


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
        self.ui_clients: set[WebSocket] = set()
        self.audio_client: Optional[WebSocket] = None
        self.dubbing_active = False
        self.history: list[dict] = []
        self.warmup_task: Optional[asyncio.Task] = None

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

    def cast_payload(self) -> dict:
        return {
            "type": "cast",
            "characters": self.pipeline.speakers.list_characters(),
            "relationships": self.pipeline.translator.relationships.list_relationships(),
        }

    async def broadcast_cast(self) -> None:
        await self.broadcast_ui(self.cast_payload())

    async def on_dubbed_utterance(self, utt: DubbedUtterance) -> None:
        meta = utt.to_meta_dict()
        self.history.append(meta)
        if len(self.history) > 80:
            self.history = self.history[-80:]

        # 1. Send metadata + raw WAV bytes to native Swift audio player (lowest latency!)
        if self.audio_client is not None:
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
        # Keep Live Cast panel utterance counts & relationships fresh
        await self.broadcast_cast()


state = ServerState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    async def _run_warmup():
        try:
            async def _status(msg: str):
                await state.broadcast_ui({"type": "loading", "ready": False, "message": msg})

            state.pipeline.set_cast_callback(state.broadcast_cast)
            info = await state.pipeline.warmup(status_cb=_status)
            await state.broadcast_ui({
                "type": "loading",
                "ready": True,
                "message": "Sẵn sàng lồng tiếng realtime (v3.1 Bám vai, Chuẩn ngữ cảnh & Chống trễ)!",
                "warmup": info,
                "voices": state.pipeline.tts.list_voices(state.config.tts_engine),
            })
        except Exception as e:
            await state.broadcast_ui({"type": "error", "message": f"Lỗi nạp AI: {e}"})

    state.warmup_task = asyncio.create_task(_run_warmup())
    yield
    if state.warmup_task and not state.warmup_task.done():
        state.warmup_task.cancel()
    await state.pipeline.close()


app = FastAPI(title="VibeDub Realtime Server v3.1", lifespan=lifespan)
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
        "version": "3.1.0",
        "ready": state.pipeline.is_ready,
        "stage": state.pipeline.loading_stage,
        "dubbing_active": state.dubbing_active,
        "native_audio_connected": state.audio_client is not None,
    }


@app.get("/api/status")
async def status():
    voicestudio = await state.pipeline.tts.check_voicestudio(state.config.voicestudio_url)
    ollama_models = await state.pipeline.translator.list_ollama_models()
    return {
        "version": "3.1.0",
        "ready": state.pipeline.is_ready,
        "stage": state.pipeline.loading_stage,
        "dubbing_active": state.dubbing_active,
        "native_audio_connected": state.audio_client is not None,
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

    # Invalidate auto/gender-inferred pronouns if user flipped character gender
    if prev_gender is not None and updated.get("gender") != prev_gender:
        state.pipeline.translator.relationships.clear_auto_for_speaker(speaker_id)

    # Sync relationship pin (or clear pin when user resets to "Tự động")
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
    await state.pipeline.start(on_result=state.on_dubbed_utterance, on_cast_change=state.broadcast_cast)
    await state.broadcast_ui({"type": "session", "active": True})
    return {"ok": True, "active": True}


@app.post("/api/session/stop")
async def stop_session():
    state.dubbing_active = False
    await state.pipeline.stop()
    await state.broadcast_ui({"type": "session", "active": False})
    return {"ok": True, "active": False}


@app.post("/api/history/clear")
async def clear_history():
    state.history.clear()
    state.pipeline.translator.clear_history(clear_relationships=False)
    await state.broadcast_ui({"type": "history_cleared"})
    return {"ok": True}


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
    )
    return Response(
        content=res.wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Voice-Used": res.voice_used,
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
        await state.on_dubbed_utterance(u)
    last_utt = all_utts[-1]
    meta = last_utt.to_meta_dict()
    meta["wav_b64"] = base64.b64encode(last_utt.wav_bytes).decode("ascii")
    meta["utterances_count"] = len(all_utts)
    return {"ok": True, "result": meta}


@app.websocket("/ws/audio")
async def ws_audio(ws: WebSocket):
    """High-speed binary WebSocket used by native macOS CoreAudio Process Tap + AVAudioEngine."""
    await ws.accept()
    state.audio_client = ws
    await state.broadcast_ui({"type": "native_audio", "connected": True})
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
                    rms, vad_prob = state.pipeline.feed_pcm_16k(pcm)
                    now = time.time()
                    if now - last_meter_t >= 0.12:
                        last_meter_t = now
                        await state.broadcast_ui({
                            "type": "meter",
                            "rms": round(min(rms * 5.0, 1.0), 3),
                            "vad": round(vad_prob, 2),
                        })
            elif msg.get("text") is not None:
                data = json.loads(msg["text"])
                cmd = data.get("type")
                if cmd == "start":
                    state.dubbing_active = True
                    await state.pipeline.start(
                        on_result=state.on_dubbed_utterance, on_cast_change=state.broadcast_cast
                    )
                    await state.broadcast_ui({"type": "session", "active": True})
                elif cmd == "stop":
                    state.dubbing_active = False
                    await state.pipeline.stop()
                    await state.broadcast_ui({"type": "session", "active": False})
    except WebSocketDisconnect:
        pass
    finally:
        if state.audio_client is ws:
            state.audio_client = None
        state.dubbing_active = False
        await state.pipeline.stop()
        await state.broadcast_ui({"type": "native_audio", "connected": False})
        await state.broadcast_ui({"type": "session", "active": False})


@app.websocket("/ws/ui")
async def ws_ui(ws: WebSocket):
    await ws.accept()
    state.ui_clients.add(ws)
    try:
        await ws.send_text(json.dumps({
            "type": "init",
            "version": "3.1.0",
            "ready": state.pipeline.is_ready,
            "stage": state.pipeline.loading_stage,
            "dubbing_active": state.dubbing_active,
            "native_audio_connected": state.audio_client is not None,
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
