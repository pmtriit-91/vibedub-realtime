from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

import numpy as np

from .asr import MLXWhisperASR
from .audio_analysis import AcousticProfile, analyze_utterance
from .config import DubConfig, EMOTION_LABELS_VI
from .translator import FilmTranslator
from .tts_engine import ExpressiveVietnameseTTS
from .vad import StreamingVADSegmenter, UtteranceChunk


@dataclass
class DubbedUtterance:
    seq: int
    source_lang: str
    source_text: str
    vi_text: str
    emotion: str
    emotion_vi: str
    gender: str
    voice_used: str
    tts_engine: str
    translator_engine: str
    wav_bytes: bytes
    sample_rate: int
    audio_duration_s: float
    asr_ms: int
    translate_ms: int
    tts_ms: int
    total_ms: int
    timestamp: float

    def to_meta_dict(self) -> dict:
        return {
            "type": "subtitle",
            "seq": self.seq,
            "source_lang": self.source_lang,
            "source_text": self.source_text,
            "vi_text": self.vi_text,
            "emotion": self.emotion,
            "emotion_vi": self.emotion_vi,
            "gender": self.gender,
            "voice_used": self.voice_used,
            "tts_engine": self.tts_engine,
            "translator_engine": self.translator_engine,
            "audio_duration_s": self.audio_duration_s,
            "asr_ms": self.asr_ms,
            "translate_ms": self.translate_ms,
            "tts_ms": self.tts_ms,
            "total_ms": self.total_ms,
            "timestamp": self.timestamp,
        }


class RealtimeDubPipeline:
    """
    Asynchronous real-time audio -> VAD -> Acoustic Analysis -> MLX Whisper ->
    Film Dialogue Translation -> Expressive Vietnamese TTS pipeline.
    """

    def __init__(self, config: DubConfig) -> None:
        self.config = config
        self.vad = StreamingVADSegmenter(
            threshold=config.vad_threshold,
            min_silence_ms=config.min_silence_ms,
            min_utterance_s=config.min_utterance_s,
            max_utterance_s=config.max_utterance_s,
        )
        self.asr = MLXWhisperASR(model_repo=config.whisper_model)
        self.translator = FilmTranslator()
        self.tts = ExpressiveVietnameseTTS()

        self._queue: asyncio.Queue[UtteranceChunk] = asyncio.Queue(maxsize=4)
        self._asr_lock = asyncio.Lock()
        self._worker_task: Optional[asyncio.Task] = None
        self._on_result: Optional[Callable[[DubbedUtterance], Awaitable[None]]] = None
        self._seq = 0
        self._running = False
        self._last_src_prompt = ""
        self._ready = False
        self._loading_stage = "Đang khởi tạo..."

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def loading_stage(self) -> str:
        return self._loading_stage

    def apply_config(self, patch: dict) -> DubConfig:
        self.config.update(patch)
        self.vad.update_params(
            threshold=self.config.vad_threshold,
            min_silence_ms=self.config.min_silence_ms,
            min_utterance_s=self.config.min_utterance_s,
            max_utterance_s=self.config.max_utterance_s,
        )
        return self.config

    async def warmup(self, status_cb: Optional[Callable[[str], Awaitable[None]]] = None) -> dict:
        async def _emit(msg: str) -> None:
            self._loading_stage = msg
            if status_cb:
                await status_cb(msg)

        await _emit("Đang nạp mô hình nhận diện đa ngôn ngữ (MLX Whisper trên Apple M3)...")
        asr_t = await asyncio.to_thread(self.asr.warmup, self.config.whisper_model)

        await _emit("Đang nạp giọng lồng tiếng Việt biểu cảm (VieNeu-TTS Realtime Local)...")
        tts_t = await asyncio.to_thread(self.tts.warmup, self.config.tts_engine)

        self._ready = True
        await _emit("Sẵn sàng lồng tiếng realtime!")
        return {"asr_warmup_s": round(asr_t, 2), "tts_warmup_s": round(tts_t, 2)}

    async def start(self, on_result: Callable[[DubbedUtterance], Awaitable[None]]) -> None:
        self._on_result = on_result
        self.vad.reset()
        self.translator.clear_history()
        self._last_src_prompt = ""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._running = True
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        self._running = False
        self.vad.reset()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self._worker_task = None

    async def close(self) -> None:
        await self.stop()
        await self.translator.close()
        await self.tts.close()

    def feed_pcm_16k(self, pcm_f32: np.ndarray) -> tuple[float, float]:
        """Feed live 16kHz float32 mono PCM. Returns (rms_level, vad_prob)."""
        if pcm_f32.size == 0:
            return 0.0, 0.0
        rms = float(np.sqrt(np.mean(pcm_f32 * pcm_f32)))
        if not self._running:
            return rms, 0.0

        chunks = self.vad.feed(pcm_f32)
        for ch in chunks:
            if self._queue.full():
                # Drop oldest queued utterance to keep dubbing real-time
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self._queue.put_nowait(ch)
            except asyncio.QueueFull:
                pass
        return rms, self.vad.last_speech_prob

    def _compute_sync_speed(self, vi_text: str, acoustic: AcousticProfile, backlog: int) -> float:
        base = float(self.config.speech_speed_base)
        if not self.config.auto_time_sync:
            return base
        words = max(len(vi_text.split()), 1)
        # Vietnamese natural speech ~ 3.4 words/sec
        est_vi_dur = words / 3.4
        ratio = est_vi_dur / max(acoustic.duration_s, 0.9)
        sync = 1.0
        if ratio > 1.15:
            sync = min(1.0 + (ratio - 1.0) * 0.45, 1.26)
        elif ratio < 0.72:
            sync = max(0.92, ratio + 0.22)
        # Gently accelerate if queue has waiting utterances
        if backlog >= 2:
            sync *= 1.12
        elif backlog == 1:
            sync *= 1.05
        return float(np.clip(base * sync, 0.88, 1.38))

    async def process_utterance(self, chunk: UtteranceChunk, backlog: int = 0) -> Optional[DubbedUtterance]:
        t_start = time.time()
        audio = chunk.audio

        # 1. Acoustic gender & prosody profiling (<3ms)
        acoustic = await asyncio.to_thread(analyze_utterance, audio, 16000)

        # 2. Multilingual ASR on Apple M3 Metal GPU
        async with self._asr_lock:
            asr_res = await asyncio.to_thread(
                self.asr.transcribe,
                audio,
                self.config.source_lang,
                self._last_src_prompt or None,
                self.config.whisper_model,
            )

        if not asr_res.text or asr_res.is_hallucination:
            return None

        self._last_src_prompt = asr_res.text

        # 3. Natural Movie Translation + Emotion Fusion
        tr_res = await self.translator.translate(
            text=asr_res.text,
            source_lang=asr_res.language,
            acoustic=acoustic,
            engine=self.config.translator_engine,
            ollama_model=self.config.ollama_model,
            pronoun_style=self.config.pronoun_style,
        )
        if not tr_res.vi_text:
            return None

        # 4. Expressive Vietnamese TTS + Cinema Prosody Sync
        target_speed = self._compute_sync_speed(tr_res.vi_text, acoustic, backlog)
        tts_res = await self.tts.synthesize(
            vi_text=tr_res.vi_text,
            emotion=tr_res.emotion,
            inline_cue=tr_res.inline_cue,
            acoustic=acoustic,
            engine=self.config.tts_engine,
            voice_mode=self.config.voice_mode,
            emotion_intensity=self.config.emotion_intensity,
            target_speed=target_speed,
            volume_scale=self.config.dub_volume,
            voicestudio_url=self.config.voicestudio_url,
            voicestudio_clone_actor=self.config.voicestudio_clone_actor,
            ref_audio_16k=audio,
        )

        self._seq += 1
        total_ms = int((time.time() - t_start) * 1000)
        return DubbedUtterance(
            seq=self._seq,
            source_lang=asr_res.language,
            source_text=asr_res.text,
            vi_text=tr_res.vi_text,
            emotion=tr_res.emotion,
            emotion_vi=EMOTION_LABELS_VI.get(tr_res.emotion, "Tự nhiên"),
            gender=acoustic.gender,
            voice_used=tts_res.voice_used,
            tts_engine=tts_res.engine_used,
            translator_engine=tr_res.engine_used,
            wav_bytes=tts_res.wav_bytes,
            sample_rate=tts_res.sample_rate,
            audio_duration_s=tts_res.duration_s,
            asr_ms=int(asr_res.latency_s * 1000),
            translate_ms=int(tr_res.latency_s * 1000),
            tts_ms=int(tts_res.latency_s * 1000),
            total_ms=total_ms,
            timestamp=time.time(),
        )

    async def _worker_loop(self) -> None:
        while self._running:
            try:
                chunk = await self._queue.get()
                backlog = self._queue.qsize()
                result = await self.process_utterance(chunk, backlog=backlog)
                if result is not None and self._on_result is not None and self._running:
                    await self._on_result(result)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[VibeDub Pipeline] Error: {exc}", flush=True)
