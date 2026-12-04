from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

import numpy as np

from .asr import ASRResult, MLXWhisperASR
from .audio_analysis import AcousticProfile, analyze_utterance
from .config import DubConfig, EMOTION_LABELS_VI
from .speaker_tracker import SpeakerMatch, SpeakerTracker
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
    # v2 Multi-Character Speaker Tracking & Pronoun Metadata
    speaker_id: str = "spk_1"
    speaker_name: str = "NV1"
    speaker_color: str = "#38bdf8"
    speaker_similarity: float = 1.0
    pronoun_pair: str = ""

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
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "speaker_color": self.speaker_color,
            "speaker_similarity": self.speaker_similarity,
            "pronoun_pair": self.pronoun_pair,
        }


@dataclass
class _Stage1Item:
    t_start: float
    audio: np.ndarray
    acoustic: AcousticProfile
    asr_res: ASRResult
    speaker_match: Optional[SpeakerMatch]
    backlog: int


class RealtimeDubPipeline:
    """
    v2 Low-Latency Overlapped Multi-Character Dubbing Pipeline:
    - Stage 1 (parallel GPU + CPU): MLX Whisper ASR || Acoustic Profiling + ONNX Neural Speaker ID
    - Stage 2 (overlapped FIFO): Context-Aware Relationship Translation -> Pinned-Voice Expressive TTS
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
        self.speakers = SpeakerTracker(
            match_threshold=config.speaker_match_threshold,
            max_speakers=config.max_speakers,
        )
        self.translator = FilmTranslator()
        self.tts = ExpressiveVietnameseTTS()

        self._raw_queue: asyncio.Queue[UtteranceChunk] = asyncio.Queue(maxsize=3)
        self._synth_queue: asyncio.Queue[_Stage1Item] = asyncio.Queue(maxsize=3)
        self._asr_lock = asyncio.Lock()
        self._asr_task: Optional[asyncio.Task] = None
        self._synth_task: Optional[asyncio.Task] = None
        self._on_result: Optional[Callable[[DubbedUtterance], Awaitable[None]]] = None
        self._on_cast_change: Optional[Callable[[], Awaitable[None]]] = None
        self._seq = 0
        self._running = False
        self._stage1_busy = False
        self._stage2_busy = False
        self._last_src_prompt = ""
        self._last_src_lang = ""
        self._last_src_time = 0.0
        self._ready = False
        self._loading_stage = "Đang khởi tạo..."

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def is_busy(self) -> bool:
        return (
            self._stage1_busy
            or self._stage2_busy
            or not self._raw_queue.empty()
            or not self._synth_queue.empty()
        )

    @property
    def loading_stage(self) -> str:
        return self._loading_stage

    def set_cast_callback(self, cb: Optional[Callable[[], Awaitable[None]]]) -> None:
        self._on_cast_change = cb

    def apply_config(self, patch: dict) -> DubConfig:
        prev_engine = self.config.tts_engine
        prev_lang = self.config.source_lang
        self.config.update(patch)
        if self.config.source_lang != prev_lang:
            self.asr.reset_language_lock()
        self.vad.update_params(
            threshold=self.config.vad_threshold,
            min_silence_ms=self.config.min_silence_ms,
            min_utterance_s=self.config.min_utterance_s,
            max_utterance_s=self.config.max_utterance_s,
        )
        self.speakers.update_params(
            match_threshold=self.config.speaker_match_threshold,
            max_speakers=self.config.max_speakers,
        )
        if self.config.tts_engine != prev_engine:
            self.tts._active_engine = self.config.tts_engine
            avail = self.tts.list_voice_ids(self.config.tts_engine)
            self.speakers.reconcile_voices_for_engine(self.config.tts_engine, avail)
        return self.config

    async def warmup(self, status_cb: Optional[Callable[[str], Awaitable[None]]] = None) -> dict:
        async def _emit(msg: str) -> None:
            self._loading_stage = msg
            if status_cb:
                await status_cb(msg)

        await _emit("Đang nạp mô hình nhận diện đa ngôn ngữ (MLX Whisper trên Apple M3)...")
        asr_t = await asyncio.to_thread(self.asr.warmup, self.config.whisper_model)

        await _emit("Đang nạp bộ bám giọng từng nhân vật (Neural x-vector ONNX)...")
        spk_t = await asyncio.to_thread(self.speakers.warmup)

        await _emit("Đang nạp giọng lồng tiếng Việt biểu cảm (VieNeu-TTS Realtime Local)...")
        tts_t, _ = await asyncio.gather(
            asyncio.to_thread(self.tts.warmup, self.config.tts_engine),
            self.translator.warmup(),
        )

        self._ready = True
        await _emit("Sẵn sàng lồng tiếng realtime (v2 Bám nhân vật & Ngữ cảnh)!")
        return {
            "asr_warmup_s": round(asr_t, 2),
            "speaker_warmup_s": round(spk_t, 2),
            "tts_warmup_s": round(tts_t, 2),
            "neural_speaker_encoder": self.speakers.uses_neural_encoder,
        }

    def reset_cast(self) -> None:
        self.speakers.reset()
        self.asr.reset_language_lock()
        self.translator.clear_history(clear_relationships=True)
        self._last_src_prompt = ""
        self._last_src_lang = ""

    def _drain_queue(self, q: asyncio.Queue) -> None:
        while not q.empty():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def start(
        self,
        on_result: Callable[[DubbedUtterance], Awaitable[None]],
        on_cast_change: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> None:
        self._on_result = on_result
        if on_cast_change is not None:
            self._on_cast_change = on_cast_change
        self.vad.reset()
        # Keep tracked cast & pinned relationships across pause/resume; clear only transient ASR prompt
        self._last_src_prompt = ""
        self._last_src_lang = ""
        self._drain_queue(self._raw_queue)
        self._drain_queue(self._synth_queue)
        self._running = True
        if self._asr_task is None or self._asr_task.done():
            self._asr_task = asyncio.create_task(self._asr_worker_loop())
        if self._synth_task is None or self._synth_task.done():
            self._synth_task = asyncio.create_task(self._synth_worker_loop())

    async def stop(self) -> None:
        self._running = False
        self.vad.reset()
        self._drain_queue(self._raw_queue)
        self._drain_queue(self._synth_queue)
        for task in (self._asr_task, self._synth_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._asr_task = None
        self._synth_task = None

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
            if self._raw_queue.full():
                try:
                    self._raw_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self._raw_queue.put_nowait(ch)
            except asyncio.QueueFull:
                pass
        return rms, self.vad.last_speech_prob

    def _compute_sync_speed(self, vi_text: str, acoustic: AcousticProfile, backlog: int) -> float:
        base = float(self.config.speech_speed_base)
        if not self.config.auto_time_sync:
            return base
        words = max(len(vi_text.split()), 1)
        if words <= 3 and backlog == 0:
            return 0.96
        body = vi_text[:-1] if len(vi_text) > 1 else ""
        n_pauses = body.count(",") + body.count(";") + body.count(".") + body.count("?") + body.count("!")
        # Calibrated to VieNeu v3 Nano actual pace (~3.05 words/s + ~0.22s per internal comma/clause pause)
        est_vi_dur = (words / 3.05) + (n_pauses * 0.22)
        target_budget = max(acoustic.duration_s * 0.90, 0.72)
        ratio = est_vi_dur / target_budget
        if ratio > 1.02:
            desired = max(base, min(ratio, 1.44))
        elif ratio < 0.68:
            desired = max(0.95, base * 0.94)
        else:
            desired = base
        if backlog >= 2:
            desired *= 1.12
        elif backlog == 1:
            desired *= 1.05
        return float(np.clip(desired, 0.92, 1.46))

    def _profile_and_embed_sync(self, audio: np.ndarray) -> tuple[AcousticProfile, Optional[np.ndarray]]:
        """Read-only CPU feature extraction run concurrently with Metal GPU ASR (zero state mutation)."""
        acoustic = analyze_utterance(audio, 16000)
        if not self.config.speaker_tracking:
            return acoustic, None
        emb = self.speakers.extract_embedding(audio, acoustic)
        return acoustic, emb

    async def _run_stage1(self, chunk: UtteranceChunk, backlog: int) -> Optional[_Stage1Item]:
        t_start = time.time()
        audio = chunk.audio

        # Only pass previous prompt when recent (<8s), confident, and language is consistent
        now = time.time()
        prompt_to_use: Optional[str] = None
        if self._last_src_prompt and (now - self._last_src_time) < 8.0:
            if self.config.source_lang == "auto" or self.config.source_lang == self._last_src_lang:
                prompt_to_use = self._last_src_prompt

        async def _do_asr() -> ASRResult:
            async with self._asr_lock:
                return await asyncio.to_thread(
                    self.asr.transcribe,
                    audio,
                    self.config.source_lang,
                    prompt_to_use,
                    self.config.whisper_model,
                )

        # Run GPU ASR concurrently with read-only CPU Acoustic Analysis + Neural Speaker Embedding!
        (acoustic, emb), asr_res = await asyncio.gather(
            asyncio.to_thread(self._profile_and_embed_sync, audio),
            _do_asr(),
        )

        # Gate BEFORE mutating SpeakerTracker: music/noise/hallucinations must NEVER enroll ghost characters
        # or pollute real character voiceprints / addressee turn history!
        if not asr_res.text or asr_res.is_hallucination:
            return None

        spk_match: Optional[SpeakerMatch] = None
        if self.config.speaker_tracking and emb is not None:
            avail = self.tts.list_voice_ids(self.config.tts_engine)
            spk_match = self.speakers.match_or_enroll(
                emb=emb,
                acoustic=acoustic,
                tts_engine=self.config.tts_engine,
                available_voices=avail,
            )

        self._last_src_prompt = asr_res.text if asr_res.confidence >= 0.58 else ""
        self._last_src_lang = asr_res.language
        self._last_src_time = time.time()

        if spk_match is not None and spk_match.is_new and self._on_cast_change is not None:
            try:
                await self._on_cast_change()
            except Exception:
                pass

        return _Stage1Item(
            t_start=t_start,
            audio=audio,
            acoustic=acoustic,
            asr_res=asr_res,
            speaker_match=spk_match,
            backlog=backlog,
        )

    async def _run_stage2(self, item: _Stage1Item) -> Optional[DubbedUtterance]:
        acoustic = item.acoustic
        asr_res = item.asr_res
        spk_match = item.speaker_match

        if spk_match is not None:
            prof = spk_match.profile
            speaker_id = prof.speaker_id
            speaker_name = prof.name
            speaker_color = prof.color
            speaker_gender = prof.gender
            speaker_sim = spk_match.similarity
            pinned_voice: Optional[str] = prof.voice_id
            pitch_offset_st = prof.pitch_offset_st
            addressee_id = spk_match.addressee_id
            addressee_name = spk_match.addressee_name
            addressee_gender = spk_match.addressee_gender
            manual_self = prof.pronoun_self
            manual_addr = prof.pronoun_addr
        else:
            speaker_id = "spk_1"
            speaker_name = "NV1"
            speaker_color = "#38bdf8"
            speaker_gender = acoustic.gender if acoustic.gender in ("male", "female") else "female"
            speaker_sim = 1.0
            pinned_voice = None
            pitch_offset_st = 0.0
            addressee_id = None
            addressee_name = None
            addressee_gender = None
            manual_self = ""
            manual_addr = ""

        # Sync acoustic gender to the tracked character's stabilized gender so prosody matches the character!
        acoustic_for_tts = AcousticProfile(
            duration_s=acoustic.duration_s,
            rms_db=acoustic.rms_db,
            peak_db=acoustic.peak_db,
            dynamic_range_db=acoustic.dynamic_range_db,
            f0_median_hz=acoustic.f0_median_hz,
            f0_std_hz=acoustic.f0_std_hz,
            voiced_ratio=acoustic.voiced_ratio,
            speech_rate_wps=acoustic.speech_rate_wps,
            gender=speaker_gender,
            acoustic_emotion=acoustic.acoustic_emotion,
            energy_norm=acoustic.energy_norm,
        )

        # 3. Context-Aware Relationship Translation + Emotion Fusion
        tr_res = await self.translator.translate(
            text=asr_res.text,
            source_lang=asr_res.language,
            acoustic=acoustic_for_tts,
            engine=self.config.translator_engine,
            ollama_model=self.config.ollama_model,
            pronoun_style=self.config.pronoun_style,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            speaker_gender=speaker_gender,
            addressee_id=addressee_id,
            addressee_name=addressee_name,
            addressee_gender=addressee_gender,
            manual_pronoun_self=manual_self,
            manual_pronoun_addr=manual_addr,
        )
        if not tr_res.vi_text:
            return None

        # 4. Pinned-Voice Expressive Vietnamese TTS + <2ms In-Memory Cinema Prosody
        # Anti-lag age check: if utterance already waited >1.8s in queue during rapid fire, accelerate smoothly
        age_s = time.time() - item.t_start
        total_backlog = item.backlog + self._synth_queue.qsize()
        if age_s > 1.8:
            total_backlog = max(total_backlog, 2)
        target_speed = self._compute_sync_speed(tr_res.vi_text, acoustic_for_tts, total_backlog)
        max_dur_budget: Optional[float] = None
        if self.config.auto_time_sync:
            slack = 0.88 if total_backlog >= 2 else (0.92 if total_backlog == 1 else 0.96)
            max_dur_budget = max(acoustic_for_tts.duration_s * slack, 0.58)
        tts_res = await self.tts.synthesize(
            vi_text=tr_res.vi_text,
            emotion=tr_res.emotion,
            inline_cue=tr_res.inline_cue,
            acoustic=acoustic_for_tts,
            engine=self.config.tts_engine,
            voice_mode=self.config.voice_mode,
            emotion_intensity=self.config.emotion_intensity,
            target_speed=target_speed,
            volume_scale=self.config.dub_volume,
            voicestudio_url=self.config.voicestudio_url,
            voicestudio_clone_actor=self.config.voicestudio_clone_actor,
            ref_audio_16k=item.audio,
            pinned_voice=pinned_voice,
            pitch_offset_st=pitch_offset_st,
            nano_steps=self.config.tts_nano_steps,
            max_duration_s=max_dur_budget,
        )

        self._seq += 1
        total_ms = int((time.time() - item.t_start) * 1000)
        return DubbedUtterance(
            seq=self._seq,
            source_lang=asr_res.language,
            source_text=asr_res.text,
            vi_text=tr_res.vi_text,
            emotion=tr_res.emotion,
            emotion_vi=EMOTION_LABELS_VI.get(tr_res.emotion, "Tự nhiên"),
            gender=speaker_gender,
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
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            speaker_color=speaker_color,
            speaker_similarity=speaker_sim,
            pronoun_pair=tr_res.pronoun_pair,
        )

    def _split_chunk_turns(self, chunk: UtteranceChunk) -> list[UtteranceChunk]:
        if not self.config.speaker_tracking or chunk.duration_s < 1.25:
            return [chunk]
        sub_wavs = self.speakers.split_turn_changes(chunk.audio)
        if len(sub_wavs) <= 1:
            return [chunk]
        return [
            UtteranceChunk(audio=w, duration_s=len(w) / 16000.0, is_forced_split=chunk.is_forced_split)
            for w in sub_wavs
            if len(w) >= int(16000 * 0.40)
        ] or [chunk]

    async def process_utterance_multi(self, chunk: UtteranceChunk, backlog: int = 0) -> list[DubbedUtterance]:
        sub_chunks = await asyncio.to_thread(self._split_chunk_turns, chunk)
        outputs: list[DubbedUtterance] = []
        for idx, sub in enumerate(sub_chunks):
            eff_backlog = backlog + max(len(sub_chunks) - 1 - idx, 0)
            stage1 = await self._run_stage1(sub, backlog=eff_backlog)
            if stage1 is not None:
                utt = await self._run_stage2(stage1)
                if utt is not None:
                    outputs.append(utt)
        return outputs

    async def process_utterance(self, chunk: UtteranceChunk, backlog: int = 0) -> Optional[DubbedUtterance]:
        stage1 = await self._run_stage1(chunk, backlog=backlog)
        if stage1 is None:
            return None
        return await self._run_stage2(stage1)

    async def _asr_worker_loop(self) -> None:
        while self._running:
            try:
                chunk = await self._raw_queue.get()
                self._stage1_busy = True
                try:
                    sub_chunks = await asyncio.to_thread(self._split_chunk_turns, chunk)
                    for idx, sub in enumerate(sub_chunks):
                        if not self._running:
                            break
                        backlog = self._raw_queue.qsize() + max(len(sub_chunks) - 1 - idx, 0)
                        item = await self._run_stage1(sub, backlog=backlog)
                        if item is not None and self._running:
                            if self._synth_queue.full():
                                try:
                                    self._synth_queue.get_nowait()
                                except asyncio.QueueEmpty:
                                    pass
                            await self._synth_queue.put(item)
                finally:
                    self._stage1_busy = False
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[VibeDub Stage1 ASR] Error: {exc}", flush=True)

    async def _synth_worker_loop(self) -> None:
        while self._running:
            try:
                item = await self._synth_queue.get()
                self._stage2_busy = True
                try:
                    result = await self._run_stage2(item)
                    if result is not None and self._on_result is not None and self._running:
                        await self._on_result(result)
                finally:
                    self._stage2_busy = False
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[VibeDub Stage2 Synth] Error: {exc}", flush=True)
