from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

import numpy as np

from .asr import ASRResult, MLXWhisperASR
from .audio_analysis import AcousticProfile, analyze_utterance
from .config import DubConfig, EMOTION_LABELS_VI
from .rate_estimator import estimate_rate_details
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
    streamed_to_native: bool = False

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

        self._raw_queue: asyncio.Queue[UtteranceChunk] = asyncio.Queue(maxsize=6)
        self._synth_queue: asyncio.Queue[_Stage1Item] = asyncio.Queue(maxsize=6)
        self._asr_lock = asyncio.Lock()
        self._asr_task: Optional[asyncio.Task] = None
        self._synth_task: Optional[asyncio.Task] = None
        self._on_result: Optional[Callable[[DubbedUtterance], Awaitable[None]]] = None
        self._on_stream_chunk: Optional[Callable[[dict, bytes, bool], Awaitable[bool]]] = None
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

    def set_stream_chunk_callback(self, cb: Optional[Callable[[dict, bytes, bool], Awaitable[bool]]]) -> None:
        self._on_stream_chunk = cb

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

        await _emit("Đang nạp giọng lồng tiếng Việt 48kHz Studio (VieNeu-TTS v3 Turbo Local)...")
        tts_t, _ = await asyncio.gather(
            asyncio.to_thread(self.tts.warmup, self.config.tts_engine, threads=self.config.tts_turbo_threads),
            self.translator.warmup(),
        )

        self._ready = True
        await _emit("Sẵn sàng lồng tiếng VOD Zero-Delay v5.0 (48kHz Studio · DB-First · Bám vai)!")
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

    def _enqueue_or_coalesce_raw(self, ch: UtteranceChunk) -> None:
        """
        v4.0 Clause-Safe Queue Coalescer:
        Under heavy Livestream bursts, merge adjacent short utterances instead of dropping dialogue!
        """
        if not self._raw_queue.full():
            try:
                self._raw_queue.put_nowait(ch)
                return
            except asyncio.QueueFull:
                pass

        drained: list[UtteranceChunk] = []
        while not self._raw_queue.empty():
            try:
                drained.append(self._raw_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        drained.append(ch)

        # Merge the earliest pair whose combined duration <= 5.6s
        merged_any = False
        compact: list[UtteranceChunk] = []
        i = 0
        gap = np.zeros(int(16000 * 0.06), dtype=np.float32)
        while i < len(drained):
            if (
                not merged_any
                and i + 1 < len(drained)
                and (drained[i].duration_s + drained[i + 1].duration_s) <= 5.6
            ):
                comb_audio = np.concatenate([drained[i].audio, gap, drained[i + 1].audio])
                compact.append(
                    UtteranceChunk(
                        audio=comb_audio,
                        duration_s=len(comb_audio) / 16000.0,
                        is_forced_split=drained[i + 1].is_forced_split,
                        start_sample=drained[i].start_sample,
                        end_sample=drained[i + 1].end_sample,
                        speech_onset_sample=drained[i].speech_onset_sample,
                    )
                )
                merged_any = True
                i += 2
            else:
                compact.append(drained[i])
                i += 1

        if len(compact) > self._raw_queue.maxsize:
            compact = compact[-self._raw_queue.maxsize :]
        for item in compact:
            try:
                self._raw_queue.put_nowait(item)
            except asyncio.QueueFull:
                break

    def feed_pcm_16k(self, pcm_f32: np.ndarray) -> tuple[float, float]:
        """Feed live 16kHz float32 mono PCM. Returns (rms_level, vad_prob)."""
        if pcm_f32.size == 0:
            return 0.0, 0.0
        rms = float(np.sqrt(np.mean(pcm_f32 * pcm_f32)))
        if not self._running:
            return rms, 0.0

        chunks = self.vad.feed(pcm_f32)
        for ch in chunks:
            self._enqueue_or_coalesce_raw(ch)
        return rms, self.vad.last_speech_prob

    def feed_pcm_16k_ex(self, pcm_f32: np.ndarray) -> tuple[float, float, bool, bool]:
        """Extended feed returning `(rms, vad_prob, in_speech, speech_started_now)` for 32ms vocal cut."""
        rms, prob = self.feed_pcm_16k(pcm_f32)
        return rms, prob, self.vad.in_speech, self.vad.speech_started_in_last_feed

    def _compute_sync_speed(
        self,
        vi_text: str,
        acoustic: AcousticProfile,
        backlog: int,
        source_text: str = "",
        slot_budget_s: Optional[float] = None,
        voice_id: Optional[str] = None,
    ) -> float:
        base = float(self.config.speech_speed_base)
        if not self.config.auto_time_sync:
            return base
        words = max(len(vi_text.split()), 1)
        if words <= 3 and backlog == 0:
            return min(base, 1.00)
        seg_dur = float(slot_budget_s) if (slot_budget_s is not None and slot_budget_s > 0.40) else max(acoustic.duration_s, 0.72)
        syl_rate = (
            self.tts.get_voice_syl_per_sec(voice_id, default=3.95)
            if voice_id
            else (4.10 if self.config.tts_engine in ("vieneu_turbo", "vieneu_turbo_d3") else 3.35)
        )
        est = estimate_rate_details(
            translated_text=vi_text,
            segment_duration_seconds=seg_dur,
            source_text=source_text,
            base_speed_multiplier=base,
            enabled=True,
            syllables_per_second=syl_rate,
            chars_per_second=14.2,
            target_duration_ratio=0.94,
            backlog=backlog,
        )
        desired = est.speed_multiplier
        if backlog == 0 and est.speedup_percent == 0 and est.estimated_duration_seconds < est.target_duration_seconds * 0.68:
            desired = max(0.95, base * 0.96)
        return float(np.clip(desired, 0.88, 1.45))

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

        enrolled_names = [c["name"] for c in self.speakers.list_characters()]
        # 3. Context-Aware Relationship Translation + TermLedger Protection + Emotion Fusion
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
            enrolled_names=enrolled_names,
        )
        if not tr_res.vi_text:
            return None

        # 4. Pinned-Voice Expressive Vietnamese TTS + <2ms In-Memory Cinema Prosody
        # Anti-lag age check: if utterance already waited >1.8s in queue during rapid fire, accelerate smoothly
        age_s = time.time() - item.t_start
        total_backlog = item.backlog + self._synth_queue.qsize()
        if age_s > 1.8:
            total_backlog = max(total_backlog, 2)
        target_speed = self._compute_sync_speed(
            tr_res.vi_text, acoustic_for_tts, total_backlog, source_text=asr_res.text
        )
        max_dur_budget: Optional[float] = None
        if self.config.auto_time_sync:
            slack = 0.88 if total_backlog >= 2 else (0.92 if total_backlog == 1 else 0.96)
            max_dur_budget = max(acoustic_for_tts.duration_s * slack, 0.58)
        # v5.0: NEVER silently downgrade `vieneu_turbo -> vieneu_nano (steps=3)` mid-movie!
        # Character voice timbre stays 100% locked across the entire movie/session.
        eff_tts_engine = self.config.tts_engine
        eff_nano_steps = self.config.tts_nano_steps

        # Live Clause-Streaming path: when running Live Tap with VieNeu v3 Turbo (or custom streaming backend)
        use_live_stream = (
            self._running
            and self._on_stream_chunk is not None
            and self.config.voice_mode != "clone_actor"
            and (eff_tts_engine == "vieneu_turbo" or eff_tts_engine in self.tts._custom_stream_backends)
        )
        if use_live_stream:
            import io
            import soundfile as sf

            self._seq += 1
            cur_seq = self._seq
            pcm_parts: list[np.ndarray] = []
            first_ttfa_ms = 0
            total_ttfa_ms = 0
            stream_sr = 48000
            voice_used = ""
            engine_used = eff_tts_engine
            any_sent_native = False
            t_tts0 = time.time()

            async for s_ch in self.tts.synthesize_stream(
                vi_text=tr_res.vi_text,
                emotion=tr_res.emotion,
                inline_cue=tr_res.inline_cue,
                acoustic=acoustic_for_tts,
                engine=eff_tts_engine,
                voice_mode=self.config.voice_mode,
                emotion_intensity=self.config.emotion_intensity,
                target_speed=target_speed,
                volume_scale=self.config.dub_volume,
                pinned_voice=pinned_voice,
                pitch_offset_st=pitch_offset_st,
                nano_steps=eff_nano_steps,
                backlog=total_backlog,
                allow_backlog_downgrade=False,
            ):
                if not self._running:
                    return None
                stream_sr = s_ch.sample_rate
                voice_used = s_ch.voice_used
                engine_used = s_ch.engine_used
                arr_c, _ = sf.read(io.BytesIO(s_ch.wav_bytes), dtype="float32")
                pcm_parts.append(np.asarray(arr_c, dtype=np.float32))
                if s_ch.is_first:
                    first_ttfa_ms = int(s_ch.ttfa_s * 1000)
                    total_ttfa_ms = int((time.time() - item.t_start) * 1000)
                stream_meta = {
                    "type": "subtitle" if s_ch.is_first else "stream_subchunk",
                    "seq": cur_seq,
                    "source_lang": asr_res.language,
                    "source_text": asr_res.text,
                    "vi_text": tr_res.vi_text,
                    "emotion": tr_res.emotion,
                    "emotion_vi": EMOTION_LABELS_VI.get(tr_res.emotion, "Tự nhiên"),
                    "gender": speaker_gender,
                    "voice_used": voice_used,
                    "tts_engine": engine_used,
                    "translator_engine": tr_res.engine_used,
                    "audio_duration_s": max(len(tr_res.vi_text.split()) / 3.2, s_ch.duration_s),
                    "asr_ms": int(asr_res.latency_s * 1000),
                    "translate_ms": int(tr_res.latency_s * 1000),
                    "tts_ms": first_ttfa_ms,
                    "total_ms": total_ttfa_ms,
                    "timestamp": time.time(),
                    "speaker_id": speaker_id,
                    "speaker_name": speaker_name,
                    "speaker_color": speaker_color,
                    "speaker_similarity": speaker_sim,
                    "pronoun_pair": tr_res.pronoun_pair,
                }
                sent_ok = await self._on_stream_chunk(stream_meta, s_ch.wav_bytes, s_ch.is_first)
                if sent_ok:
                    any_sent_native = True

            if pcm_parts:
                full_pcm = np.concatenate(pcm_parts) if len(pcm_parts) > 1 else pcm_parts[0]
                full_buf = io.BytesIO()
                sf.write(full_buf, full_pcm, stream_sr, format="WAV", subtype="PCM_16")
                full_wav = full_buf.getvalue()
                full_dur = round(len(full_pcm) / float(stream_sr), 2)
                return DubbedUtterance(
                    seq=cur_seq,
                    source_lang=asr_res.language,
                    source_text=asr_res.text,
                    vi_text=tr_res.vi_text,
                    emotion=tr_res.emotion,
                    emotion_vi=EMOTION_LABELS_VI.get(tr_res.emotion, "Tự nhiên"),
                    gender=speaker_gender,
                    voice_used=voice_used,
                    tts_engine=engine_used,
                    translator_engine=tr_res.engine_used,
                    wav_bytes=full_wav,
                    sample_rate=stream_sr,
                    audio_duration_s=full_dur,
                    asr_ms=int(asr_res.latency_s * 1000),
                    translate_ms=int(tr_res.latency_s * 1000),
                    tts_ms=first_ttfa_ms or int((time.time() - t_tts0) * 1000),
                    total_ms=total_ttfa_ms or int((time.time() - item.t_start) * 1000),
                    timestamp=time.time(),
                    speaker_id=speaker_id,
                    speaker_name=speaker_name,
                    speaker_color=speaker_color,
                    speaker_similarity=speaker_sim,
                    pronoun_pair=tr_res.pronoun_pair,
                    streamed_to_native=any_sent_native,
                )

        tts_res = await self.tts.synthesize(
            vi_text=tr_res.vi_text,
            emotion=tr_res.emotion,
            inline_cue=tr_res.inline_cue,
            acoustic=acoustic_for_tts,
            engine=eff_tts_engine,
            voice_mode=self.config.voice_mode,
            emotion_intensity=self.config.emotion_intensity,
            target_speed=target_speed,
            volume_scale=self.config.dub_volume,
            voicestudio_url=self.config.voicestudio_url,
            voicestudio_clone_actor=self.config.voicestudio_clone_actor,
            ref_audio_16k=item.audio,
            pinned_voice=pinned_voice,
            pitch_offset_st=pitch_offset_st,
            nano_steps=eff_nano_steps,
            max_duration_s=max_dur_budget,
            turbo_temperature=self.config.tts_turbo_temperature,
            allow_d3_download=self.config.tts_blaze_d3_opt_in,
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

    def _enqueue_or_coalesce_synth(self, item: _Stage1Item) -> None:
        """Merge consecutive same-speaker clauses in `_synth_queue` instead of dropping turns."""
        if not self._synth_queue.full():
            try:
                self._synth_queue.put_nowait(item)
                return
            except asyncio.QueueFull:
                pass

        waiting: list[_Stage1Item] = []
        while not self._synth_queue.empty():
            try:
                waiting.append(self._synth_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        waiting.append(item)

        merged_once = False
        out: list[_Stage1Item] = []
        i = 0
        while i < len(waiting):
            if i + 1 < len(waiting) and not merged_once:
                a, b = waiting[i], waiting[i + 1]
                sid_a = a.speaker_match.profile.speaker_id if a.speaker_match else "spk_1"
                sid_b = b.speaker_match.profile.speaker_id if b.speaker_match else "spk_1"
                if sid_a == sid_b and a.asr_res.language == b.asr_res.language and (a.acoustic.duration_s + b.acoustic.duration_s) <= 6.2:
                    sep = "" if a.asr_res.language in ("ja", "zh") else " "
                    comb_txt = f"{a.asr_res.text.strip()}{sep}{b.asr_res.text.strip()}"
                    comb_ac = AcousticProfile(
                        duration_s=a.acoustic.duration_s + b.acoustic.duration_s,
                        rms_db=max(a.acoustic.rms_db, b.acoustic.rms_db),
                        peak_db=max(a.acoustic.peak_db, b.acoustic.peak_db),
                        dynamic_range_db=max(a.acoustic.dynamic_range_db, b.acoustic.dynamic_range_db),
                        f0_median_hz=a.acoustic.f0_median_hz or b.acoustic.f0_median_hz,
                        f0_std_hz=max(a.acoustic.f0_std_hz, b.acoustic.f0_std_hz),
                        voiced_ratio=0.5 * (a.acoustic.voiced_ratio + b.acoustic.voiced_ratio),
                        speech_rate_wps=0.5 * (a.acoustic.speech_rate_wps + b.acoustic.speech_rate_wps),
                        gender=a.acoustic.gender,
                        acoustic_emotion=b.acoustic.acoustic_emotion if b.acoustic.acoustic_emotion != "neutral" else a.acoustic.acoustic_emotion,
                        energy_norm=max(a.acoustic.energy_norm, b.acoustic.energy_norm),
                    )
                    comb_asr = ASRResult(
                        text=comb_txt,
                        language=a.asr_res.language,
                        confidence=min(a.asr_res.confidence, b.asr_res.confidence),
                        latency_s=a.asr_res.latency_s + b.asr_res.latency_s,
                        is_hallucination=False,
                    )
                    out.append(
                        _Stage1Item(
                            t_start=a.t_start,
                            audio=np.concatenate([a.audio, b.audio]),
                            acoustic=comb_ac,
                            asr_res=comb_asr,
                            speaker_match=b.speaker_match or a.speaker_match,
                            backlog=max(a.backlog, b.backlog),
                        )
                    )
                    merged_once = True
                    i += 2
                    continue
            out.append(waiting[i])
            i += 1

        if len(out) > self._synth_queue.maxsize:
            out = out[-self._synth_queue.maxsize :]
        for x in out:
            try:
                self._synth_queue.put_nowait(x)
            except asyncio.QueueFull:
                break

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
                            self._enqueue_or_coalesce_synth(item)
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
                # Opportunistically coalesce if an immediate same-speaker short clause is already queued right behind
                if not self._synth_queue.empty():
                    nxt = self._synth_queue.get_nowait()
                    sid_a = item.speaker_match.profile.speaker_id if item.speaker_match else "spk_1"
                    sid_b = nxt.speaker_match.profile.speaker_id if nxt.speaker_match else "spk_1"
                    if (
                        sid_a == sid_b
                        and item.asr_res.language == nxt.asr_res.language
                        and (item.acoustic.duration_s + nxt.acoustic.duration_s) <= 4.4
                    ):
                        sep = "" if item.asr_res.language in ("ja", "zh") else " "
                        item = _Stage1Item(
                            t_start=item.t_start,
                            audio=np.concatenate([item.audio, nxt.audio]),
                            acoustic=AcousticProfile(
                                duration_s=item.acoustic.duration_s + nxt.acoustic.duration_s,
                                rms_db=max(item.acoustic.rms_db, nxt.acoustic.rms_db),
                                peak_db=max(item.acoustic.peak_db, nxt.acoustic.peak_db),
                                dynamic_range_db=max(item.acoustic.dynamic_range_db, nxt.acoustic.dynamic_range_db),
                                f0_median_hz=item.acoustic.f0_median_hz or nxt.acoustic.f0_median_hz,
                                f0_std_hz=max(item.acoustic.f0_std_hz, nxt.acoustic.f0_std_hz),
                                voiced_ratio=0.5 * (item.acoustic.voiced_ratio + nxt.acoustic.voiced_ratio),
                                speech_rate_wps=0.5 * (item.acoustic.speech_rate_wps + nxt.acoustic.speech_rate_wps),
                                gender=item.acoustic.gender,
                                acoustic_emotion=nxt.acoustic.acoustic_emotion if nxt.acoustic.acoustic_emotion != "neutral" else item.acoustic.acoustic_emotion,
                                energy_norm=max(item.acoustic.energy_norm, nxt.acoustic.energy_norm),
                            ),
                            asr_res=ASRResult(
                                text=f"{item.asr_res.text.strip()}{sep}{nxt.asr_res.text.strip()}",
                                language=item.asr_res.language,
                                confidence=min(item.asr_res.confidence, nxt.asr_res.confidence),
                                latency_s=item.asr_res.latency_s + nxt.asr_res.latency_s,
                                is_hallucination=False,
                            ),
                            speaker_match=nxt.speaker_match or item.speaker_match,
                            backlog=max(item.backlog, nxt.backlog),
                        )
                    else:
                        # Put `nxt` back at the front cleanly
                        rest: list[_Stage1Item] = [nxt]
                        while not self._synth_queue.empty():
                            rest.append(self._synth_queue.get_nowait())
                        for r_it in rest:
                            self._synth_queue.put_nowait(r_it)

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
