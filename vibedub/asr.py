from __future__ import annotations

import gc
import os
import re
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


@dataclass
class ASRResult:
    text: str
    language: str
    confidence: float
    latency_s: float
    is_hallucination: bool = False


# Common Whisper silence/music hallucinations across EN, ZH, JA, RU, VI
_HALLUCINATION_PATTERNS = [
    r"^\s*(thank you( very much)?( for watching)?|thanks for watching|please subscribe|like and subscribe|subtitles? by|captions? by|amara\.org|music|applause|laughter|you|bye)\W*$",
    r"^\s*(ご視聴ありがとうございました|チャンネル登録お願いします|チャンネル登録よろしく|字幕|おやすみなさい|お疲れ様でした|最後までご視聴|ん+|あ+)\W*$",
    r"^\s*(谢谢观看|感谢收看|请订阅|字幕由|优优独播剧场|中文字幕|谢谢大家|请不吝点赞|字幕组|请点赞)\W*$",
    r"^\s*(спасибо за просмотр|подписывайтесь на канал|продолжение следует|субтитры создавал|субтитры сделал|редактор субтитров)\W*$",
    r"^\s*(cảm ơn các bạn đã xem|hãy đăng ký kênh|phụ đề bởi)\W*$",
    r"^\s*[\.\,\!\?\-\_\~\s♪♫\[\]\(\)「」『』、。！？]+$",
]
_HALLUCINATION_RES = [re.compile(p, re.IGNORECASE) for p in _HALLUCINATION_PATTERNS]

_SUPPORTED_LANGS = {"en", "zh", "ja", "ru", "vi", "ko", "fr", "de", "es"}


def _is_repetitive_loop(text: str) -> bool:
    """Detect Whisper stuck-decoder loops like 'no no no no no no' or 'ああああああ'."""
    t = text.strip()
    if len(t) < 6:
        return False
    compact = t.replace(" ", "").replace("、", "").replace(",", "")
    if len(set(compact)) <= 2 and len(compact) >= 8:
        return True
    words = t.lower().split()
    if len(words) >= 6:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.25:
            return True
    return False


def _is_hallucination(text: str, no_speech_prob: float, compression_ratio: float) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    if no_speech_prob > 0.75 and len(cleaned) < 25:
        return True
    if compression_ratio > 2.55:
        return True
    if _is_repetitive_loop(cleaned):
        return True
    for rx in _HALLUCINATION_RES:
        if rx.match(cleaned):
            return True
    return False


class MLXWhisperASR:
    """
    Ultra-fast Apple Silicon MLX Whisper ASR supporting EN, ZH, JA, RU (+ auto-detect).
    v2: Direct Metal GPU decoding with automatic model eviction & cache cleanup when switching models.
    """

    def __init__(self, model_repo: str = "mlx-community/whisper-small-mlx") -> None:
        self.model_repo = model_repo
        self._ready = False
        self._model = None
        self._loaded_repo: Optional[str] = None

    @property
    def is_ready(self) -> bool:
        return self._ready

    def _ensure_model(self, model_repo: Optional[str] = None):
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder

        repo = model_repo or self.model_repo
        if self._model is None or self._loaded_repo != repo:
            # Evict previous model from unified Apple Silicon GPU memory before loading another
            if self._model is not None and self._loaded_repo != repo:
                self._model = None
                try:
                    ModelHolder.model = None
                    ModelHolder.model_path = None
                except Exception:
                    pass
                gc.collect()
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()

            self._model = ModelHolder.get_model(repo, mx.float16)
            mx.eval(self._model.parameters())
            self._loaded_repo = repo
            self.model_repo = repo
        return self._model

    def warmup(self, model_repo: Optional[str] = None) -> float:
        import mlx.core as mx
        from mlx_whisper.audio import log_mel_spectrogram, pad_or_trim
        from mlx_whisper.decoding import DecodingOptions, decode

        t0 = time.time()
        model = self._ensure_model(model_repo)
        silent = np.zeros(16000, dtype=np.float32)
        mel = pad_or_trim(log_mel_spectrogram(silent, n_mels=model.dims.n_mels), 3000, axis=-2).astype(mx.float16)
        _ = decode(model, mel, DecodingOptions(temperature=0.0, fp16=True, without_timestamps=True))
        self._ready = True
        return time.time() - t0

    def transcribe(
        self,
        audio_16k: np.ndarray,
        source_lang: str = "auto",
        initial_prompt: Optional[str] = None,
        model_repo: Optional[str] = None,
    ) -> ASRResult:
        import mlx.core as mx
        from mlx_whisper.audio import log_mel_spectrogram, pad_or_trim
        from mlx_whisper.decoding import DecodingOptions, decode

        model = self._ensure_model(model_repo)

        if audio_16k.ndim > 1:
            audio_16k = np.mean(audio_16k, axis=-1)
        audio = audio_16k.astype(np.float32, copy=False)

        # Gentle normalization for whispered movie lines
        peak = float(np.max(np.abs(audio)) + 1e-9)
        if 0.005 < peak < 0.18:
            gain = min(0.35 / peak, 6.0)
            audio = np.clip(audio * gain, -1.0, 1.0)

        t0 = time.time()
        mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels)
        mel = pad_or_trim(mel, 3000, axis=-2).astype(mx.float16)

        opts = DecodingOptions(
            task="transcribe",
            language=None if (not source_lang or source_lang == "auto") else source_lang,
            temperature=0.0,
            fp16=True,
            without_timestamps=True,
            prompt=initial_prompt[-90:] if initial_prompt else None,
        )
        res = decode(model, mel, opts)
        latency = time.time() - t0

        text = (res.text or "").strip()
        lang = (res.language or (source_lang if source_lang != "auto" else "en")).lower()
        if lang not in _SUPPORTED_LANGS:
            lang = "en"

        no_speech_prob = float(getattr(res, "no_speech_prob", 0.0))
        comp_ratio = float(getattr(res, "compression_ratio", 1.0))
        avg_logprob = float(getattr(res, "avg_logprob", -0.4))

        hallucinated = _is_hallucination(text, no_speech_prob, comp_ratio)
        confidence = float(np.clip(np.exp(avg_logprob), 0.0, 1.0))

        return ASRResult(
            text="" if hallucinated else text,
            language=lang,
            confidence=round(confidence, 2),
            latency_s=round(latency, 3),
            is_hallucination=hallucinated,
        )
