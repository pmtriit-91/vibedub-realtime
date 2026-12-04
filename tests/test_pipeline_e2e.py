from __future__ import annotations

import asyncio
import io
import os
import re
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf

from vibedub.config import DubConfig
from vibedub.pipeline import DubbedUtterance, RealtimeDubPipeline

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

TEST_CASES = [
    ("en", "Samantha", "Don't you dare walk away from me! After everything I did for you!"),
    ("zh", "Tingting", "别怕，有我在，谁也伤不了你。"),
    ("ja", "Kyoko", "ふざけるな！今すぐここを出て行け！"),
    ("ru", "Milena", "Тихо, слышишь? Кто-то идет за нами."),
]

FOREIGN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\u0400-\u04ff]")


def synthesize_source_clip(voice: str, text: str) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
        aiff_path = tf.name
    try:
        subprocess.run(["say", "-v", voice, "-o", aiff_path, text], check=True)
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", aiff_path, "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
            capture_output=True,
            check=True,
        )
        audio, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32")
        assert sr == 16000
        # Pad 0.25s silence before and 0.65s silence after so Streaming VAD detects utterance cleanly
        pre = np.zeros(int(16000 * 0.25), dtype=np.float32)
        post = np.zeros(int(16000 * 0.65), dtype=np.float32)
        return np.concatenate([pre, np.asarray(audio, dtype=np.float32), post])
    finally:
        try:
            os.unlink(aiff_path)
        except OSError:
            pass


async def run_e2e():
    cfg = DubConfig(source_lang="auto", tts_engine="vieneu_nano", voice_mode="auto_gender")
    pipe = RealtimeDubPipeline(cfg)

    print("=== 1. Warming up AI Pipeline (MLX Whisper + VieNeu-TTS v3 Turbo 48kHz) ===")
    warm = await pipe.warmup()
    print(f"Warmup complete: {warm}")

    results: list[DubbedUtterance] = []
    done_event = asyncio.Event()

    async def on_result(utt: DubbedUtterance):
        results.append(utt)
        done_event.set()

    await pipe.start(on_result=on_result)

    print("\n=== 2. Running Streaming 4-Language E2E Test (EN / ZH / JA / RU -> Emotional VI) ===")
    for expected_lang, voice, src_text in TEST_CASES:
        prev_count = len(results)
        done_event.clear()
        pcm = synthesize_source_clip(voice, src_text)

        # Feed in realistic 2048-sample (128ms) WebSocket chunks just like CoreAudio Process Tap!
        t_feed_done = 0.0
        for start in range(0, len(pcm), 2048):
            pipe.feed_pcm_16k(pcm[start : start + 2048])
        t_feed_done = time.time()

        await asyncio.wait_for(done_event.wait(), timeout=20.0)
        # Drain any trailing multi-clause sub-chunk (e.g. "Тихо, | слышишь? Кто-то идет за нами.")
        while pipe.is_busy:
            await asyncio.sleep(0.04)

        turn_utts = results[prev_count:]
        assert len(turn_utts) >= 1
        combined_src = " ".join(u.source_text for u in turn_utts)
        combined_vi = " ".join(u.vi_text for u in turn_utts)
        utt = turn_utts[0]
        wall_ms = int((time.time() - t_feed_done) * 1000)

        # Validate output WAV audio across all emitted clauses
        for u in turn_utts:
            wav_audio, wav_sr = sf.read(io.BytesIO(u.wav_bytes), dtype="float32")
            rms = float(np.sqrt(np.mean(wav_audio * wav_audio)))
            assert u.source_lang == expected_lang, f"Expected lang {expected_lang}, got {u.source_lang}"
            assert not FOREIGN_RE.search(u.vi_text), f"Foreign script leaked into Vietnamese: {u.vi_text}"
            assert wav_sr == 48000, f"Expected 48000Hz WAV, got {wav_sr}"
            assert rms > 0.04, f"Generated audio is too quiet/crushed (rms={rms})"
            assert u.audio_duration_s > 0.45, f"Generated audio too short ({u.audio_duration_s}s)"

        wav_audio, wav_sr = sf.read(io.BytesIO(utt.wav_bytes), dtype="float32")
        rms = float(np.sqrt(np.mean(wav_audio * wav_audio)))

        print(
            f"\n[{expected_lang.upper()} -> VI ({len(turn_utts)} seg)] detected={utt.source_lang} | gender={utt.gender} | "
            f"emotion={utt.emotion} ({utt.emotion_vi}) | voice={utt.voice_used}\n"
            f"  SRC: {combined_src}\n"
            f"  VI : {combined_vi}\n"
            f"  WAV: {wav_sr}Hz, dur={utt.audio_duration_s}s, rms={rms:.4f}, size={len(utt.wav_bytes)}B\n"
            f"  LAT: total={utt.total_ms}ms (ASR={utt.asr_ms}ms, Translate={utt.translate_ms}ms, TTS={utt.tts_ms}ms, wall={wall_ms}ms)"
        )

        assert len(combined_vi) >= 8, f"Vietnamese translation too short: {combined_vi}"

    await pipe.close()
    print("\nALL 4 LANGUAGES (EN, ZH, JA, RU) PASSED E2E STREAMING DUBBING VERIFICATION!")


if __name__ == "__main__":
    asyncio.run(run_e2e())
