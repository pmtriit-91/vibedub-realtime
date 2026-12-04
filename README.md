# VibeDub v3 — Realtime Multilingual Movie Translator & Expressive Vietnamese Dubber

100% free, local-first macOS (Apple Silicon) desktop app that translates and dubs **any video or movie** in real time — web browsers (Chrome, Safari, Firefox, YouTube, Netflix, bilibili, VK) and local players (VLC, IINA, QuickTime, MPV) — from **English, Chinese, Japanese, and Russian → expressive Vietnamese**.

## What's New in v3

- **2–4x Lower End-to-End Latency (~0.5–1.0s):**
  - CoreAudio Tap streams **32ms** (`512`-sample) chunks (down from 128ms).
  - Adaptive **Silero VAD v5** flushes at 240ms (or 160ms on longer utterances) + 2-stage overlapped async pipeline (ASR + neural speaker embedding run in parallel with Translate + TTS).
  - Pure in-memory **SciPy + libsoxr** 48kHz cinema prosody DSP (~2ms vs 90ms FFmpeg subprocess) + 4-step VieNeu flow-matching (~125ms).
  - 1-click **Latency Presets**: `⚡ Ultra Fast (~0.5s)`, `⚖ Balanced (~0.9s)`, `🎯 High Accuracy`.
- **Persistent Multi-Character Speaker Tracking & Voice Pinning:**
  - Local 192-dim ONNX neural x-vector voiceprint (`speaker_encoder.onnx`, ~19ms CPU) + strict cross-gender separation so Male A is never assigned Female B's voice.
  - Automatically assigns each detected character (`NV1`, `NV2`, `NV3`, ...) a **unique, pinned Vietnamese voice** that never switches when emotions change.
  - **Live Cast Panel ("Dàn nhân vật & Ghim giọng"):** Rename characters, toggle gender, pin any Vietnamese voice, lock character pronouns, preview voice, merge split speakers, or reset for a new movie.
- **Context-Aware Translation & Consistent Japanese/Multilingual Pronouns:**
  - Persistent directed **Relationship Tracker** detects Japanese/Chinese/Russian/English kinship cues (`お兄ちゃん`, `先輩`, `俺/私`, `哥哥`, `姐姐`, ...) and locks reciprocal Vietnamese pronoun pairs (`Anh ↔ Em`, `Chị ↔ Em`, `Mình ↔ Cậu`, `Tao ↔ Mày`, `Con ↔ Bố/Mẹ`) across the entire scene without flip-flopping.
  - Japanese cinema idiom naturalization (`ふざけるな`, `お疲れ様`, `大丈夫か`, `嘘だろ`, `君のことが好き`, ...) + Vietnamese compound-word protection (`bạn thân`, `một mình`, `chúng tôi`, `anh ấy`).

## Core Features

- **System-wide or per-app audio capture (no BlackHole / virtual driver needed):** Native Swift `CoreAudio Process Tap` excludes VibeDub's own PID automatically (zero echo loop).
- **Cinema Auto-Ducking:** Smoothly lowers original video audio (default 25%) while Vietnamese dubbing speaks and restores 100% during music/action scenes.
- **Always-on-top Fullscreen Subtitle HUD:** Translucent native `NSPanel` floating over fullscreen videos with character color badges, click-through lock, and drag positioning.
- **100% Free Local AI Stack:** `Silero VAD v5` (ONNX) + `MLX Whisper` (Metal GPU) + `OnnxSpeakerEncoder` (192-d x-vector) + `VieNeu-TTS v3` (local Vietnamese neural voices) + optional `VoiceStudio (:3900)` / `Ollama` / `Edge Neural TTS`.

## Requirements

- macOS 14.2+ on Apple Silicon (M1/M2/M3/M4)
- Xcode Command Line Tools (`swiftc`), `ffmpeg`, `uv` (or Python 3.12)

## Setup & Build

```bash
# 1. Create Python 3.12 venv and install dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Compile native macOS VibeDub.app
bash native/build_app.sh

# 3. Launch VibeDub
open VibeDub.app
```

> On first run, allow **System Audio Recording Only** permission for `VibeDub` in *System Settings → Privacy & Security*.

## Tests

```bash
# v3 real-world stress suite: BGM-immune single-speaker stability, 3-speaker separation, JA pro-drop scene, OST VAD flush
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v3_stress

# v2 feature tests: 3-character speaker tracking, voice pinning, JA Anh<->Em pronouns, Cast API, latency
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v2_features

# End-to-end streaming test across all 4 languages (EN, ZH, JA, RU -> VI 48kHz WAV)
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_pipeline_e2e

# HTTP API + binary WebSocket (/ws/audio) integration test
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_server_ws
```

Xem hướng dẫn tiếng Việt chi tiết tại [HUONG_DAN_SU_DUNG.md](HUONG_DAN_SU_DUNG.md).
