# VibeDub — Realtime Multilingual Movie Translator & Expressive Vietnamese Dubber

100% free, local-first macOS (Apple Silicon) desktop app that translates and dubs **any video or movie** in real time — web browsers (Chrome, Safari, Firefox, YouTube, Netflix, bilibili, VK) and local players (VLC, IINA, QuickTime, MPV) — from **English, Chinese, Japanese, and Russian → expressive Vietnamese**.

## Features

- **System-wide or per-app audio capture (no virtual driver / BlackHole needed):** Native Swift `CoreAudio Process Tap` excludes VibeDub's own PID automatically (zero echo feedback loop).
- **Cinema Auto-Ducking:** Smoothly lowers original video audio (default 25%) while Vietnamese dubbing speaks and restores 100% during music/action scenes.
- **Always-on-top Fullscreen Subtitle HUD:** Translucent native `NSPanel` floating over fullscreen videos with click-through lock and drag positioning.
- **100% Free Local AI Pipeline:**
  - **VAD:** Torch-free `Silero VAD v5` on ONNX Runtime (filters background music).
  - **Acoustic Speaker & Emotion Profiling:** Autocorrelation F0 pitch + RMS energy + speech tempo to auto-match Male/Female Vietnamese voices and vocal intensity.
  - **ASR:** Apple Silicon GPU `MLX Whisper` (`whisper-small-mlx` / `base` / `large-v3-turbo`) for EN / ZH / JA / RU + auto-detect.
  - **Film Dialogue Translation:** Fast natural Vietnamese cinema translator + pronoun style presets + optional local `Ollama` LLM mode.
  - **Expressive Vietnamese TTS:** `VieNeu-TTS v3` local neural voices (North/Central/South Male & Female, storytelling/natural styles, zero-shot actor voice cloning) + cinema prosody EQ, plus built-in connectors for **VoiceStudio (`:3900` OmniVoice/CosyVoice)** and **Edge Neural TTS**.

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
# End-to-end streaming test across all 4 languages (EN, ZH, JA, RU -> VI 48kHz WAV)
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_pipeline_e2e

# HTTP API + binary WebSocket (/ws/audio) integration test
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_server_ws
```

Xem hướng dẫn tiếng Việt chi tiết tại [HUONG_DAN_SU_DUNG.md](HUONG_DAN_SU_DUNG.md).
