# VibeDub v4.0 — Zero-Delay Multi-Source Movie Translator & Expressive Vietnamese Dubber

100% free, local-first macOS (Apple Silicon) studio app + Manifest V3 Browser Extension that translates and dubs **any video or movie** — from **English, Chinese, Japanese, and Russian → expressive Vietnamese** — with **`0.0s` perceived lip-sync delay** on Web, Local Movies (`.mp4/.mkv`), IINA/MPV, and HLS App Streams, plus ultra-low-latency Clause-Streaming on Live broadcasts (`< 2.2 GB` RAM on Apple M3).

## What's New in v4.0 — Unified Zero-Delay Architecture

- **Single-Active Exclusive `SourceRouter` (Zero Mode Interference):**
  - Arbitrates 4 input sources under strict exclusive priority (`CINEMA_OR_MPV (1) > WEB_EXTENSION (2) > APP_HLS_SYNC (3) > LIVE_TAP (4)`).
  - Guarantees **at most 1 source** emits dubbed audio at any instant, automatically suspends duplicate CoreAudio Live Tap / ducking when Web Extension or Cinema Player is active, flushes stale queues in `0ms` on `seek` / `pause`, and falls back cleanly in `< 300ms` when a tab or player closes.
- **Browser Extension `VibeDub Web Zero-Delay` (`extension/`, Manifest V3 — `0.0s` Delay on Any Website):**
  - **Branch A (YouTube, Bilibili, `.vtt/.srt` sites):** Intercepts subtitle tracks + runs **Cue Stitcher** to merge fragmented rolling auto-captions into full sentences while diarizing speaker audio ahead of playhead (`0` Whisper GPU load).
  - **Branch B (No-Sub / Hardsub Anime, VK, JWPlayer, `hls.js`):** Non-destructively hooks `SourceBuffer.prototype.appendBuffer` to read `+10..25s` future buffered audio without touching native player controls, fullscreen, or video frame rate.
  - **WebAudio Mid-Side Vocal Cut + Sample-Accurate `AudioContext` Scheduler:** Attenuates center vocals (`-14 dB` on `250 Hz – 3.8 kHz`) while keeping **100% stereo BGM**, scheduling 48kHz Vietnamese dubs right on the `<video>` clock (`|T_dub_play - PTS_speech_start| < 35ms`).
- **Built-in `VibeDub Cinema Player` + `IINA / mpv` IPC Bridge (`0.0s` Delay from `0.00s`):**
  - Drag-and-drop `.mp4`, `.mkv`, `.webm`, `.mov` or paste any video URL (`YouTube`, `Bilibili`, `VK`, `.m3u8`).
  - **`+15s` `10x` AI Scout + `5.1 / 7.1` Center-Channel Split:** Automatically isolates the `FC` (Front Center) dialogue channel on surround `.mkv` movies while preserving **100% of Left/Right/Surround/LFE** music and explosions.
  - **`integrations/vibedub_mpv.lua`:** Syncs `path`, `time-pos`, `pause`, and `seek` with `IINA` / `mpv` over Unix IPC (`/tmp/vibedub-mpv.sock`).
- **Closed-App HLS Sync (`Phim 4K.app`, `MuMuPlayer`) + Live Clause-Streaming:**
  - `AppStreamSniffer` + `AcousticClockLock` (`200 Hz` FFT envelope cross-correlation) locks exact playback `PTS` within **`±15ms`** and detects closed-app Pause/Seek in **`< 80ms`**.
  - Native Swift `MidSideVocalCutDSP` triggers at **`32ms`** right on speech onset; Live fallback upgrades to stateful `.infer_stream()` (`~115ms` TTFA) + clause coalescing (zero dropped turns) + modular `ExpressiveVietnameseTTS.register_backend()` slot.

## Setup & Build

```bash
# 1. Create Python 3.12 venv and install dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Compile native macOS VibeDub.app (v4.0)
bash native/build_app.sh

# 3. Launch VibeDub
open VibeDub.app
```

### Load the Browser Extension (`0.0s` Web Mode — 1-Click)
1. Open `chrome://extensions` (Chrome, Brave, Edge, Arc, Cốc Cốc) and enable **Developer mode**.
2. Click **Load unpacked** and select the [`extension/`](extension/) folder in this repository.

### Optional: Enable `IINA` / `mpv` Bridge
```bash
mkdir -p ~/.config/mpv/scripts
cp integrations/vibedub_mpv.lua ~/.config/mpv/scripts/
```

## Verification Test Suites

```bash
# v4 SourceRouter priority arbitration, <300ms fallback, seek flush & ±15ms AcousticClockLock
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_router

# v4 Zero-Delay Lookahead (<35ms PTS error), 8-turn JA BGM scene, 5.1 Center split, Web WS & <2.2GB RAM
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_lookahead

# v3 real-world stress suite: BGM-immune voice pinning, 3-speaker separation, JA pro-drop & idioms
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v3_stress

# v2 feature suite: persistent speaker tracking, pronouns, Cast API
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v2_features

# 4-language streaming E2E (EN, ZH, JA, RU -> 48kHz expressive Vietnamese WAV)
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_pipeline_e2e

# HTTP + binary WebSocket (/ws/audio) integration test
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_server_ws
```

Xem hướng dẫn tiếng Việt chi tiết tại [HUONG_DAN_SU_DUNG.md](HUONG_DAN_SU_DUNG.md).
