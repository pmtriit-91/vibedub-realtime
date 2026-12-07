# VibeDub v5.0 — DB-First VOD Zero-Delay Backbone & Pure 48kHz Studio Vietnamese Dubber

100% free, local-first macOS (Apple Silicon) studio app + Manifest V3 Browser Extension that translates and dubs **any VOD movie or video** — from **English, Chinese, Japanese, and Russian → expressive 48kHz Studio Vietnamese** — with **`0.0s` perceived lip-sync delay**, lossless `FLAC` SQLite state-machine storage, active subtitle extraction (even when CC is OFF), Zero-Friction `CIT Voice Studio` bridge, and `< 2.2 GB` peak RAM on Apple Silicon (`~1.18 GB` measured).

## What's New in v5.0 — DB-First VOD Zero-Delay Backbone + Pure 48kHz Studio TTS & CIT Bridge

### 1. Pure 48kHz Studio TTS & Zero-Friction CIT Voice Studio Bridge
- **Pure Studio 48kHz Signal Path (`vibedub/tts_engine.py`):** Defaults VOD synthesis to `vieneu_turbo` (`int8` ONNX 48kHz, offline `local_files_only=True` startup, adaptive 4→2 threads during concurrent Whisper, `temperature=0.80`), removes destructive low-pass / pitch-shift / `tanh` clipping DSP, and removes silent mid-movie `Turbo → Nano` voice-mutating downgrades. Includes opt-in `Blaze AI v3-Turbo-d3 (fp32)` (`cuongyd196/VieNeu-TTS-v3-Turbo-d3`, never auto-downloaded unless explicitly selected).
- **All 25 `VieNeu-TTS-v3-Turbo` Voices + CIT Custom Voice Hot-Sync (`vibedub/speaker_tracker.py`, `vibedub/tts_engine.py`):** Unlocks all **14 Male + 11 Female** voices preserving Bắc / Trung / Nam regions, hot-syncs `~/Library/Application Support/CIT Voice Studio/models/custom_voices_v3_turbo.json` directly into `tts._preset_voices` (with `strip_encoder_pad_frame`), and supports **Zero-Disk** one-time `np.ndarray` actor voice cloning (`enroll_actor_reference(..., denoise=True)`).
- **Vendored Apache-2.0 CIT Studio Modules:**
  - `vibedub/time_stretch.py`: Exact `0.000s` two-stage NumPy WSOLA (`0.85x..1.45x`) with natural formants.
  - `vibedub/pronunciation.py`: Pre-G2P Vietnamese film/tech acronym dictionary + `st_mtime_ns` hot-overlay of `~/CitVoiceStudio/pronunciation-dict.json` (HUD subtitles remain completely untouched).
  - `vibedub/pause_tags.py`: External `[nghỉ Ns]` silence assembly + HTML/ASS/Markdown cleaner + multilingual SDH cue mapping (`[laughs]/(笑い)` → `[cười]`, `[sighs]/(ため息)` → `[thở dài]`, `[clears throat]/(咳払い)` → `[hắng giọng]`).
- **macOS App Nap & MPV Native Playback Fixes (`native/VibeDubApp.swift`, `vibedub/mpv_ipc.py`, `integrations/vibedub_mpv.lua`):** Retains `ProcessInfo.beginActivity([.userInitiated, .latencyCritical])` + `.userInitiated` backend QoS, fixes `F16` (`native_audio_playback` prevents flushing `MPVIPCBridge` / `AppStreamSniffer`), and switches MPV vocal cut to dynamic speech-gated IPC filtering.

### 2. DB-First VOD State-Machine (`FLAC` Lossless + Binary WS) & Full Audit Fixes (`F01`–`F18`)
- **SQLite WAL State-Machine (`vibedub/dub_cache.py`):** Adds `vod_media`, `vod_cast`, and `vod_segments` (`CUE_PARSED → DIARIZED → TRANSLATED → SYNTHESIZING → AUDIO_READY | MUSIC_PASSTHROUGH | NATIVE_VI_PASSTHROUGH`), active `media_key` pinning against LRU eviction (`F15`), lossless `FLAC` audio storage (`~3.3–6x` smaller than WAV), Binary WebSocket frames (`[4-byte header_len][UTF-8 JSON][FLAC bytes]`), and fallback cache-poisoning guard (`F18`).
- **Active Multi-Tier Subtitle & Audio Extractor (`vibedub/vod_extractor.py`, `extension/page_hook.js`, `F01`/`F17`):** Works even when CC is OFF via YouTube InnerTube `ANDROID 20.10.38` captions (`&fmt=json3`) + original-audio `itag=139` (rejecting `isDrc` & Auto-Dub) with `.venv` `python -m yt_dlp` (`certifi` SSL) fallback, Bilibili `wbi/v2`, VK `mvData`, DOM `<track>` (`mode="hidden"`), HLS `TYPE=SUBTITLES`, and fake-PNG MPEG-TS `0x47` header stripping.
- **4-State Strict Readiness Gate FSM & MSE/Cinema Precision (`extension/`, `web/cinema.js`, `vibedub/cinema_scout.py`, `F03`–`F08`):** Replaces blind 1450ms hold with `IDLE → INITIAL_BUFFERING → PLAYING ↔ SEEK_BUFFERING` (Cold-Open `>= 4.5s` fast-start, instant `0ms` buffered seeks, `play_epoch`-guarded flush), byte-exact ISO-BMFF `moof` & WebM `Cluster` splitters, full `TimeRanges` backward-seek diff, `0..25s` pre-play MSE ring buffer, Cinema opening-`0..7.5s` preload in HTTP response, and frame-accurate `.mkv` hybrid seek.
- **Global Cast Clustering, Multilingual Accuracy & Closed-Loop Isochrony (`F02`, `F09`–`F14`):** Per-`media_key` isolated 2-stage Mean-Centered `AgglomerativeClustering` on `>= 1.35s` anchors + short-turn vocative exclusion, VOD-dedicated Silero VAD (`max_utterance_s=14s`, `min_silence_ms=480ms`, contiguous PTS carry), HTTP `POST clients5` 20-turn scene batching with split-half fallback, immutable per-video `context_hash` pre-pass, JP allocentric self-reference (`お兄ちゃんは`), Wuxia (`师兄/师妹/师父`), RU formal `Вы/ты` + Cyrillic cue stitcher, inner-monologue `(心の声：...)` preservation, Ad-Guard, Native-VI & OP/ED Music passthrough, and exact `slot_budget` + Cinema Condenser + single-pass CIT WSOLA.

## Setup & Build

```bash
# 1. Create Python 3.12 venv and install dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Compile native macOS VibeDub.app (v5.0.0)
bash native/build_app.sh

# 3. Launch VibeDub
open VibeDub.app
```

### Load the Browser Extension (`0.0s` Web Mode — 1-Click)
1. Open `chrome://extensions` (Chrome, Brave, Edge, Arc, Cốc Cốc) and enable **Developer mode**.
2. Click **Load unpacked** and select the [`extension/`](extension/) folder in this repository (or click **Reload ↻** if upgrading from v4.1).

### Optional: Enable `IINA` / `mpv` Bridge
```bash
mkdir -p ~/.config/mpv/scripts
cp integrations/vibedub_mpv.lua ~/.config/mpv/scripts/
```

## Verification Test Suites (100% Silent)

```bash
# v5.0 Step-1 DB-First VOD Backbone, Pure 48kHz Studio TTS, CIT Bridge, F01–F18 & Peak RSS (<2.2GB)
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v5_vod_backbone

# v4.1 TermLedger + MQM Judge, Ghost Interface & Paginator, Grammar Cue Stitcher, RateEstimator & SQLite DubCache
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_1_livetube_gems

# v4 SourceRouter priority arbitration, <300ms fallback, seek flush & ±15ms AcousticClockLock
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_router

# v4 Zero-Delay Lookahead (<35ms PTS error), 8-turn JA BGM scene, 5.1 Center split, Web WS & <2.2GB RAM
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_lookahead

# v3 stress suite, v2 feature suite, 4-language E2E, and HTTP/WS integration test
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v3_stress
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v2_features
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_pipeline_e2e
VIBEDUB_CONFIG_FILE=/tmp/vibedub_clean_cfg.json HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_server_ws
```

Xem hướng dẫn tiếng Việt chi tiết tại [HUONG_DAN_SU_DUNG.md](HUONG_DAN_SU_DUNG.md).
