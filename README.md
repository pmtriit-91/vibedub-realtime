# VibeDub v4.1 — Zero-Delay Multi-Source Movie Translator & Expressive Vietnamese Dubber

100% free, local-first macOS (Apple Silicon) studio app + Manifest V3 Browser Extension that translates and dubs **any video or movie** — from **English, Chinese, Japanese, and Russian → expressive Vietnamese** — with **`0.0s` perceived lip-sync delay** on Web, Local Movies (`.mp4/.mkv`), IINA/MPV, and HLS App Streams, plus ultra-low-latency Clause-Streaming on Live broadcasts (`< 2.2 GB` RAM on Apple M3).

## What's New in v4.1 — Domain-Intelligent Translation, Ghost Interface & Persistent DubCache

- **`TermLedger` + `__VD_TERM_NNN__` Placeholder Protection + `ContextProfile` + Deterministic `MQM Judge` (`vibedub/term_ledger.py`):**
  - Freezes enrolled character names, brands, frameworks, APIs/SDKs, and acronyms (`TypeScript`, `FastAPI`, `Gemini Live API`, `CI/CD`, `SQLite`) with placeholders before NMT/LLM translation and restores them cleanly afterward.
  - Infers domain profile (`ai_systems`, `technical_tutorial`, `entertainment`, `conversation`), auto-patches domain mistranslations (`"agent"` → `"tác nhân AI"` instead of `"tổng đài viên / đại lý"` in AI/tech videos while preserving `"đặc vụ"` in spy/drama films), and scores dubbing isochrony (`> 1.35x` expansion warnings).
- **In-Player Shadow DOM `Ghost Interface` + Weighted Subtitle Paginator (`extension/`, `web/cinema.js`):**
  - Injects an encapsulated Shadow DOM control button (inside `.ytp-right-controls` on YouTube and a clean hover pill on generic HTML5 video players & Cinema Player), frosted-glass settings popover (dubbing toggle, volume slider, `vi` / `bilingual` / `off` subtitle mode, animated 3-bar visualizer, live speaker/pronoun badge), and fullscreen-compatible subtitle overlay.
  - Layout-aware multi-page subtitle paginator (`paginateSubtitleText` + `selectWeightedPageIndex`) splits long stitched sentences into crisp 1–2 line pages and turns pages proportionally to elapsed segment time.
- **Grammar-Aware `Cue Stitcher` Upgrade (`vibedub/lookahead_engine.py`, `extension/content_player_sync.js`):**
  - Deduplicates rolling YouTube auto-captions, blocks mid-phrase splits across the 120+ `INCOMPLETE_ENDINGS` set (prepositions, pronouns, conjunctions, auxiliaries) and weak commas (`< 3.0s` gap), and merges `< 5`-word orphan fragments within `1.5s`.
- **Handoff Grace (`1200ms`) + `video.playbackRate` Sync (`0.5x..2.5x`) + Punctuation-Aware `RateEstimator` (`vibedub/rate_estimator.py`):**
  - Accounts for internal comma (`0.12s`) and strong-stop (`0.22s`) pauses plus `translationExpansionRatio` before TTS synthesis, prevents overlapping/clipped adjacent dubs via `<= 1.2s` handoff grace + micro-catchup, and tracks `ratechange` (`1.25x`, `1.5x`, `2.0x`) with smooth micro-drift recovery (`±12%`, `0.18s` deadband).
- **Persistent SQLite `DubCache` + Out-of-Window Seek Job Cancellation (`vibedub/dub_cache.py`):**
  - Stores translated turns and synthesized 48kHz WAV blobs in a bounded WAL SQLite cache (`.vibedub_cache.sqlite3`, auto-pruned by TTL and max MB) keyed by `(media_key, segment_key, context_hash, voice_id, speed_bucket)` for **`0ms` instant hits** on rewind/re-watch, and cancels out-of-window synthesis tasks immediately on `SEEK`.

## Core v4.0 Unified Zero-Delay Architecture

- **Single-Active Exclusive `SourceRouter`:** Arbitrates `CINEMA_OR_MPV (1) > WEB_EXTENSION (2) > APP_HLS_SYNC (3) > LIVE_TAP (4)` with zero double-speaking and `< 300ms` fallback.
- **Browser Extension `VibeDub Web Zero-Delay` (`extension/`, Manifest V3):** Branch A (Subtitle Cue Stitcher + ONNX speaker diarization with `0` Whisper GPU load) + Branch B (`SourceBuffer.prototype.appendBuffer` `+10..25s` future audio lookahead) + WebAudio Mid-Side Vocal Cut (`-14 dB` center vocals, `100%` stereo BGM).
- **Built-in `VibeDub Cinema Player` + `IINA / mpv` IPC Bridge:** `+15s` `10x` AI Scout + `5.1 / 7.1` Front-Center dialogue split + `integrations/vibedub_mpv.lua`.
- **Closed-App HLS Sync + Live Clause-Streaming:** `AppStreamSniffer` + `AcousticClockLock` (`±15ms` lock, `< 80ms` pause/seek) + native Swift `32ms` `MidSideVocalCutDSP` + stateful `.infer_stream()` (`~115ms` TTFA) + modular `ExpressiveVietnameseTTS.register_backend()`.

## Setup & Build

```bash
# 1. Create Python 3.12 venv and install dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Compile native macOS VibeDub.app (v4.1)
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
# v4.1 end-to-end verification: TermLedger + MQM Judge, Ghost Interface & Paginator, Grammar Cue Stitcher, RateEstimator, SQLite DubCache & Seek Cancellation
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_1_livetube_gems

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
