# tests/test_v5_vod_backbone.py — Comprehensive Silent Automated Verification for VibeDub v5.0 (Step 1)
# Covers: Pure 48kHz Studio TTS + CIT Voice Studio Bridge, DB-First SQLite VOD State-Machine (FLAC + Binary WS),
# Active Extractors (F01/F17), Ad-Guard, Native-VI & OP/ED Music Passthrough, 2-Stage Mean-Centered Global Cast
# Clustering (F10/F12), VOD VAD (F09), POST clients5 (F02), Context Pre-Pass (F11), Multilingual F13,
# Closed-Loop Isochrony (F14), Cache Pinning/Guard (F15/F18), Readiness Gate FSM & MSE/MP4/WebM Splitters (F03-F08),
# Cinema MKV Seek/Opening Fix (F05), Dynamic MPV Vocal Filter & Swift App Nap/F16, and Peak RSS (< 2.2 GB).
from __future__ import annotations

import asyncio
import io
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from vibedub import __release__, __version__
from vibedub.asr import MLXWhisperASR
from vibedub.audio_analysis import AcousticProfile
from vibedub.cinema_scout import CinemaMediaInfo, CinemaScout
from vibedub.config import DubConfig
from vibedub.dub_cache import (
    DubCache,
    VODCastRecord,
    VODMediaRecord,
    VODSegmentRecord,
    normalize_media_key,
    pack_binary_ws_frame,
    unpack_binary_ws_frame,
)
from vibedub.lookahead_engine import (
    LookaheadEngine,
    PriorityLevel,
    SubCue,
    clean_caption_structured,
    clean_caption_text,
    scan_utterances_with_pts,
    stitch_subtitle_cues,
)
from vibedub.pause_tags import clean_tts_markup, extract_sdh_inline_cue, has_pause_tags, parse_pause, split_pauses
from vibedub.pipeline import RealtimeDubPipeline
from vibedub.pronunciation import LivePronunciationOverlay, PronunciationDict
from vibedub.rate_estimator import compute_slot_budget, condense_vietnamese_for_slot, estimate_rate_details
from vibedub.source_router import SourceKind, SourceRouter
from vibedub.speaker_tracker import (
    CAST_VOICE_POOLS,
    VIENEU_TURBO_VOICE_REGIONS,
    MediaCastRegistry,
    SpeakerTracker,
    VODCastSegmentInput,
    cluster_vod_cast,
    load_vod_cast_profiles,
)
from vibedub.time_stretch import time_stretch
from vibedub.translator import BatchTurnInput, FilmTranslator
from vibedub.tts_engine import (
    ExpressiveVietnameseTTS,
    SynthesisResult,
    _strip_encoder_pad_frame,
    encode_flac_bytes,
    flac_to_wav_bytes,
)
from vibedub.vad import StreamingVADSegmenter
from vibedub.vod_extractor import (
    ExtractedCue,
    detect_native_vietnamese_media,
    is_music_lyric_text,
    is_vietnamese_text,
    mark_op_ed_music_cues,
    parse_m3u8_subtitle_tracks,
    select_original_youtube_audio_format,
    select_youtube_caption_track,
    strip_fake_ts_header,
)

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
ROOT_DIR = Path(__file__).resolve().parent.parent


async def test_1_pure_48k_studio_tts_and_cit_bridge():
    print("\n=== v5.0 Test 1: Pure 48kHz Studio TTS, 25 Voices, CIT WSOLA, PronunciationDict, PauseTags, Custom Sync & Zero-Disk Clone ===")
    assert __version__ == "3.1.0" and __release__ == "5.0.0"

    # 1A. Config v5 defaults & migration
    cfg = DubConfig()
    assert cfg.tts_engine == "vieneu_turbo", f"Expected vieneu_turbo default, got {cfg.tts_engine}"
    assert cfg.speech_speed_base == 1.00
    assert cfg.tts_blaze_d3_opt_in is False

    # 1B. All 25 VieNeu-TTS-v3-Turbo voices unlocked (14M + 11F, Bắc/Trung/Nam)
    male_pool = CAST_VOICE_POOLS["vieneu_turbo"]["male"]
    female_pool = CAST_VOICE_POOLS["vieneu_turbo"]["female"]
    assert len(male_pool) == 14 and len(female_pool) == 11, f"Expected 14M+11F, got {len(male_pool)}M+{len(female_pool)}F"
    regions = {meta["region"] for meta in VIENEU_TURBO_VOICE_REGIONS.values()}
    assert {"Bắc", "Trung", "Nam"}.issubset(regions), f"Missing Vietnamese regions: {regions}"

    # 1C. CIT WSOLA time_stretch exact 0.000s output length across 0.85x..1.45x
    sr = 48000
    t = np.linspace(0, 1.2, int(sr * 1.2), dtype=np.float32)
    sig = (0.25 * np.sin(2 * np.pi * 180.0 * t) + 0.12 * np.sin(2 * np.pi * 540.0 * t)).astype(np.float32)
    for rate in (0.85, 1.0, 1.18, 1.35, 1.45):
        out = time_stretch(sig, rate, sr)
        expected_len = int(round(len(sig) / rate))
        assert abs(len(out) - expected_len) <= 1, f"WSOLA rate={rate}: expected {expected_len}, got {len(out)}"
        assert np.all(np.isfinite(out))
    assert len(time_stretch(np.zeros(0, dtype=np.float32), 1.2, sr)) == 0

    # 1D. CIT PronunciationDict + LivePronunciationOverlay st_mtime_ns hot-reload
    with tempfile.TemporaryDirectory() as tmpdir:
        cit_dict_path = Path(tmpdir) / "pronunciation-dict.json"
        cit_dict_path.write_text(json.dumps([{"word": "VibeDub", "reading": "vai đắp"}]), encoding="utf-8")
        overlay = LivePronunciationOverlay(cit_dict_path=cit_dict_path)
        s1 = overlay.apply("Hôm nay AI của FBI dùng VibeDub [cười] [nghỉ 1.0s] kết nối API.")
        assert "ây ai" in s1 and "ép bi ai" in s1 and "vai đắp" in s1 and "ây pi ai" in s1
        assert "[cười]" in s1 and "[nghỉ 1.0s]" in s1, f"Inline tags corrupted: {s1}"
        # Hot-modify JSON on disk and confirm automatic mtime_ns reload!
        time.sleep(0.02)
        cit_dict_path.write_text(json.dumps([{"word": "VibeDub", "reading": "vai đúp studio"}]), encoding="utf-8")
        s2 = overlay.apply("Dùng VibeDub ngay.")
        assert "vai đúp studio" in s2 and overlay.entry_count() >= 20, f"Live overlay failed hot-reload: {s2}"

    # 1E. CIT pause_tags + markup cleaner + SDH cue mapping
    assert parse_pause("1.5s") == 1.5 and parse_pause("500ms") == 0.5
    assert has_pause_tags("Đợi chút [nghỉ 0.8s] nhé!")
    assert split_pauses("Đợi chút [nghỉ 0.8s] nhé!") == [("Đợi chút", 0.8), ("nhé!", 0.0)]
    assert clean_tts_markup("<i>**Chào**</i> {\\an8}bạn!") == "Chào bạn!"
    txt_la, cue_la = extract_sdh_inline_cue("[laughs] Thật buồn cười quá!")
    assert cue_la == "[cười]" and "laughs" not in txt_la
    txt_ja, cue_ja = extract_sdh_inline_cue("(ため息) もう疲れたよ")
    assert cue_ja == "[thở dài]" and "ため息" not in txt_ja
    _, cue_ct = extract_sdh_inline_cue("(咳払い) 始めましょう")
    assert cue_ct == "[hắng giọng]"

    # 1F. Real VieNeu-TTS-v3-Turbo 48kHz Studio Offline Synthesis + External Pause + CIT Custom Voice Sync + Zero-Disk Clone
    tts = ExpressiveVietnameseTTS()
    # Blaze AI d3 opt-in guard: MUST NOT auto-download 521MB weights!
    d3_blocked = False
    try:
        tts.warmup_vieneu_turbo_d3(allow_download=False)
    except RuntimeError:
        d3_blocked = True
    assert d3_blocked, "Blaze AI v3-Turbo-d3 must refuse uncached download when allow_download=False!"

    tts.warmup_vieneu_turbo(threads=4)
    voices_turbo = tts.list_voices("vieneu_turbo")
    assert len(voices_turbo) >= 25, f"Expected >=25 Turbo voices, got {len(voices_turbo)}"

    # Test strip_encoder_pad_frame (strips trailing codebook-0 == 455 pad artifact frame)
    codes_raw = np.zeros((10, 8), dtype=np.int64)
    codes_raw[-1, 0] = 455
    codes_stripped = _strip_encoder_pad_frame(codes_raw)
    assert codes_stripped is not None and codes_stripped.shape == (9, 8)

    with tempfile.TemporaryDirectory() as tmpdir:
        cv_path = Path(tmpdir) / "custom_voices_v3_turbo.json"
        sample_preset = next(iter(tts._vieneu_turbo._preset_voices.values()))
        cv_data = {
            "presets": {
                "CIT_TestVoice_v5": {
                    "description": "Synthetic CIT Custom Voice",
                    "gender": "male",
                    "style": "tu_nhien",
                    "speaker_emb": np.asarray(sample_preset["speaker_emb"], dtype=np.float32).tolist(),
                    "codes": np.asarray(sample_preset["codes"], dtype=np.int64).tolist(),
                }
            }
        }
        cv_path.write_text(json.dumps(cv_data), encoding="utf-8")
        added = tts.sync_cit_custom_voices(path=cv_path, force=True)
        assert added == 1 and "CIT_TestVoice_v5" in tts._vieneu_turbo._preset_voices

    ac = AcousticProfile(
        duration_s=2.8, rms_db=-20.0, peak_db=-5.0, dynamic_range_db=9.0,
        f0_median_hz=125.0, f0_std_hz=18.0, voiced_ratio=0.75, speech_rate_wps=3.4,
        gender="male", acoustic_emotion="neutral", energy_norm=0.55,
    )
    res_studio = await tts.synthesize(
        vi_text="Xin chào, hôm nay AI của FBI hoạt động [nghỉ 0.5s] rất mượt mà!",
        emotion="neutral",
        acoustic=ac,
        engine="vieneu_turbo",
        pinned_voice="Hải Đăng",
        target_speed=1.0,
        max_duration_s=4.5,
        turbo_temperature=0.80,
    )
    assert res_studio.sample_rate == 48000 and res_studio.engine_used == "vieneu_turbo"
    assert res_studio.is_fallback is False
    assert len(res_studio.wav_bytes) > 10_000 and res_studio.flac_bytes[:4] == b"fLaC"
    assert len(res_studio.flac_bytes) < len(res_studio.wav_bytes) * 0.55, (
        f"FLAC should compress cleanly: {len(res_studio.flac_bytes)} vs {len(res_studio.wav_bytes)}"
    )
    arr_out, sr_out = sf.read(io.BytesIO(res_studio.wav_bytes), dtype="float32")
    assert sr_out == 48000 and float(np.max(np.abs(arr_out))) <= 0.965

    # Zero-Disk Actor Voice Cloning directly from in-memory np.ndarray
    pcm_ref_16k = np.interp(
        np.linspace(0, len(arr_out) - 1, int(len(arr_out) / 3)),
        np.arange(len(arr_out)),
        arr_out,
    ).astype(np.float32)
    c_emb, c_codes = tts.enroll_actor_reference(pcm_ref_16k, sr=16000, denoise=True)
    assert c_emb is not None and c_emb.size >= 64
    res_clone = await tts.synthesize(
        vi_text="Đừng lo lắng, mọi thứ đã sẵn sàng rồi.",
        emotion="tender",
        acoustic=ac,
        engine="vieneu_turbo",
        voice_mode="clone_actor",
        clone_speaker_emb=c_emb,
        clone_ref_codes=c_codes,
    )
    assert res_clone.sample_rate == 48000 and len(res_clone.wav_bytes) > 8000 and res_clone.is_fallback is False
    print(f"  Studio 48kHz WAV={len(res_studio.wav_bytes)//1024}KB -> FLAC={len(res_studio.flac_bytes)//1024}KB | Clone dur={res_clone.duration_s}s")
    print("  PASSED!")


async def test_2_db_first_vod_state_machine_flac_pinning_and_binary_ws():
    print("\n=== v5.0 Test 2: DB-First VOD SQLite State-Machine (FLAC, Active Pinning F15, Binary WS, Media Key) ===")
    # Canonical media key tests
    assert normalize_media_key("https://www.youtube.com/shorts/AbCdEf12345") == "yt:AbCdEf12345"
    assert normalize_media_key("https://www.youtube.com/embed/AbCdEf12345?rel=0") == "yt:AbCdEf12345"
    assert normalize_media_key("https://www.bilibili.com/video/BV1xx411c7mD") == "bili:BV1xx411c7mD"
    assert normalize_media_key("https://vk.com/video-12345_67890") == "vk:-12345_67890"
    assert normalize_media_key("blob:https://www.youtube.com/111-222", "tab_1") == "tab_1"
    assert normalize_media_key("https://www.youtube.com/", "tab_home") == "tab_home"

    # Binary WS frame pack/unpack round-trip
    t = np.linspace(0, 0.5, 24000, dtype=np.float32)
    flac_sample = encode_flac_bytes((0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 48000)
    assert flac_sample[:4] == b"fLaC"
    meta_in = {"type": "scheduled_dub", "seg_id": "seg_1", "pts_start": 1.25, "vi_text": "Xin chào!"}
    packed = pack_binary_ws_frame(meta_in, flac_sample)
    meta_out, audio_out = unpack_binary_ws_frame(packed)
    assert meta_out == meta_in and audio_out == flac_sample
    wav_back = flac_to_wav_bytes(flac_sample)
    assert wav_back[:4] == b"RIFF" and len(flac_sample) < len(wav_back) * 0.5

    # Corrupted binary frame guard
    bad_raised = False
    try:
        unpack_binary_ws_frame(b"\x00\x00")
    except ValueError:
        bad_raised = True
    assert bad_raised

    # SQLite VOD State-Machine + Active Pinning LRU protection (F15)
    with tempfile.TemporaryDirectory() as tmpdir:
        db = DubCache(db_path=Path(tmpdir) / "vod_v5.sqlite3", max_mb=0.06, ttl_seconds=3600.0)
        try:
            db.pin_media("yt:ACTIVE_MOVIE")
            db.upsert_vod_media(
                VODMediaRecord(
                    media_key="yt:ACTIVE_MOVIE",
                    canonical_url="https://www.youtube.com/watch?v=ACTIVE_MOVIE",
                    title="Active Film",
                    duration_s=5400.0,
                    source_lang="ja",
                    timeline_source="innertube_json3",
                    genre_profile="anime_dialogue",
                    context_hash="ctx_hash_v5",
                    cast_locked=True,
                )
            )
            db.upsert_vod_cast(
                [
                    VODCastRecord(
                        media_key="yt:ACTIVE_MOVIE",
                        speaker_id="spk_1",
                        display_name="Kenji",
                        gender="male",
                        voice_id="Hải Đăng",
                        centroid_f32=np.ones(192, dtype=np.float32).tobytes(),
                        golden_ref_flac=flac_sample,
                        golden_snr_db=18.5,
                    )
                ]
            )
            db.upsert_vod_segments(
                [
                    VODSegmentRecord(
                        media_key="yt:ACTIVE_MOVIE",
                        seg_index=0,
                        start_s=1.0,
                        end_s=3.5,
                        next_start_s=4.0,
                        source_text="Hello world",
                        state="CUE_PARSED",
                        budget_s=2.92,
                    ),
                    VODSegmentRecord(
                        media_key="yt:ACTIVE_MOVIE",
                        seg_index=1,
                        start_s=4.0,
                        end_s=7.0,
                        source_text="♪ Opening theme ♪",
                        state="MUSIC_PASSTHROUGH",
                    ),
                ]
            )
            db.transition_vod_segment_state(
                "yt:ACTIVE_MOVIE",
                0,
                "AUDIO_READY",
                audio_flac=flac_sample,
                audio_dur_s=2.4,
                engine_used="vieneu_turbo",
                voice_used="Hải Đăng",
                vi_text="Xin chào thế giới",
                speaker_id="spk_1",
            )
            # Flood cache with unpinned media to trigger aggressive LRU eviction
            junk_blob = b"RIFF" + (b"\x02" * 28_000)
            for k in range(5):
                db.put_audio(
                    media_key=f"yt:OLD_VIDEO_{k}",
                    segment_key=f"s_{k}",
                    context_hash="c",
                    voice_id="v",
                    speed_bucket="1.00",
                    vi_text="Old",
                    emotion="neutral",
                    voice_used="Hải Đăng",
                    tts_engine="vieneu_turbo",
                    sample_rate=48000,
                    duration_s=1.0,
                    wav_bytes=junk_blob,
                )
            # Active pinned movie MUST survive LRU eviction 100%!
            segs_after = db.get_vod_segments("yt:ACTIVE_MOVIE")
            assert len(segs_after) == 2
            assert segs_after[0].state == "AUDIO_READY" and segs_after[0].audio_flac[:4] == b"fLaC"
            assert segs_after[1].state == "MUSIC_PASSTHROUGH"
            assert len(db.get_vod_cast("yt:ACTIVE_MOVIE")) == 1
            assert db.get_vod_media("yt:ACTIVE_MOVIE").context_hash == "ctx_hash_v5"
        finally:
            db.close()
    print("  PASSED!")


async def test_3_active_extractor_ad_guard_native_vi_and_music_passthrough():
    print("\n=== v5.0 Test 3: Active Extractor (F01/F17), Fake-PNG TS Stripper, Ad-Guard, Native-VI & OP/ED Music Passthrough ===")
    # 3A. YouTube original audio selector rejects DRC & Auto-Dub (F01)
    formats = [
        {"itag": 139, "mimeType": 'audio/mp4; codecs="mp4a.40.5"', "url": "https://drc.example/a", "isDrc": True, "bitrate": 48000},
        {"itag": 139, "mimeType": 'audio/mp4; codecs="mp4a.40.5"', "url": "https://dub.example/a", "audioTrack": {"id": "vi.4", "displayName": "Vietnamese (auto-dubbed)", "audioIsDefault": False}, "bitrate": 48000},
        {"itag": 139, "mimeType": 'audio/mp4; codecs="mp4a.40.5"', "url": "https://orig.example/a", "audioTrack": {"id": "ja.4", "displayName": "Japanese original", "audioIsDefault": True}, "bitrate": 48800},
    ]
    picked_fmt = select_original_youtube_audio_format(formats)
    assert picked_fmt is not None and picked_fmt["url"] == "https://orig.example/a"

    # Caption track selector prefers manual track of spoken language over ASR & skips Vietnamese
    cap_tracks = [
        {"languageCode": "vi", "baseUrl": "https://t/vi"},
        {"languageCode": "ja", "kind": "asr", "baseUrl": "https://t/ja-asr"},
        {"languageCode": "ja", "baseUrl": "https://t/ja-manual"},
    ]
    picked_cap, is_vi_trk = select_youtube_caption_track(cap_tracks, preferred_lang="auto")
    assert is_vi_trk is False and picked_cap is not None and picked_cap["baseUrl"] == "https://t/ja-manual"
    vi_only_cap, is_vi_only = select_youtube_caption_track([{"languageCode": "vi", "kind": "asr", "baseUrl": "https://t/vi"}])
    assert vi_only_cap is None and is_vi_only is True

    # 3B. Fake-PNG MPEG-TS header stripper & HLS TYPE=SUBTITLES parser
    fake_png = b"\x89PNG\r\n\x1a\n" + (b"\xAA" * 64)
    ts_pkt = (b"\x47" + b"\x11" * 187) * 4
    stripped = strip_fake_ts_header(fake_png + ts_pkt)
    assert stripped == ts_pkt and stripped[0] == 0x47

    m3u8 = '#EXTM3U\n#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="subs",NAME="Japanese",LANGUAGE="ja",URI="subs/ja.m3u8"\n'
    tracks = parse_m3u8_subtitle_tracks(m3u8, base_url="https://cdn.example.com/hls/master.m3u8")
    assert len(tracks) == 1 and tracks[0]["url"] == "https://cdn.example.com/hls/subs/ja.m3u8"

    # 3C. Native Vietnamese & OP/ED Music lyric detection
    assert is_vietnamese_text("Hôm nay chúng ta sẽ cùng nhau đi khám phá thành phố nhé!") is True
    assert is_vietnamese_text("Today we are building a zero delay dubbing system.") is False
    assert detect_native_vietnamese_media(["Xin chào các bạn!", "Hôm nay trời rất đẹp ở Hà Nội."], "auto") is True
    assert detect_native_vietnamese_media(["Hello everyone!", "Welcome back to the channel."], "en") is False
    assert is_music_lyric_text("♪ Shining through the night ♪") is True

    op_cues = [
        ExtractedCue(pts_start=0.0, pts_end=3.5, text="♪ Shining star ♪", is_music=True),
        ExtractedCue(pts_start=4.0, pts_end=7.0, text="Bridged lyric line", is_music=False),
        ExtractedCue(pts_start=7.5, pts_end=11.0, text="♪ Into the night ♪", is_music=True),
    ]
    marked = mark_op_ed_music_cues(op_cues)
    assert all(c.is_music for c in marked)

    # 3D. End-to-End LookaheadEngine Ad-Guard + MUSIC_PASSTHROUGH + NATIVE_VI_PASSTHROUGH + F18 Cache Guard
    with tempfile.TemporaryDirectory() as tmpdir:
        db = DubCache(db_path=Path(tmpdir) / "e2e_v5.sqlite3")
        cfg = DubConfig(source_lang="en", tts_engine="vieneu_turbo", voice_mode="female_north")
        pipe = RealtimeDubPipeline(cfg)
        tts_calls = 0

        async def _mock_tts_synth(**kwargs):
            nonlocal tts_calls
            tts_calls += 1
            return SynthesisResult(
                wav_bytes=b"RIFF" + b"\x00" * 1000,
                sample_rate=48000,
                duration_s=1.0,
                voice_used="EdgeFallback",
                engine_used="edge_tts",
                latency_s=0.05,
                is_fallback=True,
            )

        pipe.tts.synthesize = _mock_tts_synth  # type: ignore[method-assign]
        router = SourceRouter()
        la = LookaheadEngine(pipe, router, dub_cache=db)
        try:
            await router.acquire_or_heartbeat("tab_ad", SourceKind.WEB_EXTENSION, media_ref="https://www.youtube.com/watch?v=TestAdGuard1", playhead_s=0.0, paused=False)
            # Ad-Guard blocks ingestion
            la.set_ad_state("tab_ad", True)
            segs_ad = await la.process_cues_window(
                "tab_ad", SourceKind.WEB_EXTENSION, [SubCue(1.0, 3.0, "Buy this soda now!", "en")], stitch=False, dispatch_locally=False
            )
            assert segs_ad == [] and tts_calls == 0
            la.set_ad_state("tab_ad", False)

            # MUSIC_PASSTHROUGH emits subtitle-only with 0 TTS calls
            segs_music = await la.process_cues_window(
                "tab_ad", SourceKind.WEB_EXTENSION, [SubCue(2.0, 5.0, "Opening Theme Song", "en", is_music=True)], stitch=False, dispatch_locally=False
            )
            assert len(segs_music) == 1 and segs_music[0].is_music_passthrough is True and segs_music[0].wav_bytes == b"" and tts_calls == 0

            # F18: Fallback engine MUST NOT write into audio_cache!
            segs_fb = await la.process_cues_window(
                "tab_ad", SourceKind.WEB_EXTENSION, [SubCue(6.0, 8.5, "Emergency fallback line.", "en")], stitch=False, dispatch_locally=False
            )
            assert len(segs_fb) == 1 and tts_calls == 1
            assert db.stats()["audio_entries"] == 0, f"F18 violated: fallback poisoned audio_cache! {db.stats()}"

            # NATIVE_VI_PASSTHROUGH on a Vietnamese video skips TTS 100%
            await router.acquire_or_heartbeat("tab_vi", SourceKind.WEB_EXTENSION, media_ref="https://www.youtube.com/watch?v=VietVlog1234", playhead_s=0.0, paused=False, takeover=True)
            segs_vi = await la.process_cues_window(
                "tab_vi",
                SourceKind.WEB_EXTENSION,
                [
                    SubCue(1.0, 4.0, "Xin chào tất cả các bạn đã quay trở lại với kênh của mình!", "auto"),
                    SubCue(4.5, 7.5, "Hôm nay chúng ta sẽ cùng nhau đi ăn phở ở Hà Nội nhé.", "auto"),
                ],
                stitch=False,
                dispatch_locally=False,
            )
            assert len(segs_vi) == 2 and all(s.is_native_vi_passthrough and s.wav_bytes == b"" for s in segs_vi)
            assert tts_calls == 1, f"Native Vietnamese video must NOT call TTS! calls={tts_calls}"
        finally:
            await la.stop_scheduler()
            db.close()
            await pipe.close()
    print("  PASSED!")


async def test_4_global_cast_clustering_vod_vad_and_isolation():
    print("\n=== v5.0 Test 4: 2-Stage Mean-Centered Global Cast Clustering (F10/F12), Vocative Exclusion & VOD Silero VAD (F09) ===")
    rng = np.random.default_rng(42)
    # Two distinct speaker vectors shifted by a strong shared studio reverb/channel vector (norm=1.0 -> raw cos sim ~0.50)!
    channel_bias = rng.normal(0.0, 1.0, 192).astype(np.float32)
    channel_bias = (channel_bias / np.linalg.norm(channel_bias)) * 1.05
    v_male_raw = rng.normal(0.0, 1.0, 192).astype(np.float32)
    v_male_raw /= np.linalg.norm(v_male_raw)
    v_female_raw = rng.normal(0.0, 1.0, 192).astype(np.float32)
    v_female_raw -= np.dot(v_female_raw, v_male_raw) * v_male_raw
    v_female_raw /= np.linalg.norm(v_female_raw)

    def _make_emb(base: np.ndarray, noise: float = 0.04) -> np.ndarray:
        e = base + channel_bias + rng.normal(0.0, noise, 192).astype(np.float32)
        return (e / np.linalg.norm(e)).astype(np.float32)

    def _ac(gender: str, f0: float, dur: float) -> AcousticProfile:
        return AcousticProfile(
            duration_s=dur, rms_db=-18.0, peak_db=-4.0, dynamic_range_db=10.0,
            f0_median_hz=f0, f0_std_hz=15.0, voiced_ratio=0.75, speech_rate_wps=3.2,
            gender=gender, acoustic_emotion="neutral", energy_norm=0.6,
        )

    wav_m = (0.15 * np.sin(2 * np.pi * 120 * np.linspace(0, 2.0, 32000))).astype(np.float32)
    wav_f = (0.15 * np.sin(2 * np.pi * 230 * np.linspace(0, 2.0, 32000))).astype(np.float32)

    segs = [
        # Core anchors (>= 1.35s)
        VODCastSegmentInput(seg_index=0, embedding=_make_emb(v_female_raw), acoustic=_ac("female", 230.0, 2.5), text="Good morning Phil, ready for the mission?", audio_16k=wav_f),
        VODCastSegmentInput(seg_index=1, embedding=_make_emb(v_male_raw), acoustic=_ac("male", 118.0, 2.6), text="Yes, I checked all the coordinates already.", audio_16k=wav_m),
        VODCastSegmentInput(seg_index=2, embedding=_make_emb(v_female_raw), acoustic=_ac("female", 225.0, 2.5), text="Let's move before sunset then.", audio_16k=wav_f),
        VODCastSegmentInput(seg_index=3, embedding=_make_emb(v_male_raw), acoustic=_ac("male", 122.0, 2.6), text="Stay right behind me.", audio_16k=wav_m),
        # Short turn (< 1.35s) calling "Hi Phil!" with noisy/ambiguous embedding leaning toward male — MUST exclude Phil!
        VODCastSegmentInput(seg_index=4, embedding=_make_emb(v_male_raw * 0.55 + v_female_raw * 0.45, noise=0.02), acoustic=_ac("unknown", 170.0, 0.8), text="Hi Phil!", audio_16k=wav_f[:12800]),
    ]

    res = cluster_vod_cast(segs, tts_engine="vieneu_turbo", max_speakers=6)
    assert len(res.profiles) == 2, f"Expected 2 clustered speakers despite heavy channel bias, got {len(res.profiles)}"
    assert res.seg_to_speaker[0] == res.seg_to_speaker[2]
    assert res.seg_to_speaker[1] == res.seg_to_speaker[3]
    assert res.seg_to_speaker[0] != res.seg_to_speaker[1]
    assert res.seg_to_speaker[4] == res.seg_to_speaker[0], (
        f"Vocative exclusion failed: 'Hi Phil!' assigned to Phil ({res.seg_to_speaker})"
    )
    assert all(p.golden_ref_flac[:4] == b"fLaC" for p in res.profiles)

    # Hydrate into isolated MediaCastRegistry
    shared = SpeakerTracker()
    reg = MediaCastRegistry(shared)
    tr_a = reg.get("yt:MovieA")
    tr_b = reg.get("yt:MovieB")
    load_vod_cast_profiles(
        tr_a,
        [
            VODCastRecord(
                media_key="yt:MovieA",
                speaker_id=p.speaker_id,
                display_name=p.name,
                gender=p.gender,
                voice_id=p.voice_id or "",
                centroid_f32=p.centroid.tobytes(),
                golden_ref_flac=p.golden_ref_flac,
                golden_snr_db=p.golden_snr_db,
            )
            for p in res.profiles
        ],
    )
    assert len(tr_a.list_characters()) == 2 and len(tr_b.list_characters()) == 0, "MediaCastRegistry leaked across videos!"

    # VOD VAD profile (F09): max_utterance_s=14.0, min_silence_ms=480, extract_carry_tail
    vod_vad = StreamingVADSegmenter.for_vod()
    assert vod_vad.vod_mode is True and vod_vad.max_utterance_s == 14.0 and vod_vad.min_silence_ms == 480

    # Per-media_key ASR language isolation (F12)
    asr = MLXWhisperASR()
    for _ in range(3):
        asr._history_for("yt:Anime01").append("ja")
    assert asr._dominant_auto_lang("yt:Anime01") == "ja"
    assert asr._dominant_auto_lang("yt:MovieB") is None
    print("  PASSED!")


async def test_5_post_clients5_context_prepass_multilingual_f13_and_isochrony_f14():
    print("\n=== v5.0 Test 5: POST clients5 20-Turn Batch (F02), Context Pre-Pass (F11), JP/ZH/RU Nuances (F13) & Isochrony (F14) ===")
    # 5A. Inner monologue preservation + SDH cue + Russian Cyrillic & CJK cue stitcher (F13)
    assert clean_caption_text("(心の声：本当は怖いんだ)") == "本当は怖いんだ"
    txt_s, spk_s, cue_s, is_m, is_mono = clean_caption_structured("[Kenji]: (笑い) (心の声：勝ったぞ)")
    assert spk_s == "Kenji" and cue_s == "[cười]" and is_mono is True and "勝ったぞ" in txt_s

    ru_cues = [
        SubCue(pts_start=1.0, pts_end=2.2, text="Мы пойдём в", lang="ru"),
        SubCue(pts_start=4.0, pts_end=5.4, text="парк сегодня вечером.", lang="ru"),
    ]
    ru_stitched = stitch_subtitle_cues(ru_cues)
    assert len(ru_stitched) == 1 and ru_stitched[0].text == "Мы пойдём в парк сегодня вечером.", f"RU Cyrillic stitcher broke: {ru_stitched}"

    # 5B. Closed-Loop Isochrony (F14) — exact slot budget, condenser, no speed double-compounding
    assert abs(compute_slot_budget(1.0, 3.0, next_start_s=4.2) - 2.816) < 0.02
    assert abs(compute_slot_budget(1.0, 3.0, next_start_s=3.1) - 2.065) < 0.02
    condensed = condense_vietnamese_for_slot(
        "Thực sự là nói chung thì chúng ta hoàn toàn cần phải nhanh chóng rời khỏi căn phòng tối tăm này ngay lập tức đi thôi.",
        budget_s=2.0,
        syl_per_sec=4.6,
    )
    assert len(condensed) < len("Thực sự là nói chung thì chúng ta hoàn toàn cần phải nhanh chóng rời khỏi căn phòng tối tăm này ngay lập tức đi thôi.")
    r0 = estimate_rate_details("Xin chào bạn hôm nay thế nào rồi mọi thứ ổn chứ", segment_duration_seconds=2.0, base_rate="+0%")
    r10 = estimate_rate_details("Xin chào bạn hôm nay thế nào rồi mọi thứ ổn chứ", segment_duration_seconds=2.0, base_rate="+10%")
    assert r10.final_rate_percent == max(10, r0.final_rate_percent), (
        f"Rate estimator double-compounded base+requested: r0={r0.final_rate_percent}, r10={r10.final_rate_percent}"
    )

    # 5C. Live POST clients5 + Allocentric JP (`お兄ちゃんは`), Wuxia ZH (`师兄/师妹`), Formal RU (`Вы`)
    tr = FilmTranslator()
    try:
        # 20-turn scene batch via HTTP POST clients5 (F02)
        turns_20 = [
            BatchTurnInput(text=f"Line number {i + 1} in our film scene today.", source_lang="en", speaker_id="spk_1", speaker_gender="male")
            for i in range(20)
        ]
        res_20 = await tr.translate_batch(turns_20, source_lang="en", window_size=20)
        assert len(res_20) == 20 and all(bool(r.vi_text.strip()) for r in res_20), "POST clients5 20-turn batch failed!"

        # Japanese allocentric self-reference: brother referring to himself as `お兄ちゃんは` -> MUST be "Anh", NEVER "Em"!
        ja_alloc = await tr.translate_batch(
            [
                BatchTurnInput(
                    text="お兄ちゃんはもう大丈夫だから、心配しないで。",
                    source_lang="ja",
                    speaker_id="spk_bro",
                    speaker_gender="male",
                    addressee_id="spk_sis",
                    addressee_gender="female",
                )
            ],
            source_lang="ja",
        )
        print("  JP allocentric ->", ja_alloc[0].vi_text)
        assert "anh" in ja_alloc[0].vi_text.lower() and not ja_alloc[0].vi_text.lower().startswith("em "), (
            f"Allocentric JP self-reference mis-translated: {ja_alloc[0].vi_text}"
        )

        # Wuxia ZH: `师兄` -> `sư huynh`, `师妹` -> `sư muội`, `师父` -> `sư phụ`
        zh_wuxia = await tr.translate_batch(
            [
                BatchTurnInput(
                    text="师妹小心，师兄和师父马上就到宗门！",
                    source_lang="zh",
                    speaker_id="spk_wx",
                    speaker_gender="male",
                )
            ],
            source_lang="zh",
        )
        print("  ZH wuxia ->", zh_wuxia[0].vi_text)
        vi_wx = zh_wuxia[0].vi_text.lower()
        assert "sư muội" in vi_wx and "sư huynh" in vi_wx and "sư phụ" in vi_wx, f"Wuxia terms broken: {zh_wuxia[0].vi_text}"

        # Russian formal `Вы` vs informal `ты`
        ru_formal = await tr.translate_batch(
            [
                BatchTurnInput(
                    text="Профессор, Вы уверены в этом результате?",
                    source_lang="ru",
                    speaker_id="spk_st",
                    speaker_gender="male",
                    addressee_id="spk_prof",
                    addressee_gender="male",
                )
            ],
            source_lang="ru",
        )
        print("  RU formal Вы ->", ru_formal[0].vi_text, "| pair:", ru_formal[0].pronoun_pair)
        assert "mày" not in ru_formal[0].vi_text.lower() and "cậu" not in ru_formal[0].vi_text.lower()
    finally:
        await tr.close()

    # 5D. F02: Translation/Synthesis failure MUST NOT lock `_covered_ranges` so retry succeeds!
    with tempfile.TemporaryDirectory() as tmpdir:
        db = DubCache(db_path=Path(tmpdir) / "f02.sqlite3")
        cfg = DubConfig(source_lang="en", tts_engine="vieneu_turbo", voice_mode="female_north")
        pipe = RealtimeDubPipeline(cfg)
        fail_first = True

        async def _flaky_synth(**kwargs):
            nonlocal fail_first
            if fail_first:
                fail_first = False
                raise RuntimeError("Transient TTS error")
            return SynthesisResult(
                wav_bytes=b"RIFF" + b"\x00" * 512,
                sample_rate=48000,
                duration_s=1.0,
                voice_used="Trúc Ly",
                engine_used="vieneu_turbo",
                latency_s=0.05,
            )

        pipe.tts.synthesize = _flaky_synth  # type: ignore[method-assign]
        router = SourceRouter()
        la = LookaheadEngine(pipe, router, dub_cache=db)
        try:
            await router.acquire_or_heartbeat("tab_f02", SourceKind.WEB_EXTENSION, media_ref="https://www.youtube.com/watch?v=F02RetryTest", playhead_s=0.0, paused=False)
            cue = [SubCue(1.0, 3.0, "Retry me cleanly after transient failure.", "en")]
            # First run fails inside submit_cues_window cleanly (caught!) and MUST NOT mark span covered!
            t1 = la.submit_cues_window("tab_f02", SourceKind.WEB_EXTENSION, cue, stitch=False, dispatch_locally=False)
            r1 = await t1
            assert r1 == []
            # Retry MUST succeed instead of silently disappearing!
            t2 = la.submit_cues_window("tab_f02", SourceKind.WEB_EXTENSION, cue, stitch=False, dispatch_locally=False)
            r2 = await t2
            assert len(r2) == 1, "F02 violated: failed window locked _covered_ranges permanently!"
        finally:
            await la.stop_scheduler()
            db.close()
            await pipe.close()
    print("  PASSED!")


async def test_6_js_runtime_fsm_mse_splitters_cinema_f05_and_swift_f16():
    print("\n=== v5.0 Test 6: Node.js Runtime (FSM F03/F04, ISO-BMFF/WebM F06, TimeRanges F07, Fake-TS F01), Cinema F05 & Swift F16 ===")
    hook_js = str(ROOT_DIR / "extension" / "page_hook.js")
    ext_js = str(ROOT_DIR / "extension" / "content_player_sync.js")
    cin_js = str(ROOT_DIR / "web" / "cinema.js")

    node_script = r"""
      const fs = require('fs');
      const vm = require('vm');
      const ctx = {
        console, Math, Number, String, Array, Set, Map, Intl, RegExp, Object,
        Uint8Array, ArrayBuffer, DataView, URL, isFinite
      };
      ctx.globalThis = ctx;
      vm.createContext(ctx);
      vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), ctx);
      vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
      vm.runInContext(fs.readFileSync(process.argv[3], 'utf8'), ctx);

      const ph = ctx.__vibedubPageHookExports;
      const ex = ctx.__vibedubSyncExports;
      const cx = ctx.__vibedubCinemaExports;
      if (!ph || !ex || !cx) throw new Error('Missing v5.0 JS exports');

      // 1. F06: Byte-exact ISO-BMFF splitter on combined [ftyp(16) + moov(24) + moof(20) + mdat(32)]
      function makeBox(fourcc, bodyLen) {
        const size = 8 + bodyLen;
        const b = new Uint8Array(size);
        const dv = new DataView(b.buffer);
        dv.setUint32(0, size, false);
        for (let i = 0; i < 4; i++) b[4 + i] = fourcc.charCodeAt(i);
        return b;
      }
      const ftyp = makeBox('ftyp', 8);
      const moov = makeBox('moov', 16);
      const moof = makeBox('moof', 12);
      const mdat = makeBox('mdat', 24);
      const combined = new Uint8Array(ftyp.length + moov.length + moof.length + mdat.length);
      combined.set(ftyp, 0);
      combined.set(moov, 16);
      combined.set(moof, 40);
      combined.set(mdat, 60);
      const splitMp4 = ph.splitIsoBmffInitAndMedia(combined);
      if (!splitMp4.initBytes || splitMp4.initBytes.length !== 40) {
        throw new Error('ISO-BMFF initBytes mismatch: ' + (splitMp4.initBytes && splitMp4.initBytes.length));
      }
      if (!splitMp4.mediaBytes || splitMp4.mediaBytes.length !== 52) {
        throw new Error('ISO-BMFF mediaBytes mismatch: ' + (splitMp4.mediaBytes && splitMp4.mediaBytes.length));
      }

      // 2. F06: WebM EBML + Cluster splitter
      const webm = new Uint8Array(40);
      webm.set([0x1a, 0x45, 0xdf, 0xa3], 0);
      webm.set([0x1f, 0x43, 0xb6, 0x75], 18);
      const splitWebm = ph.splitWebmInitAndCluster(webm);
      if (!splitWebm.initBytes || splitWebm.initBytes.length !== 18 || !splitWebm.mediaBytes || splitWebm.mediaBytes.length !== 22) {
        throw new Error('WebM splitter mismatch');
      }

      // 3. F07: Multi-range TimeRanges diff on backward seek [10..20] added before existing [100..120]
      const deltaBack = ph.diffTimeRanges([[100.0, 120.0]], [[10.0, 20.0], [100.0, 120.0]]);
      if (!deltaBack || deltaBack.pts_start !== 10.0 || deltaBack.pts_end !== 20.0) {
        throw new Error('Backward seek TimeRanges diff failed: ' + JSON.stringify(deltaBack));
      }

      // 4. F01: Fake-PNG MPEG-TS stripper
      const ts = new Uint8Array(64 + 188 * 3);
      ts[64] = 0x47; ts[64 + 188] = 0x47; ts[64 + 376] = 0x47;
      const stripped = ph.stripFakeTsHeader(ts);
      if (stripped.length !== 188 * 3 || stripped[0] !== 0x47) {
        throw new Error('JS stripFakeTsHeader failed');
      }

      // 5. F03 & F04: 4-State Strict Readiness Gate FSM (Cold-Open + Instant Seek + Stale Flush Rejection)
      const fsm = ex.createReadinessGateFSM({ requiredSegments: 2, coldOpenLeadS: 4.5, maxHoldMs: 10000 });
      // Cold-Open: first cue at 6.0s -> play immediately without blocking!
      fsm.setFirstKnownCuePts(6.0);
      const cold = fsm.onPlayRequest(0.0, [], 1000);
      if (cold.shouldHold || cold.reason !== 'cold_open_fast_start') {
        throw new Error('Cold-Open fast-start failed: ' + JSON.stringify(cold));
      }
      // Immediate dialogue at 1.0s with empty buffer -> MUST hold in INITIAL_BUFFERING until 2 segments decoded
      fsm.reset();
      fsm.setFirstKnownCuePts(1.0);
      const hold = fsm.onPlayRequest(0.0, [], 2000);
      if (!hold.shouldHold || fsm.getState() !== 'INITIAL_BUFFERING') {
        throw new Error('Initial buffering gate failed');
      }
      const prog1 = fsm.onSegmentDecoded([{ pts_start: 1.0, pts_end: 3.0 }], 2500);
      if (prog1.ready) throw new Error('Should wait for 2nd segment before releasing initial gate');
      const prog2 = fsm.onSegmentDecoded([{ pts_start: 1.0, pts_end: 3.0 }, { pts_start: 3.2, pts_end: 5.5 }], 3000);
      if (!prog2.ready || fsm.getState() !== 'PLAYING') throw new Error('Should release gate on 2nd ready segment');

      // Instant 0ms seek inside already-ready buffer
      const seekHit = fsm.onSeekRequest(1.5, [{ pts_start: 1.0, pts_end: 3.0 }], 4000);
      if (seekHit.shouldHold || !seekHit.instantSeek) throw new Error('Instant buffered seek failed');

      // F04: Stale seek flush rejection
      fsm.onServerEpoch(5);
      if (fsm.shouldAcceptFlush(5, 'seek') !== false) throw new Error('Stale seek flush epoch=5 should be rejected!');
      if (fsm.shouldAcceptFlush(6, 'seek') !== true) throw new Error('New seek flush epoch=6 should be accepted!');

      // 6. F13 JS client: inner monologue & Cyrillic word extraction
      if (ex.cleanCaptionClient('(心の声：本当に？)') !== '本当に？') {
        throw new Error('JS inner monologue stripped!');
      }
      if (ex.getLastNormalizedWordClient('Мы идём в') !== 'в') {
        throw new Error('JS Cyrillic word extraction broken!');
      }

      // Cinema FSM export check
      const cfsm = cx.createReadinessGateFSM({ requiredSegments: 1 });
      if (cfsm.getState() !== 'IDLE') throw new Error('Cinema FSM init failed');
      console.log(JSON.stringify({ ok: true }));
    """
    proc = subprocess.run(["node", "-e", node_script, hook_js, ext_js, cin_js], capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout.strip())["ok"] is True

    # Cinema F05: Accurate MKV seek command + initial_ready_segments in to_dict()
    router = SourceRouter()
    pipe = RealtimeDubPipeline(DubConfig())
    la = LookaheadEngine(pipe, router)
    scout = CinemaScout(la, router)
    scout.current_media = CinemaMediaInfo(
        session_id="cin_test_1",
        title="Test.mkv",
        media_source="/tmp/test.mkv",
        audio_source="/tmp/test.mkv",
        is_local_file=True,
        duration_s=3600.0,
        video_codec="h264",
        needs_fmp4_remux=True,
    )
    cmd_start = scout.build_fmp4_remux_cmd(start_s=0.0)
    assert "-c:v" in cmd_start and "copy" in cmd_start
    cmd_seek = scout.build_fmp4_remux_cmd(start_s=60.0)
    assert "-ss" in cmd_seek and "56.000" in cmd_seek and "4.000" in cmd_seek and "libx264" in cmd_seek
    assert "initial_ready_segments" in scout.current_media.to_dict()

    # F16: SourceRouter `native_audio_playback` & Swift source checks
    await router.acquire_or_heartbeat("mpv_ipc", SourceKind.CINEMA_OR_MPV, label="IINA", playhead_s=10.0)
    ctrl_mpv = router._build_native_control_payload()
    assert ctrl_mpv["native_audio_playback"] is True and ctrl_mpv["suspend_live_tap"] is True

    await router.release("mpv_ipc")
    await router.acquire_or_heartbeat("web_tab_9", SourceKind.WEB_EXTENSION, label="YouTube", playhead_s=1.0, takeover=True)
    ctrl_web = router._build_native_control_payload()
    assert ctrl_web["native_audio_playback"] is False

    swift_src = (ROOT_DIR / "native" / "VibeDubApp.swift").read_text(encoding="utf-8")
    assert "beginActivity(" in swift_src and ".latencyCritical" in swift_src and "proc.qualityOfService = .userInitiated" in swift_src
    assert "!nativeAudioPlayback" in swift_src and '"5.0.0"' in swift_src
    la.dub_cache.close()
    print("  PASSED!")


async def test_7_binary_ws_server_and_peak_rss():
    print("\n=== v5.0 Test 7: Binary FLAC WS Frame Negotiation & Peak RSS (< 2.2 GB) ===")
    from fastapi.testclient import TestClient
    from vibedub import server as srv

    # Verify /api/health, /api/vod/status & Binary WS frame delivery on `/ws/web-lookahead` without playing speakers!
    client = TestClient(srv.app)
    rh = client.get("/api/health")
    assert rh.status_code == 200 and rh.json()["release"] == "5.0.0"

    rv = client.get("/api/vod/status")
    assert rv.status_code == 200 and rv.json()["ok"] is True and "cit_bridge" in rv.json()

    # Verify binary WS negotiation (`binary_audio: true`) and actual binary FLAC frame delivery
    with client.websocket_connect("/ws/web-lookahead") as ws:
        ws.send_text(json.dumps({"type": "hello", "source_id": "test_bin_tab", "binary_audio": True, "media_url": "https://www.youtube.com/watch?v=BinWsTest01"}))
        ack = None
        for _ in range(4):
            m = json.loads(ws.receive_text())
            if m.get("type") == "lease_ack":
                ack = m
                break
        assert ack is not None and ack["binary_audio"] is True

        # Trigger a real ScheduledDubSegment with FLAC payload over the negotiated Binary WS!
        from vibedub.lookahead_engine import ScheduledDubSegment
        from vibedub.pipeline import DubbedUtterance

        t_bin = np.linspace(0, 0.25, 12000, dtype=np.float32)
        flac_bin = encode_flac_bytes((0.18 * np.sin(2 * np.pi * 240 * t_bin)).astype(np.float32), 48000)
        utt_bin = DubbedUtterance(
            seq=1, source_lang="en", source_text="Hello binary WS", vi_text="Xin chào WS nhị phân",
            emotion="neutral", emotion_vi="Tự nhiên", gender="male", voice_used="Hải Đăng",
            tts_engine="vieneu_turbo", translator_engine="cinema_fast", wav_bytes=b"",
            sample_rate=48000, audio_duration_s=0.25, asr_ms=0, translate_ms=0, tts_ms=0,
            total_ms=0, timestamp=time.time(),
        )
        seg_bin = ScheduledDubSegment(
            seg_id="seg_bin_1", source_id="test_bin_tab", source_kind=SourceKind.WEB_EXTENSION,
            play_epoch=ack["play_epoch"], pts_start=1.0, pts_end=1.25, wav_bytes=b"",
            flac_bytes=flac_bin, sample_rate=48000, duration_s=0.25, utterance=utt_bin,
        )
        await srv.state._on_lookahead_segment_ready(seg_bin)
        raw_frame = ws.receive_bytes()
        meta_rx, flac_rx = unpack_binary_ws_frame(raw_frame)
        assert meta_rx["type"] == "scheduled_dub" and meta_rx["seg_id"] == "seg_bin_1"
        assert meta_rx["audio_format"] == "flac" and "wav_b64" not in meta_rx
        assert flac_rx == flac_bin and flac_rx[:4] == b"fLaC"

    # Peak RSS check on macOS (`ru_maxrss` is in bytes on Darwin!)
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gb = rss_bytes / (1024 ** 3) if sys.platform == "darwin" else rss_bytes / (1024 ** 2)
    print(f"  Peak RSS during full v5.0 Studio 48kHz + Clone + DB + Cluster suite: {rss_gb:.3f} GB")
    assert rss_gb < 2.2, f"Peak RSS exceeded 2.2 GB budget: {rss_gb:.3f} GB"
    print("  PASSED!")


async def test_8_regression_hardening_integration():
    print("\n=== v5.0 Test 8: Regression Hardening (Active YT Ingest + DB Replay, Contiguous Carry, Clone DB, Cinema Key & HLS Prefetch) ===")
    import vibedub.lookahead_engine as la_mod
    from vibedub.dub_cache import decode_ref_codes_blob, encode_ref_codes_blob
    from vibedub.lookahead_engine import ScheduledDubSegment, scan_utterances_with_pts
    from vibedub.speaker_tracker import SpeakerTracker, load_vod_cast_profiles
    from vibedub.translator import TranslationResult
    from vibedub.tts_engine import SynthesisResult
    from vibedub.vod_extractor import (
        ExtractedCue,
        YouTubeExtractResult,
        _rewrite_timedtext_fmt_json3,
        fetch_youtube_innertube_bundle,
        parse_caption_payload_to_extracted_cues,
        select_original_ytdlp_audio_format,
        select_youtube_caption_track,
        strip_fake_ts_header,
    )

    # 1. F01: `_rewrite_timedtext_fmt_json3` MUST replace `&fmt=srv3` (case-insensitive & multi-fmt), never duplicate `fmt=`
    srv3_url = "https://www.youtube.com/api/timedtext?v=abc12345678&FMT=srv3&fmt=vtt&lang=en"
    rewritten = _rewrite_timedtext_fmt_json3(srv3_url)
    assert rewritten.lower().count("fmt=") == 1 and "fmt=json3" in rewritten and "srv3" not in rewritten and "vtt" not in rewritten

    # Reject HTML HTTP 429 Sorry pages, handle empty XML `d=""` safely, and parse BOM + rolling VTT cleanly
    sorry_html = "<!DOCTYPE html><html><head><title>Sorry...</title></head><body><p>Unusual traffic detected</p></body></html>"
    bad_cues, bad_fmt = parse_caption_payload_to_extracted_cues(sorry_html, default_lang="en")
    assert bad_cues == [] and bad_fmt == "html_error"
    xml_empty_d, xml_fmt = parse_caption_payload_to_extracted_cues(
        '<timedtext format="3"><body><p t="1000" d="">[laughs] Hello safe XML!</p></body></timedtext>',
        default_lang="en",
    )
    assert xml_fmt == "xml" and len(xml_empty_d) == 1 and xml_empty_d[0].inline_cue == "[cười]"
    bom_vtt = (
        "\ufeffWEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000\n"
        "[Music]\n\n"
        "00:00:03.100 --> 00:00:05.000\n"
        "<00:00:03.200><c>Welcome</c> back\n\n"
        "00:00:05.000 --> 00:00:07.000\n"
        "Welcome back\n"
        "<00:00:05.500><c>everyone</c> today!\n"
    )
    vtt_cues, vtt_fmt = parse_caption_payload_to_extracted_cues(bom_vtt, default_lang="en")
    assert vtt_fmt == "vtt" and len(vtt_cues) == 2 and vtt_cues[0].text == "Welcome back" and vtt_cues[1].text == "everyone today!"
    tlang_pick, tlang_vi = select_youtube_caption_track(
        [
            {"languageCode": "en", "baseUrl": "https://www.youtube.com/api/timedtext?v=abc&lang=ja&tlang=en"},
            {"languageCode": "ja", "kind": "asr", "vssId": "a.ja", "baseUrl": "https://www.youtube.com/api/timedtext?v=abc&lang=ja"},
        ],
        preferred_lang="auto",
    )
    assert tlang_vi is False and tlang_pick is not None and tlang_pick["languageCode"] == "ja"

    # Live InnerTube check on short public video `jNQXAC9IVRw` (CC OFF!)
    live_yt = await fetch_youtube_innertube_bundle("jNQXAC9IVRw")
    assert live_yt.media_key == "yt:jNQXAC9IVRw" and live_yt.canonical_url == "https://www.youtube.com/watch?v=jNQXAC9IVRw"
    assert live_yt.title and live_yt.audio_url and "fmt=json3" in live_yt.caption_url
    assert live_yt.caption_http_status in (200, 429), f"Unexpected timedtext HTTP status: {live_yt.caption_http_status}"
    if live_yt.caption_http_status == 200:
        assert len(live_yt.cues) >= 3 and live_yt.timeline_source == "innertube_json3", f"Expected live cues, got {len(live_yt.cues)}"
    else:
        print(f"  [Live Note] YouTube timedtext returned HTTP {live_yt.caption_http_status} on this IP -> verifying 429 Browser Relay & Audio Fallback below!")
        assert len(live_yt.cues) == 0

    # Native-VI ASR + manual EN sub MUST still detect Native-VI when preferred_lang="auto"
    trk_vi, is_vi_with_en = select_youtube_caption_track(
        [
            {"languageCode": "vi", "kind": "asr", "vssId": "a.vi", "baseUrl": "https://yt/vi"},
            {"languageCode": "en", "vssId": ".en", "baseUrl": "https://yt/en"},
        ],
        preferred_lang="auto",
    )
    assert trk_vi is None and is_vi_with_en is True

    # F17: yt-dlp format selector rejects `-drc` and `dubbed` tracks
    ytdlp_pick = select_original_ytdlp_audio_format(
        [
            {"format_id": "139-drc", "acodec": "mp4a.40.5", "vcodec": "none", "abr": 48.8, "format_note": "low, DRC", "url": "https://bad/drc"},
            {"format_id": "139-0", "acodec": "mp4a.40.5", "vcodec": "none", "abr": 48.8, "format_note": "Spanish (dubbed)", "language_preference": -10, "url": "https://bad/es"},
            {"format_id": "250", "acodec": "opus", "vcodec": "none", "abr": 61.0, "format_note": "English (original)", "language_preference": 10, "url": "https://good/250"},
        ]
    )
    assert ytdlp_pick is not None and ytdlp_pick["url"] == "https://good/250"

    # 2. F01: strip_fake_ts_header on exact 2-packet TS after fake PNG header
    fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 56
    two_pkts = bytes([0x47] + [0x22] * 187) * 2
    assert strip_fake_ts_header(fake_png + two_pkts) == two_pkts

    # 3. F09: Contiguous VOD VAD carry_tail_out unpacks `(carry_pts: float, carry_pcm: np.ndarray)` cleanly
    # Synthesize a real spoken clip split right across a chunk boundary!
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
        aiff_p = tf.name
    try:
        subprocess.run(["say", "-v", "Daniel", "-o", aiff_p, "We must finish building the entire backbone today without interruption."], check=True)
        pr = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", aiff_p, "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
            capture_output=True, check=True,
        )
        speech_16k, _ = sf.read(io.BytesIO(pr.stdout), dtype="float32")
    finally:
        if os.path.exists(aiff_p):
            os.unlink(aiff_p)
    padded_speech = np.concatenate([np.zeros(4000, dtype=np.float32), speech_16k.astype(np.float32), np.zeros(14000, dtype=np.float32)])
    cut_pt = 4000 + len(speech_16k) // 2
    chunk1 = padded_speech[:cut_pt]
    chunk2 = padded_speech[cut_pt:]
    carry_out: list[tuple[float, np.ndarray]] = []
    spans1 = scan_utterances_with_pts(chunk1, pts_offset_s=0.0, vod_mode=True, flush_tail=False, carry_tail_out=carry_out)
    assert len(carry_out) == 1, "Mid-sentence chunk boundary must emit carry_tail_out!"
    c_pts, c_pcm = carry_out[0]
    assert isinstance(c_pts, float) and isinstance(c_pcm, np.ndarray) and c_pcm.size > 1600
    joined_chunk2 = np.concatenate([c_pcm, chunk2])
    spans2 = scan_utterances_with_pts(joined_chunk2, pts_offset_s=c_pts, vod_mode=True, flush_tail=True)
    assert len(spans1) == 0 and len(spans2) >= 1 and spans2[0].pts_end - spans2[0].pts_start >= 1.5

    # 4. Zero-Disk actor clone persistence in SQLite `vod_cast` + reload via `load_vod_cast_profiles`
    with tempfile.TemporaryDirectory() as td:
        db = DubCache(db_path=Path(td) / "vod_clone.sqlite3")
        clone_emb = np.linspace(-0.5, 0.5, 192, dtype=np.float32)
        clone_codes = np.arange(25 * 16, dtype=np.int64).reshape(25, 16)
        blob_codes = encode_ref_codes_blob(clone_codes)
        dec_codes = decode_ref_codes_blob(blob_codes)
        assert dec_codes is not None and np.array_equal(dec_codes, clone_codes)
        db.upsert_vod_cast(
            [
                VODCastRecord(
                    media_key="yt:CloneTest01",
                    speaker_id="spk_1",
                    display_name="Lead Male",
                    gender="male",
                    voice_id="Hải Đăng",
                    centroid_f32=clone_emb.tobytes(),
                    clone_emb_blob=clone_emb.tobytes(),
                    ref_codes_blob=blob_codes,
                )
            ]
        )
        reloaded_rows = db.get_vod_cast("yt:CloneTest01")
        tr_fresh = SpeakerTracker()
        assert load_vod_cast_profiles(tr_fresh, reloaded_rows) == 1
        prof_reloaded = tr_fresh.get_character("spk_1")
        assert prof_reloaded is not None and prof_reloaded.clone_speaker_emb is not None and prof_reloaded.clone_ref_codes is not None
        assert np.allclose(prof_reloaded.clone_speaker_emb, clone_emb) and np.array_equal(prof_reloaded.clone_ref_codes, clone_codes)

        # 5. End-to-End `ingest_active_youtube` -> exact `vod_extractor` signature + global `seg_index` + DB-First Seek Replay!
        router = SourceRouter()
        pipe = RealtimeDubPipeline(DubConfig(source_lang="en", tts_engine="vieneu_turbo", speaker_tracking=False))
        la = LookaheadEngine(pipe, router, dub_cache=db)
        la.start_scheduler()

        synth_calls = 0
        t_syn = np.linspace(0, 0.4, 19200, dtype=np.float32)
        fake_flac = encode_flac_bytes((0.15 * np.sin(2 * np.pi * 220 * t_syn)).astype(np.float32), 48000)

        async def _fake_tr_batch(**kwargs):
            turns = kwargs["turns"]
            return [
                TranslationResult(t.text, "en", f"Dịch: {t.text}", "neutral", "", 0.01, "mock")
                for t in turns
            ]

        async def _fake_synth(**kwargs):
            nonlocal synth_calls
            synth_calls += 1
            return SynthesisResult(
                wav_bytes=b"", flac_bytes=fake_flac, sample_rate=48000, duration_s=0.4,
                voice_used="Hải Đăng", engine_used="vieneu_turbo", latency_s=0.01,
            )

        pipe.translator.translate_batch = _fake_tr_batch  # type: ignore[method-assign]
        pipe.tts.synthesize = _fake_synth  # type: ignore[method-assign]

        emitted: list[ScheduledDubSegment] = []

        async def _on_ready(seg: ScheduledDubSegment):
            emitted.append(seg)

        la.on_segment_ready(_on_ready)

        fake_bundle = YouTubeExtractResult(
            video_id="TestIngest1",
            title="Active Ingest Regression",
            duration_s=180.0,
            source_lang="en",
            is_native_vi=False,
            cues=[
                ExtractedCue(pts_start=1.0, pts_end=3.0, text="Opening line one.", lang="en"),
                ExtractedCue(pts_start=4.0, pts_end=6.0, text="Opening line two.", lang="en"),
                ExtractedCue(pts_start=26.0, pts_end=28.0, text="Later line at P1.", lang="en"),
                ExtractedCue(pts_start=72.0, pts_end=75.0, text="Background line at P2.", lang="en"),
            ],
            audio_url="https://mock.googlevideo.com/audio139",
            audio_itag=139,
            audio_bitrate=48800,
            canonical_url="https://www.youtube.com/watch?v=TestIngest1",
            media_key="yt:TestIngest1",
            timeline_source="innertube_json3",
        )
        slice_calls: list[tuple[str, float, float, str]] = []

        async def _fake_fetch_bundle(vid, preferred_lang="auto", timeout_s=8.0):
            return fake_bundle

        async def _fake_fetch_slice(video_id, start_s, duration_s, *, audio_url="", bitrate_bps=48800, timeout_s=12.0):
            slice_calls.append((video_id, start_s, duration_s, audio_url))
            return np.zeros(16000 * 2, dtype=np.float32)

        orig_fb = la_mod.fetch_youtube_innertube_bundle
        orig_fs = la_mod.fetch_youtube_audio_slice_pcm16k
        la_mod.fetch_youtube_innertube_bundle = _fake_fetch_bundle
        la_mod.fetch_youtube_audio_slice_pcm16k = _fake_fetch_slice
        try:
            await router.acquire_or_heartbeat(
                "web_tab_ing", SourceKind.WEB_EXTENSION, label="YT Active",
                media_ref="https://www.youtube.com/watch?v=TestIngest1", playhead_s=0.0, takeover=True,
            )
            ing = await la.ingest_active_youtube(
                "web_tab_ing", SourceKind.WEB_EXTENSION, "https://www.youtube.com/watch?v=TestIngest1",
                playhead_s=0.0, preferred_lang="auto", dispatch_locally=False,
            )
            assert ing["ok"] is True and ing["media_key"] == "yt:TestIngest1"
            assert ing["p0_dispatched"] == 2 and ing["p1_queued"] == 1 and ing["p2_queued"] == 1
            assert ing["first_cue_pts_s"] == 1.0
            assert len(slice_calls) >= 1 and slice_calls[0][0] == "TestIngest1" and slice_calls[0][3] == "https://mock.googlevideo.com/audio139"

            # Wait for P0 + P1 + P2 to finish
            for _ in range(40):
                await asyncio.sleep(0.05)
                rows_all = db.get_vod_segments("yt:TestIngest1", include_audio=False)
                if all(r.state == "AUDIO_READY" for r in rows_all):
                    break

            rows_all = db.get_vod_segments("yt:TestIngest1", include_audio=True)
            assert len(rows_all) == 4
            # Verify canonical global seg_index alignment: P1/P2 did NOT overwrite row 0 or 1!
            assert rows_all[0].seg_index == 0 and rows_all[0].vi_text == "Dịch: Opening line one." and rows_all[0].audio_flac[:4] == b"fLaC"
            assert rows_all[2].seg_index == 2 and rows_all[2].vi_text == "Dịch: Later line at P1." and rows_all[2].audio_flac[:4] == b"fLaC"
            assert rows_all[3].seg_index == 3 and rows_all[3].vi_text == "Dịch: Background line at P2." and rows_all[3].audio_flac[:4] == b"fLaC"
            calls_before_seek = synth_calls

            # Seek to t=70s -> MUST replay row 3 directly from SQLite `vod_segments` with ZERO extra TTS calls!
            await router.on_seek("web_tab_ing", 70.0)
            emitted_before = len(emitted)
            disp_seek = await la.dispatch_vod_window_from_db("web_tab_ing", SourceKind.WEB_EXTENSION, 70.0, dispatch_locally=False)
            assert disp_seek["replayed_ready"] >= 1 and synth_calls == calls_before_seek
            assert len(emitted) > emitted_before and emitted[-1].seg_index == 3 and emitted[-1].flac_bytes[:4] == b"fLaC"

            # 5B. Deterministic HTTP 429 -> Browser Relay Fallback (`browser_caption_fetcher`) recovery!
            relay_calls: list[tuple[str, str, str]] = []
            relay_json3 = json.dumps(
                {
                    "events": [
                        {"tStartMs": 1000, "dDurationMs": 2000, "segs": [{"utf8": "[laughs] Welcome back to the show."}]},
                        {"tStartMs": 3500, "dDurationMs": 2200, "segs": [{"utf8": "♪ Singing the opening theme ♪"}]},
                        {"tStartMs": 6200, "dDurationMs": 2500, "segs": [{"utf8": "Let us dive right into the story."}]},
                    ]
                }
            )
            bundle_429 = YouTubeExtractResult(
                video_id="Relay429Vid",
                title="Rate Limited Video",
                duration_s=120.0,
                source_lang="en",
                is_native_vi=False,
                cues=[],
                audio_url="https://mock.googlevideo.com/audio429",
                audio_itag=139,
                audio_bitrate=48800,
                caption_url="https://www.youtube.com/api/timedtext?v=Relay429Vid&fmt=json3",
                caption_http_status=429,
                canonical_url="https://www.youtube.com/watch?v=Relay429Vid",
                media_key="yt:Relay429Vid",
                timeline_source="none",
            )

            async def _fake_fetch_429(vid, preferred_lang="auto", timeout_s=8.0):
                return YouTubeExtractResult(**{**bundle_429.__dict__, "cues": []})

            async def _mock_browser_relay(cap_url: str, mk: str, slang: str) -> Optional[str]:
                relay_calls.append((cap_url, mk, slang))
                return relay_json3

            la_mod.fetch_youtube_innertube_bundle = _fake_fetch_429
            await router.acquire_or_heartbeat(
                "web_tab_429", SourceKind.WEB_EXTENSION, label="YT 429 Relay",
                media_ref="https://www.youtube.com/watch?v=Relay429Vid", playhead_s=0.0, takeover=True,
            )
            ing_relay = await la.ingest_active_youtube(
                "web_tab_429", SourceKind.WEB_EXTENSION, "https://www.youtube.com/watch?v=Relay429Vid",
                playhead_s=0.0, preferred_lang="auto", dispatch_locally=False,
                browser_caption_fetcher=_mock_browser_relay,
            )
            assert ing_relay["ok"] is True and ing_relay["caption_http_status"] == 429
            assert ing_relay["timeline_source"] == "browser_relay_json3" and ing_relay["total_cues"] >= 2
            assert len(relay_calls) == 1 and relay_calls[0][1] == "yt:Relay429Vid" and "fmt=json3" in relay_calls[0][0]
            relay_rows = db.get_vod_segments("yt:Relay429Vid", include_audio=False)
            assert any(r.inline_cue == "[cười]" for r in relay_rows), "Relay JSON3 must preserve SDH inline cue!"
            assert any(r.state == "MUSIC_PASSTHROUGH" for r in relay_rows), "Relay JSON3 must preserve OP/ED music passthrough!"

            # 5C. Deterministic HTTP 429 -> Browser-First Prefetched `subtitle_payload` (0 extra relay calls!)
            relay_calls.clear()
            ing_prefetched = await la.ingest_active_youtube(
                "web_tab_429", SourceKind.WEB_EXTENSION, "https://www.youtube.com/watch?v=Relay429Vid",
                playhead_s=0.0, preferred_lang="auto", dispatch_locally=False,
                browser_caption_fetcher=_mock_browser_relay,
                prefetched_caption_body=relay_json3,
                prefetched_caption_lang="en",
            )
            assert ing_prefetched["ok"] is True and ing_prefetched["timeline_source"] == "browser_prefetched_json3"
            assert len(relay_calls) == 0, "Prefetched browser caption must skip redundant WS relay!"

            # 5D. Deterministic HTTP 429 -> Headless / Cinema Audio Pre-Transcription Fallback (Zone-0 audio_url -> VAD+Whisper)
            audio_win_calls: list[tuple[str, float, int, bool]] = []
            orig_submit_audio = la.submit_audio_window

            def _spy_submit_audio(
                source_id, source_kind, pts_offset_s, pcm_16k,
                source_lang=None, dispatch_locally=True, priority=PriorityLevel.P0_URGENT,
                vod_mode=True, contiguous_stream=False,
            ):
                audio_win_calls.append((source_id, float(pts_offset_s), len(pcm_16k), bool(vod_mode)))
                return asyncio.create_task(asyncio.sleep(0))

            la.submit_audio_window = _spy_submit_audio  # type: ignore[method-assign]
            try:
                ing_audio_fb = await la.ingest_active_youtube(
                    "web_tab_429", SourceKind.WEB_EXTENSION, "https://www.youtube.com/watch?v=Relay429Vid",
                    playhead_s=0.0, preferred_lang="auto", dispatch_locally=False,
                    browser_caption_fetcher=None,
                    audio_fallback_if_no_captions=True,
                )
            finally:
                la.submit_audio_window = orig_submit_audio  # type: ignore[method-assign]
            assert ing_audio_fb["ok"] is True and ing_audio_fb["caption_http_status"] == 429
            assert ing_audio_fb["fallback_mode"] == "audio_pretranscription"
            assert ing_audio_fb["timeline_source"] == "innertube_audio_asr_fallback"
            assert ing_audio_fb["audio_fallback_dispatched"] is True and ing_audio_fb["has_zone0_audio"] is True
            assert len(audio_win_calls) == 1 and audio_win_calls[0][2] >= 1600 and audio_win_calls[0][3] is True

            # 5E. FastAPI `/ws/web-lookahead` live Backend-to-Browser Relay round-trip (`fetch_caption_url` <-> `caption_url_result`)
            from fastapi.testclient import TestClient
            from vibedub import server as srv

            ws_client = TestClient(srv.app)
            srv.state._browser_caption_cache.pop("yt:WsRelay1234", None)
            srv.state._browser_caption_cache.pop("yt:WsPrefetch9", None)
            with ws_client.websocket_connect("/ws/web-lookahead") as ws_rel:
                ws_rel.send_text(json.dumps({"type": "hello", "source_id": "tab_relay_e2e", "media_url": "https://www.youtube.com/watch?v=WsRelay1234"}))
                ack_rel = None
                for _ in range(4):
                    m_rel = json.loads(ws_rel.receive_text())
                    if m_rel.get("type") == "lease_ack":
                        ack_rel = m_rel
                        break
                assert ack_rel is not None

                async def _drive_relay():
                    return await srv.state.request_browser_caption_fetch(
                        "tab_relay_e2e",
                        "https://www.youtube.com/api/timedtext?v=WsRelay1234&fmt=json3",
                        "yt:WsRelay1234",
                        "en",
                        timeout_s=3.5,
                    )

                # Schedule backend relay on the exact WS portal loop; client receives `fetch_caption_url` and replies `caption_url_result`!
                fut_relay = ws_rel.portal.start_task_soon(_drive_relay)
                req_msg = None
                for _ in range(4):
                    m_in = json.loads(ws_rel.receive_text())
                    if m_in.get("type") == "fetch_caption_url":
                        req_msg = m_in
                        break
                assert req_msg is not None and req_msg["media_key"] == "yt:WsRelay1234" and req_msg["req_id"]
                assert "fmt=json3" in req_msg["url"] and req_msg["source_lang"] == "en"

                ws_rel.send_text(
                    json.dumps(
                        {
                            "type": "caption_url_result",
                            "source_id": "tab_relay_e2e",
                            "req_id": req_msg["req_id"],
                            "ok": True,
                            "status": 200,
                            "url": req_msg["url"],
                            "media_key": "yt:WsRelay1234",
                            "caption_lang": "en",
                            "body": relay_json3,
                        }
                    )
                )
                relayed_body = fut_relay.result(timeout=4.0)
                assert relayed_body == relay_json3

                # Also verify Browser-First `subtitle_payload` populates cache and satisfies relay in 0ms!
                ws_rel.send_text(
                    json.dumps(
                        {
                            "type": "subtitle_payload",
                            "source_id": "tab_relay_e2e",
                            "media_key": "yt:WsPrefetch9",
                            "media_url": "https://www.youtube.com/watch?v=WsPrefetch9",
                            "url": "https://www.youtube.com/api/timedtext?v=WsPrefetch9&fmt=json3",
                            "format": "json3",
                            "caption_lang": "ja",
                            "raw": relay_json3,
                        }
                    )
                )
                ws_rel.send_text(json.dumps({"type": "ad_state", "source_id": "tab_relay_e2e", "is_ad": False}))
                _ = ws_rel.receive_text()
                cached_ws = srv.state.get_cached_browser_caption("yt:WsPrefetch9")
                assert cached_ws is not None and cached_ws[0] == relay_json3 and cached_ws[1] == "ja"
                fast_cap = ws_rel.portal.call(
                    srv.state.request_browser_caption_fetch,
                    "tab_relay_e2e",
                    "https://www.youtube.com/api/timedtext?v=WsPrefetch9&fmt=json3",
                    "yt:WsPrefetch9",
                    "ja",
                )
                assert fast_cap == relay_json3

                # 5F. SourceRouter blob: guard + equivalent YouTube URL (&t=15s) MUST NOT flush or overwrite canonical media_ref!
                flushes_blob: list[tuple[str, str, int]] = []
                router_blob = SourceRouter()

                async def _rec_flush(sid_f: str, reason_f: str, _pts: float, ep_f: int):
                    flushes_blob.append((sid_f, reason_f, ep_f))

                router_blob.on_flush_source(_rec_flush)
                await router_blob.acquire_or_heartbeat(
                    "tab_blob", SourceKind.WEB_EXTENSION, media_ref="https://www.youtube.com/watch?v=jNQXAC9IVRw", playhead_s=0.0, takeover=True
                )
                await router_blob.acquire_or_heartbeat(
                    "tab_blob", SourceKind.WEB_EXTENSION, media_ref="blob:https://www.youtube.com/1111-2222", playhead_s=0.1
                )
                await router_blob.acquire_or_heartbeat(
                    "tab_blob", SourceKind.WEB_EXTENSION, media_ref="https://www.youtube.com/watch?v=jNQXAC9IVRw&t=15s", playhead_s=15.0
                )
                assert flushes_blob == [], f"Spurious media_change flush on blob/t= URL: {flushes_blob}"
                assert router_blob.active_lease is not None and router_blob.active_lease.media_ref == "https://www.youtube.com/watch?v=jNQXAC9IVRw"

                # 5G. Repeated 1.2s heartbeats calling `dispatch_vod_window_from_db` MUST NOT spam duplicate P0/P1 jobs!
                db.upsert_vod_segments(
                    [
                        VODSegmentRecord(media_key="yt:DedupHbVid1", seg_index=0, start_s=1.0, end_s=3.0, source_text="First line.", state="CUE_PARSED", source_lang="en"),
                        VODSegmentRecord(media_key="yt:DedupHbVid1", seg_index=1, start_s=30.0, end_s=33.0, source_text="P1 line.", state="CUE_PARSED", source_lang="en"),
                    ]
                )
                await router_blob.acquire_or_heartbeat(
                    "tab_hb_dedup", SourceKind.WEB_EXTENSION, media_ref="https://www.youtube.com/watch?v=DedupHbVid1", playhead_s=0.0, takeover=True
                )
                la_hb = LookaheadEngine(pipe, router_blob, dub_cache=db)
                hb_sub_calls = 0

                def _spy_hb_sub(*a, **kw):
                    nonlocal hb_sub_calls
                    hb_sub_calls += 1
                    return asyncio.create_task(asyncio.sleep(0))

                la_hb.submit_cues_window = _spy_hb_sub  # type: ignore[method-assign]
                dh1 = await la_hb.dispatch_vod_window_from_db("tab_hb_dedup", SourceKind.WEB_EXTENSION, 0.0, dispatch_locally=False)
                dh2 = await la_hb.dispatch_vod_window_from_db("tab_hb_dedup", SourceKind.WEB_EXTENSION, 1.2, dispatch_locally=False)
                dh3 = await la_hb.dispatch_vod_window_from_db("tab_hb_dedup", SourceKind.WEB_EXTENSION, 2.4, dispatch_locally=False)
                assert dh1["p0_dispatched"] == 1 and dh1["p1_queued"] == 1
                assert dh2["p0_dispatched"] == 0 and dh2["p1_queued"] == 0 and dh3["p0_dispatched"] == 0 and hb_sub_calls == 1
                assert la_hb._priority_queue.qsize() == 1

                # 5H. Tier-1C recovers even when ANDROID omits `caption_url=""` OR InnerTube raises, and preserves browser lang (`ja`)!
                async def _fake_empty_cap_url(vid, preferred_lang="auto", timeout_s=8.0):
                    return YouTubeExtractResult(
                        video_id="NoCapUrlVid", title="Age/Login Track", duration_s=90.0,
                        source_lang="auto", caption_url="", caption_http_status=0,
                        canonical_url="https://www.youtube.com/watch?v=NoCapUrlVid", media_key="yt:NoCapUrlVid",
                    )

                async def _relay_ja_tuple(cap_url: str, mk: str, slang: str):
                    return (relay_json3, "ja")

                la_mod.fetch_youtube_innertube_bundle = _fake_empty_cap_url
                ing_nocap = await la.ingest_active_youtube(
                    "web_tab_429", SourceKind.WEB_EXTENSION, "https://www.youtube.com/watch?v=NoCapUrlVid",
                    playhead_s=0.0, preferred_lang="auto", dispatch_locally=False, fetch_zone0_audio=False,
                    browser_caption_fetcher=_relay_ja_tuple,
                )
                assert ing_nocap["ok"] is True and ing_nocap["source_lang"] == "ja" and ing_nocap["timeline_source"] == "browser_relay_json3"

                async def _fake_raise_it(vid, preferred_lang="auto", timeout_s=8.0):
                    raise RuntimeError("InnerTube 503")

                la_mod.fetch_youtube_innertube_bundle = _fake_raise_it
                ing_err_rec = await la.ingest_active_youtube(
                    "web_tab_429", SourceKind.WEB_EXTENSION, "https://www.youtube.com/watch?v=ErrRecovVid",
                    playhead_s=0.0, preferred_lang="auto", dispatch_locally=False, fetch_zone0_audio=False,
                    browser_caption_fetcher=_relay_ja_tuple,
                )
                assert ing_err_rec["ok"] is True and ing_err_rec["source_lang"] == "ja" and ing_err_rec["timeline_source"] == "browser_relay_json3"

                # 5I. FastAPI `/ws/web-lookahead`: `active_media_info` Native-VI fast-path & DB-First SQLite fast-path!
                orig_ready = srv.state.pipeline._ready
                orig_srv_cache = srv.state.lookahead.dub_cache
                orig_src_lang = srv.state.config.source_lang
                srv.state.pipeline._ready = True
                srv.state.lookahead.dub_cache = db
                srv.state.config.source_lang = "auto"
                try:
                    ws_rel.send_text(
                        json.dumps(
                            {
                                "type": "active_media_info",
                                "source_id": "tab_relay_e2e",
                                "media_url": "https://www.youtube.com/watch?v=VietFast001",
                                "media_key": "yt:VietFast001",
                                "title": "Vlog Tiếng Việt",
                                "is_native_vi": True,
                            }
                        )
                    )
                    vi_ack = None
                    for _ in range(5):
                        m_v = json.loads(ws_rel.receive_text())
                        if m_v.get("type") == "active_ingest_status" and m_v.get("media_key") == "yt:VietFast001":
                            vi_ack = m_v
                            break
                    assert vi_ack is not None and vi_ack["ok"] is True and vi_ack["native_vi_passthrough"] is True
                    assert vi_ack["timeline_source"] == "browser_native_vi"

                    # Pre-populate DB for `yt:DbFastHit01` -> `active_media_info` MUST reply `vod_sqlite_db` without InnerTube!
                    db.upsert_vod_segments(
                        [
                            VODSegmentRecord(
                                media_key="yt:DbFastHit01", seg_index=0, start_s=1.0, end_s=3.0,
                                source_text="Already in DB.", vi_text="Đã có trong DB.", state="AUDIO_READY",
                                audio_flac=fake_flac, audio_dur_s=0.4, source_lang="en",
                            )
                        ]
                    )
                    ws_rel.send_text(
                        json.dumps(
                            {
                                "type": "active_media_info",
                                "source_id": "tab_relay_e2e",
                                "media_url": "https://www.youtube.com/watch?v=DbFastHit01",
                                "media_key": "yt:DbFastHit01",
                                "title": "Cached DB Movie",
                                "is_native_vi": False,
                            }
                        )
                    )
                    db_ack = None
                    for _ in range(6):
                        m_d = json.loads(ws_rel.receive_text())
                        if m_d.get("type") == "active_ingest_status" and m_d.get("media_key") == "yt:DbFastHit01":
                            db_ack = m_d
                            break
                    assert db_ack is not None and db_ack["ok"] is True and db_ack["timeline_source"] == "vod_sqlite_db"
                    assert db_ack["native_vi_passthrough"] is False
                    assert db_ack["replayed_ready"] >= 1
                finally:
                    srv.state.pipeline._ready = orig_ready
                    srv.state.lookahead.dub_cache = orig_srv_cache
                    srv.state.config.source_lang = orig_src_lang
        finally:
            la_mod.fetch_youtube_innertube_bundle = orig_fb
            la_mod.fetch_youtube_audio_slice_pcm16k = orig_fs
            await la.stop_scheduler()

        # 6. CinemaScout: sync_playback preserves `canonical_media_key` + `load_url` 429 InnerTube -> `bundle.audio_url` -> `submit_audio_window`!
        import vibedub.cinema_scout as cs_mod

        router_c = SourceRouter()
        la_c = LookaheadEngine(pipe, router_c, dub_cache=db)
        scout_c = CinemaScout(la_c, router_c)
        scout_c.current_media = CinemaMediaInfo(
            session_id="cin_ephemeral_99", title="Movie.mp4", media_source="/tmp/movie.mp4",
            audio_source="/tmp/movie.mp4", is_local_file=True, duration_s=120.0,
            canonical_media_key="ref:/tmp/movie.mp4",
        )
        await scout_c.sync_playback(playhead_s=5.0, paused=False)
        assert router_c.active_lease is not None and router_c.active_lease.media_ref == "ref:/tmp/movie.mp4"

        # Test CinemaScout.load_url under empty yt-dlp + HTTP 429 InnerTube -> verifies bundle.audio_url reaches decode_scout_audio_slice -> submit_audio_window!
        cs_decode_srcs: list[str] = []
        cs_audio_submits: list[tuple[float, int]] = []
        orig_cs_bundle = cs_mod.fetch_youtube_innertube_bundle
        orig_cs_decode = cs_mod.decode_scout_audio_slice
        orig_cs_probe = cs_mod._probe_media
        orig_cs_run = cs_mod.subprocess.run

        async def _cs_bundle_429(url_arg, preferred_lang="auto", timeout_s=8.0):
            return YouTubeExtractResult(
                video_id="Cin429Vid01", title="Cinema 429 Movie", duration_s=24.0,
                source_lang="en", is_native_vi=False, cues=[],
                audio_url="https://mock.googlevideo.com/cinema_429_audio",
                caption_url="https://www.youtube.com/api/timedtext?v=Cin429Vid01&fmt=json3",
                caption_http_status=429,
                canonical_url="https://www.youtube.com/watch?v=Cin429Vid01", media_key="yt:Cin429Vid01",
            )

        def _cs_fake_decode(audio_src, start_s, duration_s, isolate_center_51=False, timeout_s=15.0):
            cs_decode_srcs.append(audio_src)
            return np.zeros(16000 * 2, dtype=np.float32)

        def _cs_fake_subproc(*args, **kwargs):
            return subprocess.CompletedProcess(args=args[0] if args else [], returncode=1, stdout="", stderr="")

        def _cs_spy_submit_audio(source_id, source_kind, pts_offset_s, pcm_16k, **kwargs):
            cs_audio_submits.append((float(pts_offset_s), len(pcm_16k)))
            async def _ret_empty():
                return []
            return asyncio.create_task(_ret_empty())

        cs_mod.fetch_youtube_innertube_bundle = _cs_bundle_429
        cs_mod.decode_scout_audio_slice = _cs_fake_decode
        cs_mod._probe_media = lambda *a, **kw: {}
        cs_mod.subprocess.run = _cs_fake_subproc
        la_c.submit_audio_window = _cs_spy_submit_audio  # type: ignore[method-assign]
        try:
            cin_info = await scout_c.load_url("https://www.youtube.com/watch?v=Cin429Vid01")
            assert cin_info.title == "Cinema 429 Movie" and cin_info.duration_s == 24.0
            assert cin_info.audio_source == "https://mock.googlevideo.com/cinema_429_audio"
            assert cin_info.canonical_media_key == "yt:Cin429Vid01"
            assert "https://mock.googlevideo.com/cinema_429_audio" in cs_decode_srcs
            assert len(cs_audio_submits) >= 1 and cs_audio_submits[0][1] >= 1600

            # Also verify `_fetch_ytdlp_subtitles` parses `srv3` XML cleanly (previously passed XML into `parse_vtt_or_srt`!)
            orig_httpx_client = cs_mod.httpx.AsyncClient

            class _FakeSrv3Client:
                def __init__(self, *a, **kw):
                    pass

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *a):
                    return False

                async def get(self, url):
                    class _Resp:
                        status_code = 200
                        text = '<timedtext format="3"><body><p t="1000" d="2000">Hello from srv3 XML!</p></body></timedtext>'
                    return _Resp()

            cs_mod.httpx.AsyncClient = _FakeSrv3Client  # type: ignore[misc]
            try:
                srv3_cues = await scout_c._fetch_ytdlp_subtitles(
                    {"subtitles": {"en": [{"ext": "srv3", "url": "https://mock/sub.srv3"}]}}
                )
                assert len(srv3_cues) == 1 and srv3_cues[0].text == "Hello from srv3 XML!"
            finally:
                cs_mod.httpx.AsyncClient = orig_httpx_client
        finally:
            await scout_c.stop()
            cs_mod.fetch_youtube_innertube_bundle = orig_cs_bundle
            cs_mod.decode_scout_audio_slice = orig_cs_decode
            cs_mod._probe_media = orig_cs_probe
            cs_mod.subprocess.run = orig_cs_run

        # 7. Node.js check for `parseM3u8MediaSegments`, 2-packet `stripFakeTsHeader`, FSM already-playing guard,
        #    Browser-First `page_hook.js` AND full simulated-DOM bridge with `content_player_sync.js`!
        node_reg = r"""
          const fs = require('fs'), vm = require('vm');
          const s1 = {}; vm.createContext(s1); vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), s1);
          const s2 = {}; vm.createContext(s2); vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), s2);
          const hx = s1.__vibedubPageHookExports;
          const ex = s2.__vibedubSyncExports;
          const m3u8 = "#EXTM3U\n#EXTINF:5.0,\nseg0.png\n#EXTINF:5.5,\nseg1.jpg\n";
          const parsed = hx.parseM3u8MediaSegments(m3u8, "https://cdn.film.test/hls/index.m3u8");
          if (!parsed.isMediaPlaylist || parsed.encrypted || parsed.segments.length !== 2) throw new Error('m3u8 media parse failed');
          if (parsed.segments[1].pts_start !== 5.0 || parsed.segments[1].pts_end !== 10.5) throw new Error('m3u8 pts math failed');
          const fake = new Uint8Array(64 + 376);
          fake[64] = 0x47; fake[64 + 188] = 0x47;
          if (hx.stripFakeTsHeader(fake).length !== 376) throw new Error('2-pkt stripFakeTsHeader failed');
          const fsm = ex.createReadinessGateFSM({ requiredSegments: 1, maxHoldMs: 100 });
          fsm.onPlayRequest(0, [], 1000);
          fsm.onSegmentDecoded([], 1200); // maxHoldMs timeout -> PLAYING
          const replay = fsm.onPlayRequest(0.1, [], 1250);
          if (replay.shouldHold) throw new Error('FSM re-paused after maxHold timeout!');
          // Canonical media URL must NEVER return blob: on YouTube!
          const canonYt = ex.resolveCanonicalMediaUrl("blob:https://www.youtube.com/uuid-1234", "", "https://www.youtube.com/watch?v=DomHookVid1&t=12s");
          if (canonYt !== "https://www.youtube.com/watch?v=DomHookVid1") throw new Error('resolveCanonicalMediaUrl leaked blob or t=: ' + canonYt);
          // Browser-First YouTube caption track selection & fmt=json3 rewrite parity
          const rw = hx.rewriteTimedtextFmtJson3("https://www.youtube.com/api/timedtext?v=abc&FMT=srv3&fmt=vtt&lang=en");
          if (!rw.includes("fmt=json3") || rw.includes("srv3") || rw.includes("vtt") || (rw.match(/fmt=/gi) || []).length !== 1) throw new Error('rewriteTimedtextFmtJson3 failed: ' + rw);
          const ttMeta = hx.parseYouTubeTimedtextUrlMeta("https://www.youtube.com/api/timedtext?v=DomHookVid1&lang=ja&tlang=vi");
          if (!ttMeta || ttMeta.videoId !== "DomHookVid1" || !ttMeta.hasTlang) throw new Error('parseYouTubeTimedtextUrlMeta failed');
          const selVi = hx.selectYouTubeCaptionTrack([
            { languageCode: "vi", kind: "asr", vssId: "a.vi", baseUrl: "https://yt/vi" },
            { languageCode: "en", vssId: ".en", baseUrl: "https://yt/en" }
          ], "auto");
          if (!selVi.isNativeVi || selVi.track !== null) throw new Error('a.vi native VI detection failed');
          const selJa = hx.selectYouTubeCaptionTrack([
            { languageCode: "en", vssId: ".en", baseUrl: "https://yt/en?tlang=en" },
            { languageCode: "en", vssId: ".en", baseUrl: "https://yt/en" },
            { languageCode: "ja", kind: "asr", vssId: "a.ja", baseUrl: "https://yt/ja_asr" },
            { languageCode: "ja", vssId: ".ja", baseUrl: "https://yt/ja_manual" }
          ], "auto");
          if (selJa.isNativeVi || !selJa.track || selJa.track.baseUrl !== "https://yt/ja_manual") throw new Error('ASR-matched manual JA selection failed');
          if (hx.isValidSubtitleText("<!DOCTYPE html><html><head><title>Sorry...</title></head><body><p>429</p></body></html>")) throw new Error('Failed to reject HTML 429 Sorry page');
          if (!hx.isValidSubtitleText(JSON.stringify({ events: [{ tStartMs: 0, segs: [{ utf8: "hi" }] }] }))) throw new Error('Failed to accept JSON3');
          if (!hx.isValidSubtitleText("\uFEFF<timedtext format=\"3\"><body><p t=\"1000\" d=\"1500\">Hello</p></body></timedtext>")) throw new Error('Failed to accept BOM timedtext XML');

          // Full dual-script simulated DOM E2E test (`page_hook.js` <-> `content_player_sync.js` <-> mock Chrome Port)!
          (async () => {
            const winMsgListeners = [];
            const docListeners = {};
            const fetchCalls = [];
            const portOut = [];
            const portInListeners = [];
            const videoListeners = {};
            const goodJson3 = JSON.stringify({
              events: [
                { tStartMs: 500, dDurationMs: 1800, segs: [{ utf8: "Hello from Chrome cookies!" }] },
                { tStartMs: 2600, dDurationMs: 2000, segs: [{ utf8: "Second line zero delay." }] }
              ]
            });
            const mockPr = {
              videoDetails: { videoId: "DomHookVid1", title: "Hook Test", lengthSeconds: "45" },
              captions: {
                playerCaptionsTracklistRenderer: {
                  captionTracks: [
                    { languageCode: "en", vssId: ".en", baseUrl: "/api/timedtext?v=DomHookVid1&fmt=srv3&lang=en" }
                  ]
                }
              }
            };
            const mockVideo = {
              currentSrc: "blob:https://www.youtube.com/ef12-3456",
              src: "blob:https://www.youtube.com/ef12-3456",
              currentTime: 0,
              duration: 45,
              playbackRate: 1.0,
              paused: true,
              muted: false,
              volume: 1.0,
              readyState: 4,
              isConnected: true,
              textTracks: [],
              parentElement: null,
              querySelectorAll: () => [],
              addEventListener: (ev, fn) => { (videoListeners[ev] = videoListeners[ev] || []).push(fn); },
              play: async () => { mockVideo.paused = false; },
              pause: () => { mockVideo.paused = true; },
            };
            const timers = [];
            const simCtx = {
              console, URL, URLSearchParams, Uint8Array, ArrayBuffer, DataView, WeakMap, WeakSet, Set, Map, JSON, Promise, Math, Number, String, Array, Object, Boolean, RegExp, Error,
              HTMLElement: function() {},
              Element: function() {},
              getComputedStyle: () => ({ position: "relative" }),
              performance: { now: () => Date.now() },
              btoa: (s) => Buffer.from(s, 'binary').toString('base64'),
              atob: (s) => Buffer.from(s, 'base64').toString('binary'),
              setInterval: () => 0,
              clearInterval: () => {},
              setTimeout: (fn, ms) => { const id = timers.length + 1; timers.push({ id, fn, ms, cleared: false }); return id; },
              clearTimeout: (id) => { const t = timers.find((x) => x.id === id); if (t) t.cleared = true; },
              requestAnimationFrame: (fn) => fn(),
              MutationObserver: function() { this.observe = () => {}; },
              location: { hostname: "www.youtube.com", search: "?v=DomHookVid1", pathname: "/watch", href: "https://www.youtube.com/watch?v=DomHookVid1&t=5s", origin: "https://www.youtube.com" },
              document: {
                title: "Hook Test - YouTube",
                readyState: "complete",
                hidden: false,
                documentElement: {},
                head: { appendChild: () => {} },
                body: { appendChild: () => {}, insertBefore: () => {}, style: {}, addEventListener: () => {} },
                createElement: (tag) => ({
                  tagName: String(tag || "").toUpperCase(),
                  style: {},
                  classList: { add: () => {}, remove: () => {}, toggle: () => {}, contains: () => false },
                  setAttribute: () => {},
                  removeAttribute: () => {},
                  hasAttribute: () => false,
                  appendChild: () => {},
                  insertBefore: () => {},
                  addEventListener: () => {},
                  attachShadow: () => ({ appendChild: () => {}, getElementById: () => null, adoptedStyleSheets: [] }),
                  content: { cloneNode: () => ({}) },
                  innerHTML: "",
                  textContent: "",
                }),
                getElementById: (id) => id === "movie_player" ? { getPlayerResponse: () => mockPr, classList: { contains: () => false } } : null,
                querySelector: () => null,
                querySelectorAll: (sel) => sel === "video" ? [mockVideo] : [],
                addEventListener: (ev, fn) => { (docListeners[ev] = docListeners[ev] || []).push(fn); },
              },
              chrome: {
                runtime: {
                  connect: () => ({
                    onMessage: { addListener: (fn) => portInListeners.push(fn) },
                    onDisconnect: { addListener: () => {} },
                    postMessage: (msg) => portOut.push(msg),
                  }),
                },
              },
              XMLHttpRequest: function() {},
              fetch: async (url, opts) => {
                fetchCalls.push({ url, credentials: opts && opts.credentials });
                if (url.includes("force429=1")) {
                  return { ok: false, status: 429, text: async () => "<html><title>Sorry...</title></html>", clone: function() { return this; } };
                }
                return { ok: true, status: 200, text: async () => goodJson3, clone: function() { return this; } };
              },
              addEventListener: (ev, fn) => { if (ev === "message") winMsgListeners.push(fn); },
              postMessage: (msg) => {
                for (const fn of [...winMsgListeners]) fn({ source: vmWin, data: msg });
              },
            };
            simCtx.XMLHttpRequest.prototype.open = function() {};
            simCtx.window = simCtx;
            simCtx.globalThis = simCtx;
            vm.createContext(simCtx);
            const vmWin = vm.runInContext("window", simCtx);
            vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), simCtx);
            vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), simCtx);

            const sendFromBackend = async (payload) => {
              for (const fn of portInListeners) await fn({ type: "backend_event", payload });
            };

            // 1) Backend sends `fetch_caption_url` (with force429 URL) -> content_player_sync bridges to page_hook -> falls back to relative WEB track -> caption_url_result posted to port!
            await sendFromBackend({
              type: "fetch_caption_url", req_id: "req_bridge_429",
              url: "https://www.youtube.com/api/timedtext?v=DomHookVid1&force429=1&fmt=json3",
              media_key: "yt:DomHookVid1", source_lang: "en",
            });
            await new Promise((r) => setTimeout(r, 40));
            const capResMsg = portOut.find((m) => m.type === "caption_url_result" && m.req_id === "req_bridge_429");
            if (!capResMsg || !capResMsg.ok || capResMsg.body !== goodJson3) throw new Error('content_player_sync relay bridge failed: ' + JSON.stringify(portOut));
            if (!fetchCalls.every((c) => c.credentials === "include")) throw new Error('Expected credentials:include on all in-page fetches');
            if (!fetchCalls.some((c) => c.url.startsWith("https://www.youtube.com/api/timedtext") && c.url.includes("fmt=json3") && !c.url.includes("fmt=srv3"))) {
              throw new Error('Expected absolute rewritten fmt=json3 URL: ' + JSON.stringify(fetchCalls));
            }

            // 2) Also verify empty-URL relay (`url: ""`, `media_key: "yt:DomHookVid1"`) succeeds via cached/in-page track!
            await sendFromBackend({ type: "fetch_caption_url", req_id: "req_empty_url", url: "", media_key: "yt:DomHookVid1", source_lang: "en" });
            await new Promise((r) => setTimeout(r, 30));
            const capEmptyRes = portOut.find((m) => m.type === "caption_url_result" && m.req_id === "req_empty_url");
            if (!capEmptyRes || !capEmptyRes.ok || capEmptyRes.body !== goodJson3) throw new Error('Empty-URL relay failed');

            // 3) Simulate Browser-First `probe_active_media` -> emits `active_media_info` + `subtitle_payload`, backend replies `active_ingest_status (ok: true)` -> cancels fallback timer!
            portOut.length = 0;
            simCtx.postMessage({ ns: "__VIBEDUB_PAGE_CTRL__", cmd: "probe_active_media", preferred_lang: "auto" });
            await new Promise((r) => setTimeout(r, 30));
            if (!portOut.some((m) => m.type === "active_media_info" && m.media_url === "https://www.youtube.com/watch?v=DomHookVid1")) {
              throw new Error('active_media_info missing canonical media_url');
            }
            if (!portOut.some((m) => m.type === "subtitle_payload" && m.media_key === "yt:DomHookVid1" && m.raw === goodJson3)) {
              throw new Error('subtitle_payload not forwarded to backend');
            }
            // Backend confirms active ingest OK
            await sendFromBackend({ type: "active_ingest_status", ok: true, media_key: "yt:DomHookVid1", total_cues: 2, first_cue_pts_s: 0.5 });

            // 4) Simulate user clicking Play while `video.currentSrc` is `blob:https://www.youtube.com/...`!
            //    MUST NOT wipe `activeYoutubeIngestOk` or leak `blob:` as `media_url` or spam duplicate `subtitle_payload` / `cues_window`!
            portOut.length = 0;
            mockVideo.paused = false;
            for (const fn of (videoListeners["play"] || [])) fn();
            await new Promise((r) => setTimeout(r, 30));
            const helloMsg = portOut.find((m) => m.type === "hello");
            if (!helloMsg || helloMsg.media_url !== "https://www.youtube.com/watch?v=DomHookVid1") {
              throw new Error('Play leaked blob URL in hello: ' + JSON.stringify(helloMsg));
            }
            if (portOut.some((m) => m.type === "cues_window")) {
              throw new Error('Play triggered duplicate cues_window after active_ingest_status OK!');
            }
            if (portOut.some((m) => m.type === "subtitle_payload")) {
              throw new Error('Play resent duplicate 50KB subtitle_payload after active_ingest_status OK!');
            }

            // 5) Muting playing video MUST send `{ type: "pause", paused: true }` (not overwritten with `paused: false`!)
            portOut.length = 0;
            mockVideo.muted = true;
            for (const fn of (videoListeners["volumechange"] || [])) fn();
            const pauseMsg = portOut.find((m) => m.type === "pause");
            if (!pauseMsg || pauseMsg.paused !== true) throw new Error('sendToBackend overwrote paused:true: ' + JSON.stringify(pauseMsg));
            mockVideo.muted = false;

            // 6) Backend returns `active_ingest_status { ok: false }` -> MUST fall back to `cues_window`!
            portOut.length = 0;
            await sendFromBackend({ type: "active_ingest_status", ok: false, reason: "no_innertube_captions" });
            if (!portOut.some((m) => m.type === "cues_window" && Array.isArray(m.cues) && m.cues.length >= 1)) {
              throw new Error('active_ingest_status ok:false did not trigger cues_window fallback!');
            }

            // 7) Passive fetch interception skips `tlang=vi` and tags foreign `/api/timedtext` with `media_key: "yt:..."`
            portOut.length = 0;
            await simCtx.fetch("https://www.youtube.com/api/timedtext?v=PassiveVid1&lang=en&tlang=vi");
            await new Promise((r) => setTimeout(r, 20));
            if (portOut.some((m) => m.type === "subtitle_payload" || m.type === "cues_window")) {
              throw new Error('Passive fetch failed to ignore tlang=vi timedtext!');
            }
            await simCtx.fetch("https://www.youtube.com/api/timedtext?v=PassiveVid1&lang=ja&fmt=json3");
            await new Promise((r) => setTimeout(r, 20));
            if (!portOut.some((m) => m.type === "subtitle_payload" && m.media_key === "yt:PassiveVid1" && m.caption_lang === "ja")) {
              throw new Error('Passive foreign timedtext was not tagged with yt:media_key and lang=ja: ' + JSON.stringify(portOut));
            }

            // 8) Native-VI video (`a.vi` ASR + manual EN) -> page_hook marks `is_native_vi: true` (0 EN fetches) & content_player_sync fast-paths Native-VI!
            mockPr.videoDetails.videoId = "DomHookVi01";
            mockPr.captions.playerCaptionsTracklistRenderer.captionTracks = [
              { languageCode: "vi", kind: "asr", vssId: "a.vi", baseUrl: "https://www.youtube.com/api/timedtext?v=DomHookVi01&lang=vi" },
              { languageCode: "en", vssId: ".en", baseUrl: "https://www.youtube.com/api/timedtext?v=DomHookVi01&lang=en" }
            ];
            simCtx.location.search = "?v=DomHookVi01";
            simCtx.location.href = "https://www.youtube.com/watch?v=DomHookVi01";
            portOut.length = 0;
            const fetchesBeforeVi = fetchCalls.length;
            simCtx.postMessage({ ns: "__VIBEDUB_PAGE_CTRL__", cmd: "probe_active_media", preferred_lang: "auto" });
            await new Promise((r) => setTimeout(r, 30));
            const viInfo = portOut.find((m) => m.type === "active_media_info" && m.media_key === "yt:DomHookVi01");
            if (!viInfo || viInfo.is_native_vi !== true || fetchCalls.length !== fetchesBeforeVi) {
              throw new Error('Native-VI guard in dual-script DOM failed: ' + JSON.stringify(portOut));
            }
            console.log(JSON.stringify({ ok: true }));
          })().catch((e) => { console.error(e); process.exit(1); });
        """
        pr_node = subprocess.run(
            ["node", "-e", node_reg, str(ROOT_DIR / "extension" / "page_hook.js"), str(ROOT_DIR / "extension" / "content_player_sync.js")],
            capture_output=True, text=True, check=True,
        )
        assert json.loads(pr_node.stdout.strip())["ok"] is True

        # 8. CIT custom voice deletion hot-sync & Blaze AI d3 fallback stays 48kHz Studio (with is_fallback=True!)
        cit_del_path = Path(td) / "custom_voices_v3_turbo.json"
        cit_del_path.write_text(
            json.dumps({"presets": {"VoiceA": {"speaker_emb": [0.1] * 192, "gender": "male"}, "VoiceB": {"speaker_emb": [0.2] * 192, "gender": "female"}}}),
            encoding="utf-8",
        )
        tts_sync = ExpressiveVietnameseTTS(cit_custom_voices_path=cit_del_path)
        tts_sync.warmup_vieneu_turbo()
        assert "VoiceA" in tts_sync._vieneu_turbo._preset_voices and "VoiceB" in tts_sync._vieneu_turbo._preset_voices
        cit_del_path.write_text(
            json.dumps({"presets": {"VoiceA": {"speaker_emb": [0.1] * 192, "gender": "male"}}}),
            encoding="utf-8",
        )
        os.utime(cit_del_path, ns=(time.time_ns() + 2_000_000, time.time_ns() + 2_000_000))
        tts_sync.sync_cit_custom_voices()
        assert "VoiceA" in tts_sync._vieneu_turbo._preset_voices and "VoiceB" not in tts_sync._vieneu_turbo._preset_voices
        # Blaze d3 without opt-in falls back cleanly to 48kHz `vieneu_turbo (fallback)` (never degrades to 24kHz Nano!)
        fb_d3 = await tts_sync.synthesize("Xin chào.", engine="vieneu_turbo_d3", allow_d3_download=False)
        assert fb_d3.is_fallback is True and fb_d3.engine_used == "vieneu_turbo (fallback)" and fb_d3.sample_rate == 48000
        await tts_sync.close()
        db.close()

    print("  PASSED!")


async def main():
    await test_1_pure_48k_studio_tts_and_cit_bridge()
    await test_2_db_first_vod_state_machine_flac_pinning_and_binary_ws()
    await test_3_active_extractor_ad_guard_native_vi_and_music_passthrough()
    await test_4_global_cast_clustering_vod_vad_and_isolation()
    await test_5_post_clients5_context_prepass_multilingual_f13_and_isochrony_f14()
    await test_6_js_runtime_fsm_mse_splitters_cinema_f05_and_swift_f16()
    await test_7_binary_ws_server_and_peak_rss()
    await test_8_regression_hardening_integration()
    print("\n=========================================================================")
    print("ALL 8 VIBEDUB v5.0 STEP-1 DB-FIRST VOD & 48KHZ STUDIO TESTS PASSED 100%!")
    print("=========================================================================")


if __name__ == "__main__":
    asyncio.run(main())
