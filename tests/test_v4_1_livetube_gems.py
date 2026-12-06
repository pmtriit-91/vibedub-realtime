# tests/test_v4_1_livetube_gems.py — End-to-End Automated Verification of the 5 LiveTube Gems Ported to VibeDub v4.1
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from vibedub.config import DubConfig
from vibedub.dub_cache import (
    DubCache,
    build_segment_key,
    normalize_media_key,
    quantize_speed_bucket,
)
from vibedub.lookahead_engine import (
    INCOMPLETE_ENDINGS,
    LookaheadEngine,
    SubCue,
    deduplicate_auto_captions,
    merge_orphan_fragments,
    parse_vtt_or_srt,
    should_split_on_speech_gap,
    stitch_subtitle_cues,
)
from vibedub.pipeline import RealtimeDubPipeline
from vibedub.rate_estimator import (
    COMMA_PAUSE_SECONDS,
    STRONG_PUNCTUATION_PAUSE_SECONDS,
    calculate_adaptive_target_duration_ratio,
    estimate_punctuation_pause_seconds,
    estimate_rate_details,
    estimate_tts_timeout_ms,
)
from vibedub.source_router import SourceKind, SourceRouter
from vibedub.term_ledger import (
    analyze_translation_context,
    create_placeholder_plan,
    critique_translations,
    judge_and_patch_translations,
    restore_placeholders,
)
from vibedub.translator import BatchTurnInput, FilmTranslator

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
ROOT_DIR = Path(__file__).resolve().parent.parent


async def test_1_term_ledger_placeholders_context_profile_and_mqm_judge():
    print("\n=== v4.1 Test 1: TermLedger + __VD_TERM_NNN__ Placeholders + ContextProfile + MQM Judge ===")

    # 1A. AI/Tech domain detection + enrolled character name + API/SDK/Framework preservation
    tech_segments = [
        "Hi Sarah, today we deploy our autonomous AI agent with TypeScript, FastAPI, and the Gemini Live API.",
        "The agent uses memory, shell sessions, and GitHub CI/CD workflows to run tools.",
    ]
    analysis = analyze_translation_context(
        texts=tech_segments,
        media_id="yt:ai_demo_01",
        source_lang="en",
        enrolled_names=["Sarah", "NV1 (Nam)"],
    )
    print(f"  Detected domain profile: {analysis.profile.content_type} ({analysis.profile.domain}) | hash={analysis.context_hash}")
    assert analysis.profile.content_type == "ai_systems", f"Expected ai_systems, got {analysis.profile.content_type}"
    sources_in_ledger = {e.source for e in analysis.term_ledger.entries}
    for must_have in ("Sarah", "TypeScript", "FastAPI", "Gemini Live API", "CI/CD", "agent", "memory", "shell"):
        assert must_have in sources_in_ledger, f"Missing expected term '{must_have}' in ledger: {sources_in_ledger}"
    assert "NV1" not in sources_in_ledger and "NV1 (Nam)" not in sources_in_ledger, "Generic speaker tag should not be enrolled as person"

    # 1B. Placeholder Plan (__VD_TERM_NNN__) + NMT case/space corruption resilience + empty input edge case
    plan = create_placeholder_plan(tech_segments, analysis.term_ledger)
    assert any(ph.placeholder.startswith("__VD_TERM_") for ph in plan.placeholders)
    assert "__VD_TERM_" in plan.protected_texts[0]
    assert "TypeScript" not in plan.protected_texts[0]
    assert "Gemini Live API" not in plan.protected_texts[0]

    # Simulate NMT lowercasing and inserting spaces inside placeholder token
    mangled = plan.protected_texts[0].replace("__VD_TERM_001__", "__ vd_term_1 __")
    restored = restore_placeholders(mangled, plan.placeholders)
    assert "__" not in restored and "TypeScript" in restored and "Gemini Live API" in restored and "Sarah" in restored
    assert restore_placeholders("", plan.placeholders) == ""

    # 1C. Deterministic MQM Critic & Judge auto-patching forbidden domain mistranslations + Isochrony >1.35x warning
    bad_vi = [
        "Chào Sarah, hôm nay chúng ta triển khai tổng đài viên tự hành với TypeScript, FastAPI và Gemini Live API.",
        "Đại lý sử dụng kỷ niệm, vỏ sò và quy trình CI/CD của GitHub để chạy công cụ cực kỳ dài dòng phức tạp thêm rất nhiều chữ thừa thãi không cần thiết cho câu lồng tiếng này.",
    ]
    scores_before, summary_before = critique_translations(tech_segments, bad_vi, analysis=analysis, durations_s=[4.0, 2.5])
    assert summary_before["by_severity"]["critical"] >= 2, f"Expected critical forbidden_translation issues: {summary_before}"
    assert any(i.type == "over_expansion" for i in scores_before[1].issues), "Expected over_expansion (>1.35x) issue on verbose segment 2"

    judged, summary_after = judge_and_patch_translations(tech_segments, bad_vi, analysis=analysis, durations_s=[4.0, 2.5])
    print("  Auto-patched Seg 1:", judged[0].translated_text)
    print("  Auto-patched Seg 2:", judged[1].translated_text)
    assert judged[0].patched is True and "tác nhân AI" in judged[0].translated_text and "tổng đài viên" not in judged[0].translated_text
    assert judged[1].patched is True and "Tác nhân AI" in judged[1].translated_text and "bộ nhớ" in judged[1].translated_text and "shell" in judged[1].translated_text
    assert judged[0].quality_score > scores_before[0].score

    # 1D. Spy/Entertainment domain guard: "FBI secret agent" MUST NOT be misclassified as `tác nhân AI`!
    spy_analysis = analyze_translation_context(
        ["Stay behind me darling, that FBI secret agent is coming!"],
        media_id="movie_spy",
        source_lang="en",
    )
    assert spy_analysis.profile.content_type == "entertainment", f"Expected entertainment for spy movie, got {spy_analysis.profile.content_type}"
    spy_judged, _ = judge_and_patch_translations(
        ["Stay behind me darling, that FBI secret agent is coming!"],
        ["Đứng sau lưng anh đi em yêu, đặc vụ mật FBI đó đang tới!"],
        analysis=spy_analysis,
    )
    assert "tác nhân AI" not in spy_judged[0].translated_text

    # 1E. Live FilmTranslator end-to-end check with TermLedger + enrolled character name
    tr = FilmTranslator()
    try:
        batch_res = await tr.translate_batch(
            [
                BatchTurnInput(
                    text="Aoi, we connected VibeDub to OpenAI SDK, TypeScript, and SQLite for our AI agent.",
                    source_lang="en",
                    speaker_id="spk_1",
                    speaker_name="Kenji",
                    speaker_gender="male",
                    addressee_id="spk_2",
                    addressee_name="Aoi",
                    addressee_gender="female",
                )
            ],
            source_lang="en",
            enrolled_names=["Kenji", "Aoi"],
            media_id="yt:vibedub_tech",
        )
        vi_out = batch_res[0].vi_text
        print("  Live FilmTranslator.translate_batch ->", vi_out)
        for preserved in ("Aoi", "VibeDub", "OpenAI SDK", "TypeScript", "SQLite"):
            assert preserved in vi_out, f"Term '{preserved}' was mangled in live translation: {vi_out}"
        assert "__VD_TERM_" not in vi_out
        assert "AI AI" not in vi_out, f"Duplicate AI token after patching 'AI agent': {vi_out}"
        assert "tổng đài viên" not in vi_out.lower() and "đại lý" not in vi_out.lower()

        # 1F. Mixed-script CJK + English SDK/API/Framework boundary guard (non-space Hiragana/Hanzi adjacency!)
        ja_mixed = "今日はTypeScriptとGemini Live APIを使ってAIエージェントを作ります。"
        ja_ctx = analyze_translation_context([ja_mixed], media_id="yt:ja_ai_dev", source_lang="ja")
        assert ja_ctx.profile.content_type == "ai_systems", f"Expected ai_systems on mixed JA tech talk, got {ja_ctx.profile.content_type}"
        ja_sources = {e.source: e.type for e in ja_ctx.term_ledger.entries}
        assert ja_sources.get("TypeScript") == "framework" and ja_sources.get("Gemini Live API") == "api", f"Bad JA ledger: {ja_sources}"
        assert "Live" not in ja_sources, f"'Live' inside 'Gemini Live API' must not be misclassified as person: {ja_sources}"
        ja_plan = create_placeholder_plan([ja_mixed], ja_ctx.term_ledger)
        assert "TypeScript" not in ja_plan.protected_texts[0] and "Gemini Live API" not in ja_plan.protected_texts[0]
        ja_res = await tr.translate(ja_mixed, "ja", media_id="yt:ja_ai_dev")
        print("  Live Mixed-Script JA->VI ->", ja_res.vi_text)
        assert "TypeScript" in ja_res.vi_text and "Gemini Live API" in ja_res.vi_text and "tác nhân AI" in ja_res.vi_text
    finally:
        await tr.close()
    print("  PASSED!")


def test_2_ghost_interface_and_weighted_subtitle_paginator_js():
    print("\n=== v4.1 Test 2: Shadow DOM Ghost Interface & Weighted Subtitle Paginator (JS Runtime) ===")
    ext_js = str(ROOT_DIR / "extension" / "content_player_sync.js")
    cin_js = str(ROOT_DIR / "web" / "cinema.js")

    # Execute exported paginator, cue stitcher, handoff grace & micro-drift algorithms in Node.js
    node_script = r"""
      const fs = require('fs');
      const vm = require('vm');
      const extCode = fs.readFileSync(process.argv[1], 'utf8');
      const cinCode = fs.readFileSync(process.argv[2], 'utf8');

      const ctx = { console, Math, Number, String, Array, Set, Map, Intl, RegExp, Object, isFinite };
      ctx.globalThis = ctx;
      vm.createContext(ctx);
      vm.runInContext(extCode, ctx);
      vm.runInContext(cinCode, ctx);

      const ex = ctx.__vibedubSyncExports;
      const cx = ctx.__vibedubCinemaExports;
      if (!ex || !cx) throw new Error('Missing JS exports');

      // 1. Multi-page subtitle pagination with 2-line width constraint
      const longVi = 'Hôm nay chúng ta sẽ xây dựng kiến trúc lồng tiếng Việt không độ trễ cho mọi trình duyệt web, giữ trọn vẹn nhạc nền Stereo và tách giọng từng nhân vật cực kỳ tự nhiên.';
      const pages = ex.paginateSubtitleText(longVi, 'vi', (cand) => cand.length <= 68);
      if (pages.length < 2) throw new Error('Expected >= 2 subtitle pages, got ' + pages.length);
      for (const p of pages) {
        if (p.length > 68) throw new Error('Page overflowed 68-char fit limit: ' + p);
      }

      // 2. Weighted page index turning proportionally to segment time [0..1]
      const weights = pages.map((p) => ex.calculateSubtitlePageWeight(p));
      const idxStart = ex.selectWeightedPageIndex(weights, 0.0);
      const idxMid = ex.selectWeightedPageIndex(weights, 0.52);
      const idxEnd = ex.selectWeightedPageIndex(weights, 0.99);
      if (idxStart !== 0 || idxEnd !== pages.length - 1 || idxMid < idxStart || idxMid > idxEnd) {
        throw new Error(`Invalid weighted page progression: ${idxStart} -> ${idxMid} -> ${idxEnd}`);
      }
      // Edge cases: empty string & single page
      if (ex.paginateSubtitleText('   ', 'vi').length !== 0) throw new Error('Empty string must yield []');
      if (ex.selectWeightedPageIndex([10], 0.8) !== 0) throw new Error('Single page must return index 0');

      // 3. Client-side YouTube rolling auto-caption dedup + INCOMPLETE_ENDINGS stitcher + orphan merge
      const rolling = [
        { pts_start: 1.0, pts_end: 2.0, text: 'we are building' },
        { pts_start: 1.8, pts_end: 3.1, text: 'we are building a system with' },
        { pts_start: 3.9, pts_end: 5.2, text: 'TypeScript and Python.' },
        { pts_start: 5.6, pts_end: 6.1, text: 'Right now' },
        { pts_start: 6.4, pts_end: 8.2, text: 'it runs locally on macOS.' },
      ];
      const stitched = ex.stitchSubtitleCuesClient(rolling);
      if (stitched.length !== 2) {
        throw new Error('Expected 2 stitched sentences, got ' + JSON.stringify(stitched));
      }
      if (!stitched[0].text.includes('system with TypeScript and Python.')) {
        throw new Error('Failed to stitch across INCOMPLETE_ENDINGS "with": ' + stitched[0].text);
      }
      if (!stitched[1].text.startsWith('Right now it runs')) {
        throw new Error('Failed to merge <5-word orphan fragment "Right now": ' + stitched[1].text);
      }

      // 4. Handoff Grace Window (1200ms) + playbackRate clamp [0.5, 2.5] + Micro-Drift deadband (0.18s)
      if (ex.normalizePlaybackRate(0.1) !== 0.5 || ex.normalizePlaybackRate(4.0) !== 2.5) {
        throw new Error('PlaybackRate clamp [0.5, 2.5] failed');
      }
      // Overrun of 0.65s (<= 1.2s grace): must hold N+1 without overlap and apply gentle <= +12% catchup
      const hGrace = ex.computeHandoffSchedule(10.0, 10.65, 1.25, 2.0);
      if (!hGrace.heldByGrace || hGrace.startAtCtxTime < 10.65 || hGrace.initialPlaybackRate <= 1.25 || hGrace.initialPlaybackRate > 1.25 * 1.121) {
        throw new Error('Handoff grace <=1.2s failed: ' + JSON.stringify(hGrace));
      }
      // Overrun of 1.8s (> 1.2s grace): must schedule smooth fade-out of previous segment instead of blocking forever
      const hFade = ex.computeHandoffSchedule(10.0, 11.8, 1.0, 2.0);
      if (hFade.heldByGrace || hFade.fadePreviousAtCtxTime === null) {
        throw new Error('Handoff >1.2s fade fallback failed: ' + JSON.stringify(hFade));
      }

      // Drift deadband 0.18s: drift=0.10s stays at baseRate; drift=+0.55s nudges rate upward smoothly within +12%
      const rDeadband = ex.computeDriftMicroAdjustRate(1.5, 1.5, 0.10);
      if (Math.abs(rDeadband - 1.5) > 1e-6) throw new Error('Deadband should hold 1.5x, got ' + rDeadband);
      const rBehind = ex.computeDriftMicroAdjustRate(1.5, 1.5, 0.60);
      if (!(rBehind > 1.5 && rBehind <= 1.5 * 1.12)) throw new Error('Positive drift should speed up smoothly: ' + rBehind);

      // 5. Stateful playedBufS integration across multi-ratechange (1.0x -> 2.0x) and real drift convergence
      const mockEntry = { bufDurationS: 4.0, playedBufS: 0.0, lastRateCtxTime: 10.0, currentRate: 1.0, anchorVideoPts: 20.0, endAtCtxTime: 14.0 };
      // Play 1.5s wall time at 1.0x -> 1.5s buffer consumed, 2.5s remaining; switch to 2.0x -> endAtCtxTime must be 11.5 + 2.5/2.0 = 12.75!
      const updRateSwitch = ex.advanceEntryPlaybackState(mockEntry, 11.5, 21.5, 2.0, true);
      if (Math.abs(updRateSwitch.remainingBufferS - 2.5) > 1e-4 || Math.abs(mockEntry.endAtCtxTime - 12.75) > 1e-4) {
        throw new Error('Multi-ratechange remaining buffer math broken: ' + JSON.stringify({ updRateSwitch, mockEntry }));
      }
      // Video stalls for 0.45s while WebAudio keeps playing at 2.0x over 0.25s wall (playedBufS = 1.5 + 0.5 = 2.0s, video at 21.55 -> elapsedVideo=1.55s, drift=-0.45s)
      const updStall = ex.advanceEntryPlaybackState(mockEntry, 11.75, 21.55, 2.0, false);
      if (!(updStall.driftSeconds < -0.40 && updStall.nextRate < 2.0)) {
        throw new Error('Video stall negative drift failed to slow WebAudio: ' + JSON.stringify(updStall));
      }

      // Verify Shadow DOM Ghost Interface markup, raw <video> fullscreen Top-Layer popover guard & YouTube .ytp-right-controls selector
      if (!extCode.includes('.ytp-right-controls') || !extCode.includes('attachShadow({ mode: "open" })') || !extCode.includes('vd-visualizer') || !extCode.includes('showPopover')) {
        throw new Error('Shadow DOM Ghost Interface / Top-Layer fullscreen elements missing in content_player_sync.js');
      }
      if (!cinCode.includes('attachShadow({ mode: "open" })') || !cinCode.includes('cg-popover') || !cinCode.includes('showPopover')) {
        throw new Error('Shadow DOM Ghost Interface / Top-Layer fullscreen elements missing in web/cinema.js');
      }

      console.log(JSON.stringify({ pagesCount: pages.length, stitchedCount: stitched.length, hGrace, rBehind }));
    """
    proc = subprocess.run(
        ["node", "-e", node_script, ext_js, cin_js],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip())
    print("  Node.js verification output:", info)
    assert info["pagesCount"] >= 2 and info["stitchedCount"] == 2
    print("  PASSED!")


def test_3_grammar_aware_cue_stitcher_python():
    print("\n=== v4.1 Test 3: Python Grammar-Aware Cue Stitcher (Auto-Caption Dedup, 120+ Incomplete Endings, Weak Comma & Orphan Merge) ===")
    assert len(INCOMPLETE_ENDINGS) >= 120, f"Expected >=120 INCOMPLETE_ENDINGS, got {len(INCOMPLETE_ENDINGS)}"

    # 3A. Auto-caption rolling VTT with inline `<00:00:...>` tags, `[Music]`, weak comma pause, and mid-preposition gap
    raw_vtt = """WEBVTT

00:00:00.500 --> 00:00:01.800
[Music] ♪♪♪

00:00:02.000 --> 00:00:03.200
Perceive, <00:00:02.500><c>reason,</c>

00:00:04.400 --> 00:00:05.500
Perceive, reason,
and act in the

00:00:06.700 --> 00:00:08.100
real world with AI agents.

00:00:08.600 --> 00:00:09.200
For example

00:00:09.900 --> 00:00:12.000
when deploying microservices to production.
"""
    parsed = parse_vtt_or_srt(raw_vtt, default_lang="en")
    stitched = stitch_subtitle_cues(parsed)
    print("  Stitched VTT cues:", [(round(c.pts_start, 2), round(c.pts_end, 2), c.text) for c in stitched])

    assert len(stitched) == 2, f"Expected 2 clean grammatical sentences, got {len(stitched)}: {stitched}"
    assert stitched[0].text == "Perceive, reason, and act in the real world with AI agents."
    assert stitched[0].pts_start == 2.0 and stitched[0].pts_end == 8.1
    assert stitched[1].text == "For example when deploying microservices to production."
    assert stitched[1].pts_start == 8.6 and stitched[1].pts_end == 12.0

    # 3B. Direct unit guards on `should_split_on_speech_gap` & CJK multi-speaker safety
    assert should_split_on_speech_gap("Perceive,", 1.8) is False, "Weak comma must NOT split on 1.8s gap"
    assert should_split_on_speech_gap("Perceive,", 3.2) is True, " >=3.0s gap overrides weak comma"
    assert should_split_on_speech_gap("built with", 1.9) is False, "INCOMPLETE_ENDINGS word must NOT split on 1.9s gap"
    assert should_split_on_speech_gap("Hello world.", 1.1) is True, "Terminal period splits on gap"

    # CJK lines of >=5 chars without spaces must NOT be treated as <5-word orphans and merged across speakers
    ja_cues = [
        SubCue(pts_start=1.0, pts_end=2.6, text="お兄ちゃん、どこ行ってたの", lang="ja"),
        SubCue(pts_start=3.6, pts_end=5.2, text="ちょっと買い物に行ってた", lang="ja"),
    ]
    ja_stitched = stitch_subtitle_cues(ja_cues)
    assert len(ja_stitched) == 2, f"CJK distinct clauses falsely merged as orphans: {ja_stitched}"
    assert stitch_subtitle_cues([]) == []
    assert deduplicate_auto_captions([]) == []
    assert merge_orphan_fragments([]) == []
    print("  PASSED!")


def test_4_punctuation_aware_rate_estimator():
    print("\n=== v4.1 Test 4: Punctuation-Aware & Expansion-Adaptive Pre-TTS RateEstimator ===")
    plain = "Hôm nay chúng ta bắt đầu triển khai hệ thống mới"
    punct_heavy = "Hôm nay, chúng ta bắt đầu; triển khai hệ thống mới. Nhanh, gọn, chuẩn!"

    p_plain = estimate_punctuation_pause_seconds(plain)
    p_heavy = estimate_punctuation_pause_seconds(punct_heavy)
    assert p_plain == 0.0
    expected_p = round(3 * COMMA_PAUSE_SECONDS + 3 * STRONG_PUNCTUATION_PAUSE_SECONDS, 4)
    assert abs(p_heavy - expected_p) < 1e-4, f"Expected {expected_p}s punctuation pause, got {p_heavy}s"

    # Expansion ratio > 1.15 tightens target_duration_ratio from 0.94 down toward 0.86
    r_low_exp = calculate_adaptive_target_duration_ratio(0.94, 1.0)
    r_high_exp = calculate_adaptive_target_duration_ratio(0.94, 1.75)
    assert r_low_exp == 0.94 and r_high_exp < 0.90

    est_plain = estimate_rate_details(plain, segment_duration_seconds=2.8, source_text="Today we deploy the new system properly")
    est_heavy = estimate_rate_details(punct_heavy, segment_duration_seconds=2.8, source_text="Today we deploy")
    print(f"  Plain est={est_plain.rate} ({est_plain.estimated_duration_seconds:.2f}s) | Punct+Expanded est={est_heavy.rate} ({est_heavy.estimated_duration_seconds:.2f}s)")
    assert est_heavy.final_rate_percent > est_plain.final_rate_percent
    assert 15_000 <= estimate_tts_timeout_ms(punct_heavy, est_heavy) <= 45_000

    # Empty & zero-duration edge cases
    est_empty = estimate_rate_details("", segment_duration_seconds=0.0)
    assert est_empty.final_rate_percent == 0 and est_empty.speed_multiplier == 1.0
    print("  PASSED!")


async def test_5_persistent_sqlite_dub_cache_and_seek_job_cancellation():
    print("\n=== v4.1 Test 5: Persistent SQLite DubCache (0ms Hits, TTL/MB Eviction) & Out-of-Window Seek Job Cancellation ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_cache.sqlite3"

        # 5A. Media key canonicalization + TTL expiration + Max-MB LRU auto-pruning
        assert normalize_media_key("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s") == "yt:dQw4w9WgXcQ"
        assert normalize_media_key("https://youtu.be/dQw4w9WgXcQ?si=xyz") == "yt:dQw4w9WgXcQ"
        assert quantize_speed_bucket(1.104) == "1.10"

        small_cache = DubCache(db_path=db_file, max_mb=0.10, ttl_seconds=10.0)  # ~102 KB max
        blob_40k = b"RIFF" + (b"\x01" * 40_000)
        t_now = 1_000_000.0
        for idx in range(4):
            small_cache.put_audio(
                media_key="yt:vid1",
                segment_key=f"seg_{idx}",
                context_hash="ctx1",
                voice_id="v1",
                speed_bucket="1.10",
                vi_text=f"Câu {idx}",
                emotion="neutral",
                voice_used="Trúc Ly",
                tts_engine="vieneu_nano",
                sample_rate=48000,
                duration_s=1.5,
                wav_bytes=blob_40k,
                now=t_now + idx,
            )
        st = small_cache.stats()
        print("  Bounded SQLite cache stats after 160KB writes into 102KB cap:", st)
        assert st["audio_bytes"] <= small_cache.max_bytes, f"Cache exceeded max_bytes: {st}"
        assert st["evictions"] >= 2, f"Expected LRU eviction, got {st}"
        # Oldest entry (seg_0) must be evicted, newest (seg_3) must hit!
        assert small_cache.get_audio("yt:vid1", "seg_0", "ctx1", "v1", "1.10", now=t_now + 5) is None
        assert small_cache.get_audio("yt:vid1", "seg_3", "ctx1", "v1", "1.10", now=t_now + 5) is not None
        # TTL expiration check (+25s > 10s TTL)
        assert small_cache.get_audio("yt:vid1", "seg_3", "ctx1", "v1", "1.10", now=t_now + 30) is None
        small_cache.close()

        # 5B. End-to-End LookaheadEngine 0ms Cache Hit on Rewind + Immediate Out-of-Window Seek Job Cancellation
        e2e_db = Path(tmpdir) / "lookahead_e2e.sqlite3"
        dub_cache = DubCache(db_path=e2e_db, max_mb=32.0, ttl_seconds=3600.0)
        cfg = DubConfig(source_lang="en", tts_engine="vieneu_nano", voice_mode="female_north")
        pipe = RealtimeDubPipeline(cfg)

        synth_calls = 0

        async def _mock_slow_tts_backend(text: str, **kwargs):
            nonlocal synth_calls
            synth_calls += 1
            await asyncio.sleep(0.18)
            sr = 24000
            t = np.linspace(0, 0.8, int(sr * 0.8), dtype=np.float32)
            return (0.15 * np.sin(2 * np.pi * 210.0 * t)).astype(np.float32), sr, "MockVoice"

        pipe.tts.register_backend("mock_fast_test", _mock_slow_tts_backend, voices=[("MockVoice", "mv_1")])
        pipe.config.tts_engine = "mock_fast_test"  # type: ignore[assignment]

        router = SourceRouter()
        lookahead = LookaheadEngine(pipe, router, dub_cache=dub_cache, lookahead_window_s=20.0)
        try:
            await router.acquire_or_heartbeat(
                "web_seek_test",
                SourceKind.WEB_EXTENSION,
                label="YouTube Tech",
                media_ref="https://www.youtube.com/watch?v=VibeDub410",
                playhead_s=0.0,
                paused=False,
            )
            cues_scene = [
                SubCue(pts_start=2.0, pts_end=5.0, text="Welcome back to TypeScript and OpenAI SDK.", lang="en"),
                SubCue(pts_start=5.5, pts_end=8.5, text="Our autonomous AI agent runs tools locally.", lang="en"),
            ]

            # Pass 1: Cold cache -> invokes TTS backend twice
            segs_pass1 = await lookahead.process_cues_window(
                source_id="web_seek_test",
                source_kind=SourceKind.WEB_EXTENSION,
                cues=cues_scene,
                stitch=False,
                source_lang="en",
                dispatch_locally=False,
            )
            assert len(segs_pass1) == 2 and synth_calls == 2
            assert all(not s.cache_hit for s in segs_pass1)

            # Simulate user rewinding back to 0.0s (new play_epoch) -> MUST hit SQLite cache in ~0ms with ZERO new TTS calls!
            await router.on_seek("web_seek_test", 0.0)
            t0 = time.perf_counter()
            segs_rewind = await lookahead.process_cues_window(
                source_id="web_seek_test",
                source_kind=SourceKind.WEB_EXTENSION,
                cues=cues_scene,
                stitch=False,
                source_lang="en",
                dispatch_locally=False,
            )
            elapsed_rewind_ms = (time.perf_counter() - t0) * 1000.0
            print(f"  Rewind SQLite Cache Hit: {len(segs_rewind)} segments in {elapsed_rewind_ms:.2f}ms (synth_calls stayed {synth_calls})")
            assert len(segs_rewind) == 2
            assert synth_calls == 2, f"Expected 0 new TTS calls on rewind cache hit, got {synth_calls - 2}"
            assert all(s.cache_hit and s.utterance.tts_ms == 0 for s in segs_rewind)
            assert elapsed_rewind_ms < 25.0, f"SQLite cache hit took too long: {elapsed_rewind_ms:.2f}ms"

            # 5B-2. Mid-scene partial-window rewind (seeking to 5.0s where window contains ONLY Cue 2 + 1 new Cue 3):
            # Cue 2 MUST still hit SQLite cache (segment-scoped context_hash!), and ONLY Cue 3 invokes TTS!
            await router.on_seek("web_seek_test", 5.0)
            segs_partial = await lookahead.process_cues_window(
                source_id="web_seek_test",
                source_kind=SourceKind.WEB_EXTENSION,
                cues=[
                    cues_scene[1],
                    SubCue(pts_start=9.0, pts_end=11.8, text="And SQLite caches every dubbed turn cleanly.", lang="en"),
                ],
                stitch=False,
                source_lang="en",
                dispatch_locally=False,
            )
            assert len(segs_partial) == 2
            assert segs_partial[0].cache_hit is True and segs_partial[1].cache_hit is False
            assert synth_calls == 3, f"Expected exactly 1 new TTS call for Cue 3 only, got {synth_calls - 2}"

            # 5C. Selective Out-of-Window Seek Job Cancellation (`[playhead - 2s, playhead + window_s]`):
            # Submit BOTH an out-of-window job [20.0s..24.0s] AND an in-window job [122.0s..126.0s], then SEEK to 120.0s!
            far_job = lookahead.submit_cues_window(
                source_id="web_seek_test",
                source_kind=SourceKind.WEB_EXTENSION,
                cues=[
                    SubCue(pts_start=20.0, pts_end=22.0, text="First uncached sentence before user jumps ahead.", lang="en"),
                    SubCue(pts_start=22.2, pts_end=24.5, text="Second uncached sentence that must be cancelled.", lang="en"),
                ],
                stitch=False,
                source_lang="en",
                dispatch_locally=False,
            )
            near_job = lookahead.submit_cues_window(
                source_id="web_seek_test",
                source_kind=SourceKind.WEB_EXTENSION,
                cues=[
                    SubCue(pts_start=122.0, pts_end=125.5, text="In-window sentence right after seek target 120s.", lang="en"),
                ],
                stitch=False,
                source_lang="en",
                dispatch_locally=False,
            )
            await asyncio.sleep(0.02)
            # Jump playhead to 120.0s -> [118s .. 140s]: `far_job` MUST be cancelled while `near_job` MUST survive & emit under `ep_120`!
            ep_120 = await router.on_seek("web_seek_test", 120.0)
            res_cancelled, res_survived = await asyncio.gather(far_job, near_job)
            st_la = lookahead.stats()
            print("  Seek cancellation stats:", st_la)
            assert res_cancelled == [] or len(res_cancelled) < 2
            assert len(res_survived) == 1 and res_survived[0].play_epoch == ep_120, f"In-window job should survive seek: {res_survived}"
            assert st_la["cancelled_jobs"] >= 1, f"Expected cancelled_jobs >= 1 on seek, got {st_la}"
        finally:
            await lookahead.stop_scheduler()
            dub_cache.close()
            await pipe.close()
    print("  PASSED!")


async def main():
    await test_1_term_ledger_placeholders_context_profile_and_mqm_judge()
    test_2_ghost_interface_and_weighted_subtitle_paginator_js()
    test_3_grammar_aware_cue_stitcher_python()
    test_4_punctuation_aware_rate_estimator()
    await test_5_persistent_sqlite_dub_cache_and_seek_job_cancellation()
    print("\n=====================================================================")
    print("ALL 5 VIBEDUB v4.1 LIVETUBE SUBSYSTEM TESTS PASSED 100% END-TO-END!")
    print("=====================================================================")


if __name__ == "__main__":
    asyncio.run(main())
