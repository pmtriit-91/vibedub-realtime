// extension/content_player_sync.js — Zero-Delay Video Sync Gate, WebAudio Mid-Side Vocal Cut & Sample-Accurate Scheduler (v4.0)

(() => {
  if (window.__vibedubContentSyncInstalled) return;
  window.__vibedubContentSyncInstalled = true;

  const MSG_NS = "__VIBEDUB_PAGE_HOOK__";
  const INITIAL_SYNC_HOLD_MS = 1450;

  let settings = { enabled: true, sourceLang: "auto", vocalCut: true, showWebSub: true };
  let port = null;
  let activeVideo = null;
  let currentMediaUrl = "";
  let hasSubTrack = false;
  let cachedSubCues = [];
  let sentCueCursor = -1;
  let lastSubUrl = "";
  let syncHoldTimer = null;
  let holdingForFirstCue = false;

  // WebAudio graph state
  let audioCtx = null;
  let midCutFilter1 = null;
  let midCutFilter2 = null;
  let midVocalGain = null;
  let dubMasterGain = null;
  let webAudioHookedVideos = new WeakSet();
  let useElementDuckFallback = false;
  let baseVideoVolume = 1.0;

  // Scheduled dubbed segments & active sources (pause-safe: tracks timers & abort flags!)
  const readySegments = new Map(); // seg_id -> seg
  const playedSegIds = new Set();
  const scheduledEntries = new Map(); // seg_id -> { node, startTimer, started, aborted }

  // Shadow-DOM non-intrusive Cinema Overlay (never leaks CSS to host page)
  let overlayHost = null;
  let badgeEl = null;
  let subBoxEl = null;
  let subViEl = null;
  let subOrigEl = null;

  function ensureOverlay() {
    if (overlayHost && document.documentElement.contains(overlayHost)) return;
    overlayHost = document.createElement("div");
    overlayHost.id = "vibedub-ext-root";
    overlayHost.style.cssText = "position:fixed;inset:0;pointer-events:none;z-index:2147483646;";
    const shadow = overlayHost.attachShadow({ mode: "open" });

    const style = document.createElement("style");
    style.textContent = `
      .vd-badge {
        position: fixed;
        top: 16px;
        right: 18px;
        padding: 5px 11px;
        border-radius: 999px;
        background: rgba(13, 16, 23, 0.84);
        border: 1px solid rgba(52, 211, 153, 0.42);
        color: #ecfdf5;
        font: 600 12px/1.3 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        font-variant-numeric: tabular-nums;
        letter-spacing: 0.01em;
        backdrop-filter: blur(8px);
        transition: opacity 180ms ease;
        opacity: 0;
      }
      .vd-badge.visible { opacity: 0.92; }
      .vd-sub {
        position: fixed;
        left: 50%;
        bottom: 8%;
        transform: translateX(-50%);
        max-width: min(82vw, 860px);
        padding: 10px 18px;
        border-radius: 12px;
        background: rgba(10, 12, 17, 0.82);
        border: 1px solid rgba(255, 255, 255, 0.14);
        text-align: center;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        opacity: 0;
        transition: opacity 140ms ease;
      }
      .vd-sub.visible { opacity: 1; }
      .vd-vi {
        color: #f8fafc;
        font-size: clamp(16px, 1.1rem + 0.6vw, 24px);
        font-weight: 700;
        line-height: 1.35;
        text-shadow: 0 1px 4px rgba(0,0,0,0.85);
      }
      .vd-orig {
        color: #cbd5e1;
        font-size: clamp(12px, 0.78rem + 0.25vw, 14px);
        margin-top: 3px;
      }
    `;

    badgeEl = document.createElement("div");
    badgeEl.className = "vd-badge";
    badgeEl.textContent = "🟢 VibeDub Web 0.0s";

    subBoxEl = document.createElement("div");
    subBoxEl.className = "vd-sub";
    subViEl = document.createElement("div");
    subViEl.className = "vd-vi";
    subOrigEl = document.createElement("div");
    subOrigEl.className = "vd-orig";
    subBoxEl.append(subViEl, subOrigEl);

    shadow.append(style, badgeEl, subBoxEl);
    (document.body || document.documentElement).appendChild(overlayHost);
  }

  function showBadge(text, autoHideMs = 3500) {
    if (!settings.enabled) return;
    ensureOverlay();
    badgeEl.textContent = text;
    badgeEl.classList.add("visible");
    if (autoHideMs > 0) {
      setTimeout(() => {
        if (badgeEl && badgeEl.textContent === text) {
          badgeEl.classList.remove("visible");
        }
      }, autoHideMs);
    }
  }

  function connectBackgroundPort() {
    if (port) return port;
    try {
      port = chrome.runtime.connect({ name: "vibedub-sync" });
    } catch (_) {
      port = null;
      return null;
    }

    port.onMessage.addListener(async (msg) => {
      if (msg?.type === "settings") {
        settings = { ...settings, ...(msg.settings || {}) };
        if (!settings.enabled) {
          stopAllDubPlayback();
          setVocalCutActive(false);
          if (badgeEl) badgeEl.classList.remove("visible");
          if (subBoxEl) subBoxEl.classList.remove("visible");
        }
        return;
      }
      if (msg?.type === "backend_event" && msg.payload) {
        await handleBackendPayload(msg.payload);
      }
    });

    port.onDisconnect.addListener(() => {
      port = null;
      setTimeout(connectBackgroundPort, 1500);
    });

    port.postMessage({ type: "get_settings" });
    return port;
  }

  function sendToBackend(payload) {
    if (!settings.enabled) return;
    const p = connectBackgroundPort();
    if (!p) return;
    try {
      p.postMessage({
        ...payload,
        pageTitle: document.title || location.hostname,
        media_url: currentMediaUrl || location.href,
        playhead_s: activeVideo ? Number(activeVideo.currentTime.toFixed(3)) : 0,
        playback_rate: activeVideo ? activeVideo.playbackRate || 1.0 : 1.0,
        paused: activeVideo ? (activeVideo.paused && !holdingForFirstCue) : false,
      });
    } catch (_) {}
  }

  // -------------------------------------------------------------------------
  // WebAudio Stereo Mid-Side Vocal Cut (Mid 250Hz–3.8kHz -14dB, Side 100% Intact!)
  // -------------------------------------------------------------------------
  function setupWebAudioForVideo(video) {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      audioCtx = new AC({ sampleRate: 48000 });
      dubMasterGain = audioCtx.createGain();
      dubMasterGain.gain.value = 1.0;
      dubMasterGain.connect(audioCtx.destination);
    }
    if (webAudioHookedVideos.has(video)) return;

    // Guard against cross-origin <video> without CORS (createMediaElementSource silences cross-origin media in Chrome)
    const src = video.currentSrc || video.src || "";
    const isBlobOrSameOrigin =
      !src ||
      src.startsWith("blob:") ||
      src.startsWith("data:") ||
      (() => {
        try {
          return new URL(src, location.href).origin === location.origin || !!video.crossOrigin;
        } catch (_) {
          return false;
        }
      })();

    if (!isBlobOrSameOrigin) {
      useElementDuckFallback = true;
      baseVideoVolume = video.volume || 1.0;
      webAudioHookedVideos.add(video);
      return;
    }

    try {
      const mediaSrc = audioCtx.createMediaElementSource(video);
      const splitter = audioCtx.createChannelSplitter(2);
      const merger = audioCtx.createChannelMerger(2);

      // Matrix: Mid = 0.5*(L + R), Side = 0.5*(L - R)
      const gL2M = audioCtx.createGain(); gL2M.gain.value = 0.5;
      const gR2M = audioCtx.createGain(); gR2M.gain.value = 0.5;
      const gL2S = audioCtx.createGain(); gL2S.gain.value = 0.5;
      const gR2S = audioCtx.createGain(); gR2S.gain.value = -0.5;

      const midSum = audioCtx.createGain();
      const sideSum = audioCtx.createGain();

      midCutFilter1 = audioCtx.createBiquadFilter();
      midCutFilter1.type = "peaking";
      midCutFilter1.frequency.value = 580;
      midCutFilter1.Q.value = 0.75;
      midCutFilter1.gain.value = 0;

      midCutFilter2 = audioCtx.createBiquadFilter();
      midCutFilter2.type = "peaking";
      midCutFilter2.frequency.value = 2150;
      midCutFilter2.Q.value = 0.85;
      midCutFilter2.gain.value = 0;

      midVocalGain = audioCtx.createGain();
      midVocalGain.gain.value = 1.0;

      // Reconstruct L = Mid + Side, R = Mid - Side
      const gSInv = audioCtx.createGain();
      gSInv.gain.value = -1.0;

      mediaSrc.connect(splitter);
      splitter.connect(gL2M, 0);
      splitter.connect(gR2M, 1);
      gL2M.connect(midSum);
      gR2M.connect(midSum);

      splitter.connect(gL2S, 0);
      splitter.connect(gR2S, 1);
      gL2S.connect(sideSum);
      gR2S.connect(sideSum);

      midSum.connect(midCutFilter1);
      midCutFilter1.connect(midCutFilter2);
      midCutFilter2.connect(midVocalGain);

      // Left = Mid_filtered + Side
      midVocalGain.connect(merger, 0, 0);
      sideSum.connect(merger, 0, 0);

      // Right = Mid_filtered - Side
      midVocalGain.connect(merger, 0, 1);
      sideSum.connect(gSInv);
      gSInv.connect(merger, 0, 1);

      merger.connect(audioCtx.destination);
      useElementDuckFallback = false;
      webAudioHookedVideos.add(video);
    } catch (_) {
      useElementDuckFallback = true;
      baseVideoVolume = video.volume || 1.0;
      webAudioHookedVideos.add(video);
    }
  }

  function setVocalCutActive(active) {
    const applyCut = active && settings.vocalCut && settings.enabled;
    if (audioCtx && midCutFilter1 && midCutFilter2 && midVocalGain && !useElementDuckFallback) {
      const t = audioCtx.currentTime;
      midCutFilter1.gain.setTargetAtTime(applyCut ? -14.0 : 0.0, t, 0.018);
      midCutFilter2.gain.setTargetAtTime(applyCut ? -14.0 : 0.0, t, 0.018);
      midVocalGain.gain.setTargetAtTime(applyCut ? 0.42 : 1.0, t, 0.022);
    } else if (activeVideo && useElementDuckFallback) {
      if (applyCut) {
        activeVideo.volume = Math.min(baseVideoVolume, 0.25);
      } else {
        activeVideo.volume = baseVideoVolume;
      }
    }
  }

  function stopAllDubPlayback(hardFlush = false) {
    for (const entry of scheduledEntries.values()) {
      entry.aborted = true;
      if (entry.startTimer) clearTimeout(entry.startTimer);
      try {
        entry.node.stop(0);
        entry.node.disconnect();
      } catch (_) {}
    }
    scheduledEntries.clear();
    if (hardFlush) {
      readySegments.clear();
      playedSegIds.clear();
    }
    setVocalCutActive(false);
    if (subBoxEl) subBoxEl.classList.remove("visible");
  }

  function parseTsClient(h, m, s, ms) {
    return (h ? Number(h) : 0) * 3600 + Number(m) * 60 + Number(s) + Number(ms) / 1000;
  }

  function parseVttOrSrtClient(rawText) {
    const out = [];
    const blocks = String(rawText || "").trim().split(/\r?\n\r?\n+/);
    const tsRe = /(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})/;
    for (const blk of blocks) {
      const lines = blk.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      if (!lines.length || /^(WEBVTT|NOTE|STYLE)/i.test(lines[0])) continue;
      let tsIdx = -1;
      let m = null;
      for (let i = 0; i < Math.min(lines.length, 3); i++) {
        m = tsRe.exec(lines[i]);
        if (m) {
          tsIdx = i;
          break;
        }
      }
      if (!m) continue;
      const ps = parseTsClient(m[1], m[2], m[3], m[4]);
      const pe = parseTsClient(m[5], m[6], m[7], m[8]);
      const txt = lines
        .slice(tsIdx + 1)
        .map((l) => l.replace(/<[^>]+>|\{\\[^}]+\}/g, "").trim())
        .filter(Boolean)
        .join(" ")
        .replace(/\s+/g, " ")
        .trim();
      if (txt && pe > ps + 0.05) {
        out.push({ pts_start: Number(ps.toFixed(3)), pts_end: Number(pe.toFixed(3)), text: txt });
      }
    }
    return out;
  }

  function parseJson3Client(rawJson) {
    try {
      const data = typeof rawJson === "string" ? JSON.parse(rawJson) : rawJson;
      const events = data?.events || [];
      const out = [];
      for (let i = 0; i < events.length; i++) {
        const ev = events[i];
        if (!Array.isArray(ev.segs)) continue;
        const txt = ev.segs.map((s) => s.utf8 || "").join("").replace(/\s+/g, " ").trim();
        if (!txt || txt === "[Music]" || txt === "[Applause]" || txt === "♪") continue;
        const ps = Number(ev.tStartMs || 0) / 1000;
        let pe = ps + Number(ev.dDurationMs || 2000) / 1000;
        if (i + 1 < events.length && events[i + 1].tStartMs != null) {
          const nxt = Number(events[i + 1].tStartMs) / 1000;
          if (nxt > ps + 0.12) pe = Math.min(pe, nxt);
        }
        out.push({ pts_start: Number(ps.toFixed(3)), pts_end: Number(Math.max(pe, ps + 0.25).toFixed(3)), text: txt });
      }
      return out;
    } catch (_) {
      return [];
    }
  }

  function pumpSubtitleWindow(forceFromPlayhead = false) {
    if (!settings.enabled || !hasSubTrack || cachedSubCues.length === 0) return;
    const curT = activeVideo ? activeVideo.currentTime || 0 : 0;
    if (forceFromPlayhead || sentCueCursor < curT - 0.5 || sentCueCursor > curT + 30.0) {
      sentCueCursor = Math.max(curT - 0.4, 0);
    }
    if (sentCueCursor >= curT + 12.0) return;
    const winStart = Math.max(sentCueCursor, curT - 0.4);
    const winEnd = curT + 22.0;
    const winCues = cachedSubCues.filter((c) => c.pts_end > winStart && c.pts_start <= winEnd).slice(0, 18);
    sentCueCursor = winEnd;
    if (winCues.length > 0) {
      sendToBackend({ type: "cues_window", cues: winCues, stitch: true });
    }
  }

  function base64ToArrayBuffer(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes.buffer;
  }

  async function handleBackendPayload(payload) {
    if (payload.type === "lease_ack" && payload.badge) {
      showBadge(payload.badge, 3000);
      return;
    }

    if (payload.type === "flush_audio") {
      stopAllDubPlayback(true);
      return;
    }

    if (payload.type === "scheduled_dub" && payload.wav_b64) {
      if (!audioCtx && activeVideo) setupWebAudioForVideo(activeVideo);
      if (!audioCtx) return;

      try {
        const wavBuf = base64ToArrayBuffer(payload.wav_b64);
        const audioBuf = await audioCtx.decodeAudioData(wavBuf);
        const seg = { ...payload, audioBuf };
        readySegments.set(seg.seg_id, seg);

        // Release initial ~1.2s sync hold the instant segment #1 is ready!
        if (holdingForFirstCue && activeVideo) {
          holdingForFirstCue = false;
          if (syncHoldTimer) clearTimeout(syncHoldTimer);
          showBadge("🟢 VibeDub Web Zero-Delay 0.0s", 2800);
          activeVideo.play().catch(() => {});
        }

        scheduleDueSegments();
      } catch (_) {}
    }
  }

  function scheduleDueSegments() {
    if (!settings.enabled || !activeVideo || activeVideo.paused || !audioCtx) return;
    if (audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }

    const vTime = activeVideo.currentTime;
    const rate = activeVideo.playbackRate || 1.0;

    for (const [segId, seg] of readySegments.entries()) {
      if (playedSegIds.has(segId) || scheduledEntries.has(segId)) continue;
      const deltaVideoS = seg.pts_start - vTime;
      if (deltaVideoS < -0.55) {
        // Stale cue behind playhead
        playedSegIds.add(segId);
        readySegments.delete(segId);
        continue;
      }
      // Schedule into WebAudio hardware clock when within 2.5s of playhead for sample-accurate 0.0ms start!
      if (deltaVideoS <= 2.5) {
        const delayWallS = Math.max(deltaVideoS / rate, 0);
        const startAt = audioCtx.currentTime + delayWallS;

        const srcNode = audioCtx.createBufferSource();
        srcNode.buffer = seg.audioBuf;
        srcNode.playbackRate.value = rate;
        srcNode.connect(dubMasterGain);

        const entry = { node: srcNode, startTimer: null, started: false, aborted: false };
        scheduledEntries.set(segId, entry);
        srcNode.start(startAt);

        entry.startTimer = setTimeout(() => {
          if (entry.aborted || !activeVideo || activeVideo.paused || !settings.enabled) return;
          entry.started = true;
          playedSegIds.add(segId);
          setVocalCutActive(true);
          if (settings.showWebSub) {
            ensureOverlay();
            const prefix = seg.speaker_name ? `[${seg.speaker_name}] ` : "";
            subViEl.textContent = `${prefix}${seg.vi_text || ""}`;
            subOrigEl.textContent = seg.source_text || "";
            subBoxEl.classList.add("visible");
          }
        }, Math.round(delayWallS * 1000));

        srcNode.onended = () => {
          scheduledEntries.delete(segId);
          if (entry.aborted) return;
          playedSegIds.add(segId);
          readySegments.delete(segId);
          const anyPlaying = [...scheduledEntries.values()].some((e) => e.started && !e.aborted);
          if (!anyPlaying) {
            setVocalCutActive(false);
            if (subBoxEl) subBoxEl.classList.remove("visible");
          }
        };
      }
    }
  }

  // Extract DOM `<track>` / `textTracks` cues if already loaded on `<video>`
  function harvestDomTextTracks(video) {
    if (!video.textTracks || video.textTracks.length === 0) return;
    for (let i = 0; i < video.textTracks.length; i++) {
      const trk = video.textTracks[i];
      if (!trk.cues || trk.cues.length === 0) continue;
      if ((trk.language || "").toLowerCase().startsWith("vi")) continue;
      const cues = [];
      for (let j = 0; j < trk.cues.length; j++) {
        const c = trk.cues[j];
        if (c.text && c.endTime > c.startTime) {
          cues.push({
            pts_start: Number(c.startTime.toFixed(3)),
            pts_end: Number(c.endTime.toFixed(3)),
            text: String(c.text).replace(/<[^>]+>/g, " ").trim(),
            lang: trk.language || "auto",
          });
        }
      }
      if (cues.length > 0) {
        hasSubTrack = true;
        cachedSubCues = cues;
        sentCueCursor = -1;
        pumpSubtitleWindow(true);
        break;
      }
    }
  }

  function isAudibleContentVideo(video) {
    if (!video) return false;
    if (video.muted || video.volume === 0) return false;
    if (Number.isFinite(video.duration) && video.duration > 0 && video.duration < 2.5) return false;
    return true;
  }

  function bindVideoElement(video) {
    if (video.__vibedubBound) return;
    video.__vibedubBound = true;

    const activateThisVideo = () => {
      const nextUrl = video.currentSrc || location.href;
      if (currentMediaUrl && nextUrl !== currentMediaUrl) {
        hasSubTrack = false;
        cachedSubCues = [];
        sentCueCursor = -1;
        stopAllDubPlayback(true);
      }
      activeVideo = video;
      currentMediaUrl = nextUrl;
      setupWebAudioForVideo(video);
      harvestDomTextTracks(video);
    };

    video.addEventListener("play", () => {
      if (!isAudibleContentVideo(video)) return;
      activateThisVideo();
      if (!settings.enabled) return;
      sendToBackend({
        type: "hello",
        has_subtitles: hasSubTrack,
        paused: false,
        takeover: !document.hidden,
      });
      pumpSubtitleWindow(false);

      // Smart 1.2–1.45s initial sync hold ONLY when zero lookahead segments are buffered near playhead
      const hasUpcoming = [...readySegments.values()].some(
        (s) => s.pts_end >= video.currentTime && s.pts_start <= video.currentTime + 8.0
      );
      if (!hasUpcoming && !holdingForFirstCue && video.readyState >= 2 && video.duration > 5) {
        holdingForFirstCue = true;
        video.pause();
        showBadge("⏳ Đang đồng bộ lồng tiếng 0.0s...", INITIAL_SYNC_HOLD_MS + 400);
        syncHoldTimer = setTimeout(() => {
          if (holdingForFirstCue) {
            holdingForFirstCue = false;
            showBadge("🟢 VibeDub Web Zero-Delay 0.0s", 2600);
            video.play().catch(() => {});
          }
        }, INITIAL_SYNC_HOLD_MS);
      } else {
        scheduleDueSegments();
      }
    });

    video.addEventListener("volumechange", () => {
      if (activeVideo === video && (video.muted || video.volume === 0)) {
        stopAllDubPlayback(false);
        sendToBackend({ type: "pause", paused: true });
      } else if (!video.paused && isAudibleContentVideo(video) && settings.enabled) {
        activateThisVideo();
        sendToBackend({ type: "hello", has_subtitles: hasSubTrack, paused: false, takeover: !document.hidden });
        pumpSubtitleWindow(false);
      }
    });

    video.addEventListener("pause", () => {
      if (holdingForFirstCue) return; // Ignore our own brief initial sync gate pause
      stopAllDubPlayback(false); // Preserve pre-buffered readySegments across pause!
      if (activeVideo === video) {
        sendToBackend({ type: "pause", paused: true });
      }
    });

    video.addEventListener("seeking", () => {
      if (activeVideo !== video) return;
      stopAllDubPlayback(true);
      sendToBackend({ type: "seek", playhead_s: Number(video.currentTime.toFixed(3)) });
      pumpSubtitleWindow(true);
    });

    video.addEventListener("timeupdate", () => {
      if (activeVideo === video && !video.paused && isAudibleContentVideo(video)) {
        pumpSubtitleWindow(false);
        scheduleDueSegments();
      }
    });

    if (!video.paused && isAudibleContentVideo(video)) {
      activateThisVideo();
      sendToBackend({ type: "hello", has_subtitles: hasSubTrack, paused: false, takeover: !document.hidden });
      pumpSubtitleWindow(false);
    }
  }

  // Receive intercepted MSE buffers & Subtitle tracks from MAIN world `page_hook.js`
  window.addEventListener("message", (evt) => {
    if (evt.source !== window || evt.data?.ns !== MSG_NS) return;
    if (!settings.enabled) return;

    const { eventType, detail } = evt.data;
    if (eventType === "subtitle_payload") {
      let parsed = [];
      if (detail.format === "vtt") {
        parsed = parseVttOrSrtClient(detail.raw);
      } else if (detail.format === "json3") {
        parsed = parseJson3Client(detail.raw);
      } else if (detail.format === "cues" && Array.isArray(detail.cues)) {
        parsed = detail.cues;
      }
      if (parsed.length > 0) {
        hasSubTrack = true;
        if (detail.url && detail.url !== lastSubUrl) {
          lastSubUrl = detail.url;
          cachedSubCues = parsed;
          sentCueCursor = -1;
        } else if (parsed.length >= cachedSubCues.length) {
          cachedSubCues = parsed;
        }
        pumpSubtitleWindow(false);
      }
      return;
    }

    if (eventType === "mse_audio_segment" && detail?.data_b64) {
      if (activeVideo && !isAudibleContentVideo(activeVideo)) return;
      // Send future lookahead segments within +28s of playhead:
      // - If `hasSubTrack == true` (Branch A): `diarize_only: true` feeds 192-d ONNX Speaker Tracker (0 Whisper GPU load!)
      // - If `hasSubTrack == false` (Branch B): runs full VAD + MLX Whisper + Batch Translation!
      const curT = activeVideo ? activeVideo.currentTime : 0;
      if (detail.pts_end < curT - 0.5 || detail.pts_start > curT + 28.0) return;

      sendToBackend({
        type: "mse_segment",
        pts_offset_s: detail.pts_start,
        mime: detail.mime,
        data_b64: detail.data_b64,
        diarize_only: hasSubTrack,
      });
    }
  });

  // Batch scan `<video>` elements with MutationObserver + requestAnimationFrame (non-blocking per MV3 rules)
  function scanVideos() {
    const vids = Array.from(document.querySelectorAll("video"));
    if (vids.length === 0) return;
    requestAnimationFrame(() => {
      for (const v of vids) bindVideoElement(v);
    });
  }

  const domObs = new MutationObserver(() => scanVideos());
  domObs.observe(document.documentElement, { childList: true, subtree: true });

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", scanVideos, { once: true });
  } else {
    scanVideos();
  }

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && activeVideo && !activeVideo.paused && isAudibleContentVideo(activeVideo) && settings.enabled) {
      sendToBackend({ type: "hello", has_subtitles: hasSubTrack, paused: false, takeover: true });
    }
  });

  // Heartbeat every 1.2s while a video session exists in this tab (paused-aware & sticky, zero ping-pong!)
  setInterval(() => {
    if (activeVideo && activeVideo.isConnected && settings.enabled && isAudibleContentVideo(activeVideo)) {
      sendToBackend({
        type: "heartbeat",
        has_subtitles: hasSubTrack,
        paused: activeVideo.paused && !holdingForFirstCue,
        takeover: false,
      });
    }
  }, 1200);

  connectBackgroundPort();
})();
