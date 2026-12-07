// web/cinema.js — Built-in VibeDub v5.0 Zero-Delay Cinema Player (Opening-0s Preload, Strict Readiness Gate FSM, Binary FLAC WS & 5.1 Center Split)

(() => {
  const MAX_READINESS_HOLD_MS = 10000;
  const COLD_OPEN_FAST_START_S = 4.5;
  const AUDIO_HANDOFF_GRACE_MS = 1200;
  const MIN_PLAYBACK_RATE = 0.5;
  const MAX_PLAYBACK_RATE = 2.5;
  const MICRO_ADJUST_RATE_DELTA = 0.12;
  const MICRO_ADJUST_SMOOTHING = 0.15;
  const MICRO_ADJUST_RECOVERY_SMOOTHING = 0.22;
  const MICRO_ADJUST_DEADBAND_SECONDS = 0.18;
  const HARD_SYNC_DRIFT_SECONDS = 1.8;
  const MIN_SUBTITLE_PAGE_WEIGHT = 1;

  function normalizePlaybackRate(rate) {
    const r = Number(rate);
    if (!Number.isFinite(r) || r <= 0) return 1.0;
    return Math.min(MAX_PLAYBACK_RATE, Math.max(MIN_PLAYBACK_RATE, r));
  }

  function computeHandoffSchedule(idealStartCtxTime, prevEndCtxTime, baseRate, segBufferDurationS) {
    const safeBase = normalizePlaybackRate(baseRate);
    if (!Number.isFinite(prevEndCtxTime) || prevEndCtxTime <= idealStartCtxTime) {
      return {
        startAtCtxTime: idealStartCtxTime,
        initialPlaybackRate: safeBase,
        heldByGrace: false,
        fadePreviousAtCtxTime: null,
      };
    }
    const overrunWallS = prevEndCtxTime - idealStartCtxTime;
    const graceWallS = AUDIO_HANDOFF_GRACE_MS / 1000;
    if (overrunWallS <= graceWallS) {
      const delayedStart = prevEndCtxTime + 0.02;
      const catchupRatio = Math.min(
        MICRO_ADJUST_RATE_DELTA,
        (overrunWallS * safeBase) / Math.max(Number(segBufferDurationS) || 1.2, 0.8)
      );
      const catchupRate = Math.min(MAX_PLAYBACK_RATE, safeBase * (1 + catchupRatio));
      return {
        startAtCtxTime: delayedStart,
        initialPlaybackRate: Number(catchupRate.toFixed(4)),
        heldByGrace: true,
        fadePreviousAtCtxTime: null,
      };
    }
    return {
      startAtCtxTime: idealStartCtxTime,
      initialPlaybackRate: safeBase,
      heldByGrace: false,
      fadePreviousAtCtxTime: Math.max(0, idealStartCtxTime - 0.035),
    };
  }

  function computeDriftMicroAdjustRate(currentRate, baseRate, driftSeconds) {
    const safeBase = normalizePlaybackRate(baseRate);
    const cur = Number.isFinite(currentRate) && currentRate > 0 ? currentRate : safeBase;
    const minR = normalizePlaybackRate(safeBase * (1 - MICRO_ADJUST_RATE_DELTA));
    const maxR = normalizePlaybackRate(safeBase * (1 + MICRO_ADJUST_RATE_DELTA));

    if (!Number.isFinite(driftSeconds)) return safeBase;
    if (Math.abs(driftSeconds) > MICRO_ADJUST_DEADBAND_SECONDS) {
      const driftRatio = Math.max(-1, Math.min(1, driftSeconds / 1.0));
      const target = safeBase * (1 + driftRatio * MICRO_ADJUST_RATE_DELTA);
      const eased = cur + (target - cur) * MICRO_ADJUST_SMOOTHING;
      return Math.min(maxR, Math.max(minR, eased));
    }
    if (Math.abs(cur - safeBase) > 0.008) {
      const eased = cur + (safeBase - cur) * MICRO_ADJUST_RECOVERY_SMOOTHING;
      return Math.min(maxR, Math.max(minR, eased));
    }
    return safeBase;
  }

  function advanceEntryPlaybackState(entry, nowCtx, videoCurrentTime, baseRate, rescheduleFuture = false) {
    const safeBase = normalizePlaybackRate(baseRate);
    const prevRate = Number.isFinite(entry.currentRate) && entry.currentRate > 0 ? entry.currentRate : safeBase;
    const lastCtx = Number.isFinite(entry.lastRateCtxTime) ? entry.lastRateCtxTime : nowCtx;
    const dtWall = Math.max(0, nowCtx - lastCtx);
    const bufDur = Math.max(0.05, Number(entry.bufDurationS) || 0.05);

    entry.playedBufS = Math.min(bufDur, (Number(entry.playedBufS) || 0) + dtWall * prevRate);
    entry.lastRateCtxTime = nowCtx;
    const remBuf = Math.max(0.0, bufDur - entry.playedBufS);

    if (rescheduleFuture) {
      entry.currentRate = safeBase;
      entry.endAtCtxTime = nowCtx + remBuf / safeBase;
      return { nextRate: safeBase, driftSeconds: 0, remainingBufferS: remBuf };
    }

    const anchorPts = Number.isFinite(entry.anchorVideoPts) ? entry.anchorVideoPts : videoCurrentTime;
    const elapsedVideoS = videoCurrentTime - anchorPts;
    const drift = elapsedVideoS - entry.playedBufS;
    let nextRate = prevRate;
    if (Math.abs(drift) <= HARD_SYNC_DRIFT_SECONDS) {
      nextRate = computeDriftMicroAdjustRate(prevRate, safeBase, drift);
    } else {
      nextRate = safeBase;
    }
    entry.currentRate = nextRate;
    entry.endAtCtxTime = nowCtx + remBuf / Math.max(nextRate, MIN_PLAYBACK_RATE);
    return { nextRate, driftSeconds: drift, remainingBufferS: remBuf };
  }

  function splitSubtitleSentenceUnits(text, variant = "vi") {
    const norm = String(text || "").replace(/\s+/g, " ").trim();
    if (!norm) return [];
    if (typeof Intl !== "undefined" && typeof Intl.Segmenter === "function") {
      try {
        const seg = new Intl.Segmenter(variant === "vi" ? "vi" : "en", { granularity: "sentence" });
        const units = Array.from(seg.segment(norm))
          .map((it) => it.segment.replace(/\s+/g, " ").trim())
          .filter(Boolean);
        if (units.length > 1) return units;
      } catch (_) {}
    }
    const units = [];
    let start = 0;
    for (let i = 0; i < norm.length; i++) {
      if (!/[.!?。！？]/.test(norm[i])) continue;
      const nxt = norm[i + 1] || "";
      if (nxt && !/\s/.test(nxt) && !/[\u3040-\u30ff\u4e00-\u9fff]/.test(nxt)) continue;
      const unit = norm.slice(start, i + 1).replace(/\s+/g, " ").trim();
      if (unit) units.push(unit);
      start = i + 1;
    }
    const tail = norm.slice(start).replace(/\s+/g, " ").trim();
    if (tail) units.push(tail);
    return units;
  }

  function paginateSubtitleText(text, variant = "vi", fitFn = null) {
    const normalized = String(text || "").replace(/\s+/g, " ").trim();
    if (!normalized) return [];
    const maxFallbackChars = variant === "vi" ? 72 : 88;
    const doesFit = typeof fitFn === "function"
      ? (cand) => fitFn(cand, variant)
      : (cand) => cand.length <= maxFallbackChars;

    const paginateWords = (chunk) => {
      const norm = chunk.replace(/\s+/g, " ").trim();
      if (!norm) return [];
      const words = norm.split(/\s+/);
      if (words.length === 1 && norm.length > maxFallbackChars) {
        const cjkPages = [];
        const step = Math.max(24, Math.floor(maxFallbackChars * 0.6));
        for (let idx = 0; idx < norm.length; idx += step) {
          cjkPages.push(norm.slice(idx, idx + step));
        }
        return cjkPages;
      }
      const pages = [];
      let start = 0;
      while (start < words.length) {
        let bestEnd = -1;
        let strongEnd = -1;
        let weakCommaEnd = -1;
        for (let end = start; end < words.length; end++) {
          const cand = words.slice(start, end + 1).join(" ");
          if (!doesFit(cand)) break;
          bestEnd = end;
          if (/[.!?;:。！？；：]$/.test(words[end])) {
            strongEnd = end;
          } else if (/[,，、]$/.test(words[end])) {
            const wordCnt = end - start + 1;
            const minC = variant === "vi" ? 42 : 52;
            if (wordCnt >= 4 && cand.length >= minC) weakCommaEnd = end;
          }
        }
        if (bestEnd < start) {
          pages.push(words[start]);
          start++;
          continue;
        }
        const minBoundary = start + Math.floor((bestEnd - start + 1) * 0.55);
        const pageEnd = strongEnd >= minBoundary
          ? strongEnd
          : weakCommaEnd >= minBoundary
            ? weakCommaEnd
            : bestEnd;
        pages.push(words.slice(start, pageEnd + 1).join(" "));
        start = pageEnd + 1;
      }
      return pages.length > 0 ? pages : [norm];
    };

    const units = splitSubtitleSentenceUnits(normalized, variant);
    if (units.length > 1) {
      const pages = [];
      for (const u of units) {
        if (doesFit(u)) pages.push(u);
        else pages.push(...paginateWords(u));
      }
      if (pages.length > 0) return pages;
    }
    if (doesFit(normalized)) return [normalized];
    return paginateWords(normalized);
  }

  function calculateSubtitlePageWeight(text) {
    const norm = String(text || "").replace(/\s+/g, " ").trim();
    if (!norm) return MIN_SUBTITLE_PAGE_WEIGHT;
    return Math.max(MIN_SUBTITLE_PAGE_WEIGHT, norm.length + norm.split(/\s+/).length * 4);
  }

  function selectWeightedPageIndex(weights, ratio) {
    if (!Array.isArray(weights) || weights.length <= 1) return 0;
    const clamped = Math.max(0, Math.min(1, Number(ratio) || 0));
    const total = weights.reduce((s, w) => s + Math.max(MIN_SUBTITLE_PAGE_WEIGHT, Number(w) || 1), 0);
    const target = Math.min(total - Number.EPSILON, clamped * total);
    let cursor = 0;
    for (let i = 0; i < weights.length; i++) {
      cursor += Math.max(MIN_SUBTITLE_PAGE_WEIGHT, Number(weights[i]) || 1);
      if (target < cursor) return i;
    }
    return weights.length - 1;
  }

  function createReadinessGateFSM(opts = {}) {
    const requiredSegments = Math.max(1, Number(opts.requiredSegments || 2));
    const coldOpenLeadS = Number(opts.coldOpenLeadS || COLD_OPEN_FAST_START_S);
    const maxHoldMs = Number(opts.maxHoldMs || MAX_READINESS_HOLD_MS);

    let state = "IDLE";
    let targetPts = 0;
    let holdStartedMs = 0;
    let currentPlayEpoch = 0;
    let firstKnownCuePts = null;

    function countReadyAhead(readySegs, fromPts) {
      let count = 0;
      let maxEnd = fromPts;
      let hasImmediate = false;
      for (const s of readySegs) {
        if (!s) continue;
        if (s.pts_end >= fromPts - 0.15 && s.pts_start <= fromPts + 18.0) {
          count += 1;
          if (s.pts_start <= fromPts + 4.5) hasImmediate = true;
          if (s.pts_end > maxEnd) maxEnd = s.pts_end;
        }
      }
      return { count, hasImmediate, bufferedS: Math.max(0, maxEnd - fromPts) };
    }

    function isColdOpen(fromPts) {
      return Number.isFinite(firstKnownCuePts) && firstKnownCuePts - fromPts >= coldOpenLeadS;
    }

    return {
      getState: () => state,
      setFirstKnownCuePts: (pts) => {
        firstKnownCuePts = Number.isFinite(pts) ? Number(pts) : null;
      },
      onPlayRequest: (pts, readySegs, nowMs = 0) => {
        const reqPts = Math.max(0, Number(pts) || 0);
        if (state === "PLAYING" && Math.abs(reqPts - targetPts) < 1.5) {
          targetPts = reqPts;
          return { shouldHold: false, state, reason: "already_playing" };
        }
        targetPts = reqPts;
        if (isColdOpen(targetPts)) {
          state = "PLAYING";
          return { shouldHold: false, state, reason: "cold_open_fast_start" };
        }
        const stats = countReadyAhead(readySegs, targetPts);
        if (stats.hasImmediate || stats.bufferedS >= 3.0) {
          state = "PLAYING";
          return { shouldHold: false, state, reason: "already_buffered" };
        }
        state = "INITIAL_BUFFERING";
        holdStartedMs = nowMs;
        return { shouldHold: true, state, reason: "waiting_initial_buffer" };
      },
      onSeekRequest: (newPts, readySegs, nowMs = 0) => {
        targetPts = Math.max(0, Number(newPts) || 0);
        const stats = countReadyAhead(readySegs, targetPts);
        if (stats.hasImmediate || isColdOpen(targetPts)) {
          state = "PLAYING";
          return { shouldHold: false, state, instantSeek: true };
        }
        state = "SEEK_BUFFERING";
        holdStartedMs = nowMs;
        return { shouldHold: true, state, instantSeek: false };
      },
      onSegmentDecoded: (readySegs, nowMs = 0) => {
        if (state !== "INITIAL_BUFFERING" && state !== "SEEK_BUFFERING") {
          return { ready: state === "PLAYING", readyCount: 0 };
        }
        const stats = countReadyAhead(readySegs, targetPts);
        const elapsed = Math.max(0, (nowMs || 0) - holdStartedMs);
        const minNeeded = state === "SEEK_BUFFERING" ? 1 : requiredSegments;
        if ((stats.count >= minNeeded && stats.hasImmediate) || stats.bufferedS >= 5.5 || elapsed >= maxHoldMs || isColdOpen(targetPts)) {
          state = "PLAYING";
          return { ready: true, readyCount: stats.count };
        }
        return { ready: false, readyCount: stats.count };
      },
      shouldAcceptFlush: (flushEpoch, flushReason) => {
        const ep = Number(flushEpoch || 0);
        if (flushReason === "seek" && ep > 0 && ep <= currentPlayEpoch) {
          return false;
        }
        if (ep > currentPlayEpoch) currentPlayEpoch = ep;
        return true;
      },
      onPause: () => {
        if (state === "PLAYING") state = "IDLE";
      },
      reset: () => {
        state = "IDLE";
        targetPts = 0;
        holdStartedMs = 0;
        firstKnownCuePts = null;
      },
    };
  }

  globalThis.__vibedubCinemaExports = {
    AUDIO_HANDOFF_GRACE_MS,
    createReadinessGateFSM,
    normalizePlaybackRate,
    computeHandoffSchedule,
    computeDriftMicroAdjustRate,
    advanceEntryPlaybackState,
    paginateSubtitleText,
    calculateSubtitlePageWeight,
    selectWeightedPageIndex,
  };

  if (typeof window === "undefined" || typeof document === "undefined") {
    return;
  }

  const $ = (id) => document.getElementById(id);

  let audioCtx = null;
  let midCut1 = null;
  let midCut2 = null;
  let midGain = null;
  let dubGain = null;
  let videoHooked = false;

  let currentSession = null;
  let streamStartOffset = 0.0;
  let userDraggingSeek = false;
  let cinemaDubEnabled = true;
  let cinemaSubMode = "bilingual";
  let cinemaDubVolume = 1.0;

  const scheduledSegments = new Map();
  const earlySegmentsBySession = new Map(); // F05: holds WS segments arriving before applyLoadedMedia()
  const playedIds = new Set();
  const scheduledEntries = new Map(); // id -> { seg, node, segGain, startTimer, startAtCtxTime, endAtCtxTime, playStartTrueTime, started, aborted }
  let activeCinemaSeg = null;
  const cinemaPageCache = new Map();
  let lastCinemaSubKey = "";
  let cinemaHoldingGate = false;
  let cinemaResumingFromGate = false;
  let cinemaHoldTimer = null;
  const cinemaReadinessFSM = createReadinessGateFSM({ requiredSegments: 1, coldOpenLeadS: 4.5, maxHoldMs: MAX_READINESS_HOLD_MS });

  // In-player Shadow DOM Ghost Interface for Cinema Player
  let ghostHost = null;
  let ghostShadow = null;
  let measureEl = null;

  const CINEMA_GHOST_CSS = `
    :host {
      position: absolute;
      inset: 0;
      pointer-events: none;
      z-index: 30;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    :host([popover]) {
      position: fixed;
      inset: 0;
      width: 100vw;
      height: 100vh;
      margin: 0;
      padding: 0;
      border: none;
      background: transparent;
      overflow: visible;
    }
    #cg-fs-sub {
      position: absolute;
      bottom: 9%;
      left: 50%;
      transform: translateX(-50%);
      width: min(86%, 920px);
      text-align: center;
      pointer-events: none;
      display: none;
    }
    #cg-fs-sub.visible { display: block; }
    .cg-fs-box {
      display: inline-block;
      padding: 8px 16px;
      border-radius: 10px;
      background: rgba(8, 10, 15, 0.80);
      backdrop-filter: blur(6px);
      -webkit-backdrop-filter: blur(6px);
    }
    .cg-fs-vi {
      color: #facc15;
      font-size: clamp(18px, 1.15rem + 0.65vw, 26px);
      font-weight: 700;
      line-height: 1.35;
      text-shadow: 0 2px 6px rgba(0, 0, 0, 0.95);
    }
    .cg-fs-orig {
      color: #cbd5e1;
      font-size: clamp(13px, 0.85rem + 0.35vw, 18px);
      margin-top: 4px;
      line-height: 1.35;
    }
    .cg-btn {
      position: absolute;
      top: 12px;
      right: 12px;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 11px;
      border-radius: 999px;
      border: 1px solid rgba(16, 185, 129, 0.48);
      background: rgba(13, 16, 23, 0.84);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      color: #ecfdf5;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      pointer-events: auto;
      opacity: 0.9;
      transition: transform 0.16s ease, opacity 0.16s ease;
    }
    .cg-btn:hover { transform: scale(1.04); opacity: 1; }
    .cg-btn.off { border-color: rgba(148, 163, 184, 0.35); color: #94a3b8; }
    .cg-vis {
      display: inline-flex;
      align-items: flex-end;
      gap: 2px;
      width: 13px;
      height: 11px;
    }
    .cg-bar { width: 2.5px; height: 3px; background: #10b981; border-radius: 1px; }
    @keyframes cg-bounce { 0%, 100% { height: 3px; } 50% { height: 11px; } }
    .cg-vis.active .cg-bar:nth-child(1) { animation: cg-bounce 0.56s infinite 0.08s; }
    .cg-vis.active .cg-bar:nth-child(2) { animation: cg-bounce 0.56s infinite 0.24s; }
    .cg-vis.active .cg-bar:nth-child(3) { animation: cg-bounce 0.56s infinite 0.16s; }
    #cg-popover {
      position: absolute;
      top: 46px;
      right: 12px;
      width: 268px;
      background: rgba(15, 18, 25, 0.94);
      backdrop-filter: blur(20px);
      -webkit-backdrop-filter: blur(20px);
      border: 1px solid rgba(255, 255, 255, 0.10);
      border-radius: 13px;
      box-shadow: 0 16px 44px rgba(0, 0, 0, 0.72);
      padding: 13px 14px;
      color: #f3f4f6;
      display: none;
      pointer-events: auto;
    }
    #cg-popover.open { display: block; }
    .cg-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
      font-size: 12px;
      font-weight: 600;
    }
    .cg-group { display: flex; flex-direction: column; margin-bottom: 10px; font-size: 11px; color: #9ca3af; gap: 4px; }
    .cg-select {
      background: #1c1f28;
      border: 1px solid #3f3f46;
      border-radius: 7px;
      color: #f8fafc;
      padding: 5px 8px;
      font-size: 12px;
    }
    input[type="range"] { width: 100%; accent-color: #10b981; }
    .cg-foot {
      padding-top: 8px;
      border-top: 1px solid rgba(255, 255, 255, 0.08);
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      color: #94a3b8;
    }
  `;

  function ensureCinemaGhostUI() {
    const fsEl = document.fullscreenElement;
    const isRawVideoFs = !!(fsEl && fsEl.tagName === "VIDEO");
    const box = (fsEl && fsEl instanceof HTMLElement && !isRawVideoFs)
      ? fsEl
      : document.querySelector(".cinema-video-box");
    if (!(box instanceof HTMLElement)) return;
    if (!ghostHost) {
      ghostHost = document.createElement("div");
      ghostHost.id = "cinema-ghost-host";
      ghostShadow = ghostHost.attachShadow({ mode: "open" });
      const st = document.createElement("style");
      st.textContent = CINEMA_GHOST_CSS;
      const tpl = document.createElement("template");
      tpl.innerHTML = `
        <button type="button" id="cg-btn" class="cg-btn" title="Cấu hình nhanh Rạp Chiếu 0.0s">
          <span>🎧 0.0s</span>
          <span id="cg-vis" class="cg-vis"><span class="cg-bar"></span><span class="cg-bar"></span><span class="cg-bar"></span></span>
        </button>
        <div id="cg-popover" role="dialog" aria-label="Tùy chỉnh Rạp Chiếu">
          <div class="cg-row">
            <span>Bật lồng tiếng Việt</span>
            <input type="checkbox" id="cg-chk-dub" checked />
          </div>
          <div class="cg-group">
            <div style="display:flex;justify-content:space-between;">
              <span>Âm lượng giọng đọc</span>
              <strong id="cg-vol-txt" style="color:#34d399;">100%</strong>
            </div>
            <input type="range" id="cg-vol" min="0" max="1.5" step="0.05" value="1.0" />
          </div>
          <div class="cg-group">
            <span>Hiển thị phụ đề phân trang</span>
            <select id="cg-submode" class="cg-select">
              <option value="bilingual">Song ngữ (Gốc + Việt)</option>
              <option value="vi">Chỉ Tiếng Việt</option>
              <option value="off">Tắt phụ đề</option>
            </select>
          </div>
          <div class="cg-row" style="margin-top:4px;margin-bottom:6px;">
            <button type="button" id="cg-btn-fs" style="width:100%;padding:5px 8px;border-radius:7px;border:1px solid #3f3f46;background:#1c1f28;color:#e2e8f0;font-size:11px;font-weight:600;cursor:pointer;">⛶ Toàn màn hình kèm phụ đề</button>
          </div>
          <div class="cg-foot">
            <span id="cg-spk">🎭 Sẵn sàng</span>
            <span id="cg-rate">1.0x</span>
          </div>
        </div>
        <div id="cg-fs-sub">
          <div class="cg-fs-box">
            <div id="cg-fs-vi" class="cg-fs-vi"></div>
            <div id="cg-fs-orig" class="cg-fs-orig"></div>
          </div>
        </div>
      `;
      ghostShadow.append(st, tpl.content.cloneNode(true));

      const btn = ghostShadow.getElementById("cg-btn");
      const pop = ghostShadow.getElementById("cg-popover");
      const chk = ghostShadow.getElementById("cg-chk-dub");
      const vol = ghostShadow.getElementById("cg-vol");
      const subSel = ghostShadow.getElementById("cg-submode");
      const fsBtn = ghostShadow.getElementById("cg-btn-fs");

      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        pop.classList.toggle("open");
      });
      pop.addEventListener("click", (e) => e.stopPropagation());
      fsBtn?.addEventListener("click", () => {
        const wrapBox = document.querySelector(".cinema-video-box");
        if (document.fullscreenElement) {
          document.exitFullscreen?.().catch(() => {});
        } else {
          wrapBox?.requestFullscreen?.().catch(() => {});
        }
        pop.classList.remove("open");
      });
      chk.addEventListener("change", () => {
        cinemaDubEnabled = chk.checked;
        btn.classList.toggle("off", !cinemaDubEnabled);
        if (!cinemaDubEnabled) {
          flushDubNodes(false);
        } else {
          pumpCinemaSchedule();
        }
      });
      vol.addEventListener("input", () => {
        cinemaDubVolume = Number(vol.value);
        ghostShadow.getElementById("cg-vol-txt").textContent = `${Math.round(cinemaDubVolume * 100)}%`;
        if (dubGain) dubGain.gain.value = cinemaDubVolume;
      });
      subSel.addEventListener("change", () => {
        cinemaSubMode = subSel.value;
        cinemaPageCache.clear();
        lastCinemaSubKey = "";
        renderCinemaPaginatedSubtitle();
      });
      document.addEventListener("click", (e) => {
        const path = e.composedPath ? e.composedPath() : [];
        if (pop.classList.contains("open") && !path.includes(pop) && !path.includes(btn)) {
          pop.classList.remove("open");
        }
      });
    }
    if (ghostHost.parentNode !== box && box.tagName !== "VIDEO") {
      if ("moveBefore" in Element.prototype && ghostHost.isConnected) {
        try {
          box.moveBefore(ghostHost, null);
        } catch (_) {
          box.insertBefore(ghostHost, null);
        }
      } else {
        box.insertBefore(ghostHost, null);
      }
    }
    if (isRawVideoFs) {
      if (!ghostHost.hasAttribute("popover")) ghostHost.setAttribute("popover", "manual");
      try {
        ghostHost.showPopover?.();
      } catch (_) {}
    } else if (ghostHost.hasAttribute("popover")) {
      try {
        ghostHost.hidePopover?.();
      } catch (_) {}
      ghostHost.removeAttribute("popover");
    }
  }

  function setCinemaVisualizer(active) {
    ghostShadow?.getElementById("cg-vis")?.classList.toggle("active", !!active);
  }

  const isNative = () => !!window.webkit?.messageHandlers?.vibedub;

  function getTruePlayhead(video) {
    return streamStartOffset + (video ? video.currentTime || 0 : 0);
  }

  function formatClock(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    if (h > 0) {
      return `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
    }
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function ensureCinemaWebAudio(video) {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      audioCtx = new AC({ sampleRate: 48000 });
      dubGain = audioCtx.createGain();
      dubGain.gain.value = cinemaDubVolume;
      dubGain.connect(audioCtx.destination);
    }
    if (videoHooked || !video) return;

    try {
      const src = audioCtx.createMediaElementSource(video);
      const splitter = audioCtx.createChannelSplitter(2);
      const merger = audioCtx.createChannelMerger(2);

      const gL2M = audioCtx.createGain(); gL2M.gain.value = 0.5;
      const gR2M = audioCtx.createGain(); gR2M.gain.value = 0.5;
      const gL2S = audioCtx.createGain(); gL2S.gain.value = 0.5;
      const gR2S = audioCtx.createGain(); gR2S.gain.value = -0.5;

      const midNode = audioCtx.createGain();
      const sideNode = audioCtx.createGain();
      const sideInv = audioCtx.createGain(); sideInv.gain.value = -1.0;

      midCut1 = audioCtx.createBiquadFilter();
      midCut1.type = "peaking";
      midCut1.frequency.value = 580;
      midCut1.Q.value = 0.75;
      midCut1.gain.value = 0;

      midCut2 = audioCtx.createBiquadFilter();
      midCut2.type = "peaking";
      midCut2.frequency.value = 2150;
      midCut2.Q.value = 0.85;
      midCut2.gain.value = 0;

      midGain = audioCtx.createGain();
      midGain.gain.value = 1.0;

      src.connect(splitter);
      splitter.connect(gL2M, 0);
      splitter.connect(gR2M, 1);
      gL2M.connect(midNode);
      gR2M.connect(midNode);

      splitter.connect(gL2S, 0);
      splitter.connect(gR2S, 1);
      gL2S.connect(sideNode);
      gR2S.connect(sideNode);

      midNode.connect(midCut1);
      midCut1.connect(midCut2);
      midCut2.connect(midGain);

      midGain.connect(merger, 0, 0);
      sideNode.connect(merger, 0, 0);

      midGain.connect(merger, 0, 1);
      sideNode.connect(sideInv);
      sideInv.connect(merger, 0, 1);

      merger.connect(audioCtx.destination);
      videoHooked = true;
    } catch (err) {
      console.warn("Cinema WebAudio fallback:", err);
      videoHooked = true;
    }
  }

  function setMidSideCut(active) {
    if (currentSession?.has_surround_center) return;
    if (!audioCtx || !midCut1 || !midCut2 || !midGain) return;
    const now = audioCtx.currentTime;
    midCut1.gain.setTargetAtTime(active ? -14.0 : 0.0, now, 0.018);
    midCut2.gain.setTargetAtTime(active ? -14.0 : 0.0, now, 0.018);
    midGain.gain.setTargetAtTime(active ? 0.40 : 1.0, now, 0.020);
  }

  function doesCinemaPageFit(text, variant) {
    const ov = $("cinemaSubOverlay");
    const boxW = Math.round((ov?.parentElement?.getBoundingClientRect().width || 0) * 0.82);
    if (boxW <= 100) return text.length <= (variant === "vi" ? 72 : 88);
    if (!measureEl || !measureEl.isConnected) {
      measureEl = document.createElement("div");
      measureEl.setAttribute("aria-hidden", "true");
      measureEl.style.cssText =
        "position:fixed;visibility:hidden;pointer-events:none;left:-9999px;top:0;line-height:1.35;font-weight:700;";
      document.body.appendChild(measureEl);
    }
    measureEl.style.width = `${boxW}px`;
    measureEl.style.fontSize = variant === "vi" ? "20px" : "14px";
    measureEl.textContent = text;
    const lh = variant === "vi" ? 27 : 19;
    return measureEl.scrollHeight <= lh * 2 + 4;
  }

  function renderCinemaPaginatedSubtitle() {
    const ov = $("cinemaSubOverlay");
    const video = $("cinemaVideo");
    if (!ov) return;
    if (!cinemaDubEnabled || cinemaSubMode === "off" || !activeCinemaSeg) {
      ov.hidden = true;
      ghostShadow?.getElementById("cg-fs-sub")?.classList.remove("visible");
      lastCinemaSubKey = "hidden";
      return;
    }

    const seg = activeCinemaSeg;
    const curT = getTruePlayhead(video);
    const dur = Math.max(0.15, (seg.pts_end || seg.pts_start + 1.5) - seg.pts_start);
    const ratio = Math.max(0, Math.min(1, (curT - seg.pts_start) / dur));

    const cacheKey = `${seg.seg_id}:${cinemaSubMode}`;
    let bundle = cinemaPageCache.get(cacheKey);
    if (!bundle) {
      let viPages = paginateSubtitleText(seg.vi_text || "", "vi", doesCinemaPageFit);
      let origPages = cinemaSubMode === "bilingual"
        ? paginateSubtitleText(seg.source_text || "", "en", doesCinemaPageFit)
        : [];
      if (cinemaSubMode === "bilingual") {
        const cnt = Math.max(viPages.length, origPages.length, 1);
        while (viPages.length < cnt) viPages.push("");
        while (origPages.length < cnt) origPages.push("");
      }
      const weights = viPages.map((p, i) => calculateSubtitlePageWeight(p || origPages[i] || ""));
      bundle = { viPages, origPages, weights: weights.length ? weights : [1] };
      if (cinemaPageCache.size > 120) cinemaPageCache.clear();
      cinemaPageCache.set(cacheKey, bundle);
    }

    const pageIdx = selectWeightedPageIndex(bundle.weights, ratio);
    const viTxt = bundle.viPages[pageIdx] || "";
    const origTxt = cinemaSubMode === "bilingual" ? bundle.origPages[pageIdx] || "" : "";
    const isRawVideoFs = !!(document.fullscreenElement && document.fullscreenElement.tagName === "VIDEO");
    const renderKey = `${cinemaSubMode}:${isRawVideoFs ? "vfs" : "box"}:${seg.seg_id}:${pageIdx}:${viTxt}:${origTxt}`;
    if (renderKey === lastCinemaSubKey) return;
    lastCinemaSubKey = renderKey;

    ov.hidden = isRawVideoFs;
    const fsSub = ghostShadow?.getElementById("cg-fs-sub");
    if (fsSub) {
      fsSub.classList.toggle("visible", isRawVideoFs);
      const fsVi = ghostShadow.getElementById("cg-fs-vi");
      const fsOrig = ghostShadow.getElementById("cg-fs-orig");
      if (fsVi) fsVi.textContent = seg.speaker_name ? `[${seg.speaker_name}] ${viTxt}` : viTxt;
      if (fsOrig) {
        fsOrig.textContent = origTxt;
        fsOrig.style.display = cinemaSubMode === "bilingual" && origTxt ? "block" : "none";
      }
    }
    const spkEl = $("cinemaSubSpeaker");
    if (spkEl) {
      spkEl.textContent = seg.speaker_name || "";
      spkEl.style.background = seg.speaker_color || "#38bdf8";
      spkEl.hidden = !seg.speaker_name;
    }
    if ($("cinemaSubVi")) $("cinemaSubVi").textContent = viTxt;
    if ($("cinemaSubOrig")) {
      $("cinemaSubOrig").textContent = origTxt;
      $("cinemaSubOrig").hidden = cinemaSubMode !== "bilingual" || !origTxt;
    }
    const ghostSpk = ghostShadow?.getElementById("cg-spk");
    if (ghostSpk && seg.speaker_name) {
      ghostSpk.textContent = `🎭 ${seg.speaker_name}${seg.pronoun_pair ? " · " + seg.pronoun_pair : ""}`;
    }
  }

  function flushDubNodes(hardFlush = false) {
    for (const entry of scheduledEntries.values()) {
      entry.aborted = true;
      if (entry.startTimer) clearTimeout(entry.startTimer);
      try {
        entry.node.stop(0);
        entry.node.disconnect();
        entry.segGain?.disconnect();
      } catch (_) {}
    }
    scheduledEntries.clear();
    activeCinemaSeg = null;
    if (hardFlush) {
      scheduledSegments.clear();
      playedIds.clear();
      cinemaPageCache.clear();
    }
    setMidSideCut(false);
    setCinemaVisualizer(false);
    const subOverlay = $("cinemaSubOverlay");
    if (subOverlay) subOverlay.hidden = true;
    ghostShadow?.getElementById("cg-fs-sub")?.classList.remove("visible");
    lastCinemaSubKey = "hidden";
  }

  function b64ToArrayBuffer(b64) {
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return u8.buffer;
  }

  async function ingestScheduledDub(seg) {
    if (!seg) return;
    // F05: If WS segment arrives before HTTP /api/cinema/open-* finishes, queue by session_id instead of dropping!
    if (!currentSession) {
      const sid = seg.session_id || "__pending__";
      const list = earlySegmentsBySession.get(sid) || [];
      list.push(seg);
      if (list.length > 32) list.shift();
      earlySegmentsBySession.set(sid, list);
      return;
    }
    if (seg.session_id && currentSession.session_id && seg.session_id !== currentSession.session_id) {
      return;
    }
    const video = $("cinemaVideo");
    ensureCinemaWebAudio(video);
    ensureCinemaGhostUI();

    const isPassthrough = !!(seg.is_music_passthrough || seg.is_native_vi_passthrough);
    const hasBinaryBuf = seg.audioArrayBuffer instanceof ArrayBuffer && seg.audioArrayBuffer.byteLength > 0;
    const rawB64 = seg.audio_b64 || seg.wav_b64 || "";
    if (isPassthrough || (!hasBinaryBuf && !rawB64)) {
      scheduledSegments.set(seg.seg_id, { ...seg, audioBuf: null, isPassthrough: true });
      updateBufferBadge();
      pumpCinemaSchedule();
      return;
    }
    if (!audioCtx) return;
    try {
      const rawBuf = hasBinaryBuf ? seg.audioArrayBuffer.slice(0) : b64ToArrayBuffer(rawB64);
      const audioBuf = await audioCtx.decodeAudioData(rawBuf);
      scheduledSegments.set(seg.seg_id, { ...seg, audioBuf, isPassthrough: false });
      const check = cinemaReadinessFSM.onSegmentDecoded([...scheduledSegments.values()], performance.now());
      if (cinemaHoldingGate && check.ready && video) {
        cinemaHoldingGate = false;
        if (cinemaHoldTimer) clearTimeout(cinemaHoldTimer);
        cinemaResumingFromGate = true;
        if ($("cinemaStatusMsg")) $("cinemaStatusMsg").textContent = "🟢 Đã đồng bộ 0.0s delay!";
        video.play().catch(() => { cinemaResumingFromGate = false; });
      }
      updateBufferBadge();
      pumpCinemaSchedule();
    } catch (e) {
      console.error("decodeAudioData error", e);
    }
  }

  function updateBufferBadge() {
    const video = $("cinemaVideo");
    const badge = $("cinemaAheadStat");
    if (!video || !badge) return;
    const cur = getTruePlayhead(video);
    let maxEnd = cur;
    for (const s of scheduledSegments.values()) {
      if (s.pts_end > maxEnd) maxEnd = s.pts_end;
    }
    const ahead = Math.max(0, maxEnd - cur);
    badge.textContent = `Đệm đọc trước: +${ahead.toFixed(1)}s`;

    const seekWrap = $("cinemaSeekBarWrap");
    const dur = Number(currentSession?.duration_s || video.duration || 0);
    if (seekWrap && Number.isFinite(dur) && dur > 0) {
      seekWrap.hidden = false;
      const seekRange = $("cinemaSeekRange");
      if (seekRange && !userDraggingSeek) {
        seekRange.max = String(dur);
        seekRange.value = String(Math.min(cur, dur));
      }
      if ($("cinemaTimeCur")) $("cinemaTimeCur").textContent = formatClock(cur);
      if ($("cinemaTimeDur")) $("cinemaTimeDur").textContent = formatClock(dur);
    }
  }

  function getLatestCinemaEndCtx() {
    let latestEnd = -Infinity;
    let latestEntry = null;
    for (const entry of scheduledEntries.values()) {
      if (!entry.aborted && entry.endAtCtxTime > latestEnd) {
        latestEnd = entry.endAtCtxTime;
        latestEntry = entry;
      }
    }
    return { latestEnd, latestEntry };
  }

  function pumpCinemaSchedule() {
    const video = $("cinemaVideo");
    updateBufferBadge();
    if (!cinemaDubEnabled || !video || video.paused || !audioCtx || !currentSession) return;
    if (audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }

    const curT = getTruePlayhead(video);
    const baseRate = normalizePlaybackRate(video.playbackRate);
    const rateEl = ghostShadow?.getElementById("cg-rate");
    if (rateEl) rateEl.textContent = `${baseRate.toFixed(2).replace(/\.00$/, ".0")}x`;

    const sorted = [...scheduledSegments.entries()].sort((a, b) => a[1].pts_start - b[1].pts_start);

    for (const [id, seg] of sorted) {
      if (playedIds.has(id) || scheduledEntries.has(id)) continue;
      const dt = seg.pts_start - curT;
      if (dt < -0.65) {
        playedIds.add(id);
        scheduledSegments.delete(id);
        continue;
      }
      if (dt <= 2.4) {
        if (seg.isPassthrough || !seg.audioBuf) {
          const delayMs = Math.max(0, Math.round((Math.max(dt, 0) / baseRate) * 1000));
          const durMs = Math.max(400, Math.round((((seg.pts_end || seg.pts_start + 2.0) - seg.pts_start) / baseRate) * 1000));
          const passEntry = { seg, node: null, segGain: null, startTimer: null, endAtCtxTime: audioCtx.currentTime, started: false, aborted: false };
          scheduledEntries.set(id, passEntry);
          passEntry.startTimer = setTimeout(() => {
            if (passEntry.aborted || !video || video.paused || !currentSession || !cinemaDubEnabled) return;
            passEntry.started = true;
            playedIds.add(id);
            activeCinemaSeg = seg;
            setMidSideCut(false);
            renderCinemaPaginatedSubtitle();
            setTimeout(() => {
              scheduledEntries.delete(id);
              scheduledSegments.delete(id);
              if (activeCinemaSeg === seg) {
                activeCinemaSeg = null;
                const ov = $("cinemaSubOverlay");
                if (ov) ov.hidden = true;
              }
            }, durMs);
          }, delayMs);
          continue;
        }
        const idealDelay = Math.max(dt / baseRate, 0);
        const idealStartCtx = audioCtx.currentTime + idealDelay;
        const { latestEnd, latestEntry } = getLatestCinemaEndCtx();

        const handoff = computeHandoffSchedule(idealStartCtx, latestEnd, baseRate, seg.audioBuf.duration);
        if (handoff.fadePreviousAtCtxTime !== null && latestEntry?.segGain) {
          try {
            latestEntry.segGain.gain.setValueAtTime(1.0, handoff.fadePreviousAtCtxTime);
            latestEntry.segGain.gain.linearRampToValueAtTime(0.0, handoff.fadePreviousAtCtxTime + 0.035);
          } catch (_) {}
        }

        const src = audioCtx.createBufferSource();
        src.buffer = seg.audioBuf;
        src.playbackRate.value = handoff.initialPlaybackRate;

        const segGain = audioCtx.createGain();
        segGain.gain.value = 1.0;
        src.connect(segGain);
        segGain.connect(dubGain);

        const startAt = Math.max(audioCtx.currentTime, handoff.startAtCtxTime);
        const wallDur = seg.audioBuf.duration / handoff.initialPlaybackRate;
        const delayMs = Math.max(0, Math.round((startAt - audioCtx.currentTime) * 1000));

        const entry = {
          seg,
          node: src,
          segGain,
          startTimer: null,
          startAtCtxTime: startAt,
          endAtCtxTime: startAt + wallDur,
          bufDurationS: seg.audioBuf.duration,
          playedBufS: 0.0,
          lastRateCtxTime: startAt,
          currentRate: handoff.initialPlaybackRate,
          anchorVideoPts: seg.pts_start,
          playStartTrueTime: seg.pts_start,
          started: false,
          aborted: false,
        };
        scheduledEntries.set(id, entry);
        src.start(startAt);

        entry.startTimer = setTimeout(() => {
          if (entry.aborted || !video || video.paused || !currentSession || !cinemaDubEnabled) return;
          entry.started = true;
          entry.playStartTrueTime = getTruePlayhead(video);
          entry.anchorVideoPts =
            Math.abs(entry.playStartTrueTime - seg.pts_start) <= 1.35 ? seg.pts_start : entry.playStartTrueTime;
          entry.startAtCtxTime = audioCtx.currentTime;
          entry.lastRateCtxTime = audioCtx.currentTime;
          entry.playedBufS = 0.0;
          playedIds.add(id);
          activeCinemaSeg = seg;
          setMidSideCut(true);
          setCinemaVisualizer(true);
          renderCinemaPaginatedSubtitle();
        }, delayMs);

        src.onended = () => {
          scheduledEntries.delete(id);
          try {
            segGain.disconnect();
          } catch (_) {}
          if (entry.aborted) return;
          playedIds.add(id);
          scheduledSegments.delete(id);
          const stillPlaying = [...scheduledEntries.values()].find((e) => e.started && !e.aborted);
          if (stillPlaying) {
            activeCinemaSeg = stillPlaying.seg;
            renderCinemaPaginatedSubtitle();
          } else {
            activeCinemaSeg = null;
            setMidSideCut(false);
            setCinemaVisualizer(false);
            const ov = $("cinemaSubOverlay");
            if (ov) ov.hidden = true;
            ghostShadow?.getElementById("cg-fs-sub")?.classList.remove("visible");
            lastCinemaSubKey = "hidden";
          }
        };
      }
    }
  }

  function syncCinemaPlaybackRateAndDrift(rescheduleFuture = false) {
    const video = $("cinemaVideo");
    if (!video || !audioCtx || !currentSession || !cinemaDubEnabled) return;
    const baseRate = normalizePlaybackRate(video.playbackRate);
    const rateEl = ghostShadow?.getElementById("cg-rate");
    if (rateEl) rateEl.textContent = `${baseRate.toFixed(2).replace(/\.00$/, ".0")}x`;

    const nowCtx = audioCtx.currentTime;
    const curTrueT = getTruePlayhead(video);

    for (const [id, entry] of [...scheduledEntries.entries()]) {
      if (entry.aborted) continue;
      if (!entry.started) {
        if (rescheduleFuture) {
          entry.aborted = true;
          if (entry.startTimer) clearTimeout(entry.startTimer);
          try {
            entry.node.stop(0);
            entry.node.disconnect();
            entry.segGain?.disconnect();
          } catch (_) {}
          scheduledEntries.delete(id);
        }
        continue;
      }

      const curNodeRate = entry.node.playbackRate.value || baseRate;
      entry.currentRate = curNodeRate;
      const upd = advanceEntryPlaybackState(entry, nowCtx, curTrueT, baseRate, rescheduleFuture);
      if (rescheduleFuture || Math.abs(upd.nextRate - curNodeRate) >= 0.004) {
        entry.node.playbackRate.value = upd.nextRate;
      }
    }

    if (rescheduleFuture && !video.paused) {
      pumpCinemaSchedule();
    }
  }

  async function syncServerClock(seeked = false, explicitPts = null) {
    const video = $("cinemaVideo");
    if (!video || !currentSession) return;
    const pts = explicitPts !== null ? explicitPts : getTruePlayhead(video);
    try {
      const resp = await fetch("/api/cinema/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          playhead_s: pts,
          paused: video.paused,
          playback_rate: normalizePlaybackRate(video.playbackRate),
          seeked,
        }),
      });
      const data = await resp.json();
      if (data.ok && typeof data.buffered_ahead_s === "number") {
        $("cinemaAheadStat").textContent = `Đệm đọc trước: +${data.buffered_ahead_s.toFixed(1)}s`;
      }
    } catch (_) {}
  }

  function applyLoadedMedia(media) {
    currentSession = media;
    streamStartOffset = 0.0;
    cinemaHoldingGate = false;
    cinemaResumingFromGate = false;
    if (cinemaHoldTimer) clearTimeout(cinemaHoldTimer);
    flushDubNodes(true);
    cinemaReadinessFSM.reset();
    if (media.first_cue_pts_s != null) {
      cinemaReadinessFSM.setFirstKnownCuePts(media.first_cue_pts_s);
    }

    const emptyBox = $("cinemaEmptyState");
    const stageWrap = $("cinemaPlayerWrap");
    const seekWrap = $("cinemaSeekBarWrap");
    const video = $("cinemaVideo");
    if (emptyBox) emptyBox.hidden = true;
    if (stageWrap) stageWrap.hidden = false;
    if (seekWrap) seekWrap.hidden = !(media.duration_s > 0);

    $("cinemaTitle").textContent = media.title || "Cinema Zero-Delay";
    $("cinemaModePill").textContent = media.has_surround_center
      ? "🔊 5.1 Tách Kênh Center (Giữ 100% Nhạc Vòm)"
      : "🎧 Studio 48kHz + Mid-Side Vocal Cut (0.0s Delay)";

    ensureCinemaWebAudio(video);
    ensureCinemaGhostUI();

    // F05: Hydrate opening 0..7.5s segments returned directly in HTTP response OR arrived early via WS!
    const earlyForSession = [
      ...(earlySegmentsBySession.get(media.session_id) || []),
      ...(earlySegmentsBySession.get("__pending__") || []),
      ...(Array.isArray(media.initial_ready_segments) ? media.initial_ready_segments : []),
    ];
    earlySegmentsBySession.clear();
    const seenIds = new Set();
    for (const s of earlyForSession) {
      if (s && s.seg_id && !seenIds.has(s.seg_id)) {
        seenIds.add(s.seg_id);
        ingestScheduledDub(s);
      }
    }

    video.src = media.stream_url;
    video.load();
    video.play().catch(() => {});
  }

  async function openLocalPath(pathStr) {
    $("cinemaStatusMsg").textContent = "⏳ Đang quét luồng âm thanh trước +15s...";
    const resp = await fetch("/api/cinema/open-path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: pathStr }),
    });
    const data = await resp.json();
    if (data.ok && data.media) {
      $("cinemaStatusMsg").textContent = "🟢 Đã đồng bộ 0.0s delay!";
      applyLoadedMedia(data.media);
    } else {
      $("cinemaStatusMsg").textContent = data.error || "Không mở được file phim.";
    }
  }

  async function uploadCinemaFile(file) {
    $("cinemaStatusMsg").textContent = `⏳ Đang nạp "${file.name}" & đọc trước +15s...`;
    const form = new FormData();
    form.append("file", file);
    const resp = await fetch("/api/cinema/upload", { method: "POST", body: form });
    const data = await resp.json();
    if (data.ok && data.media) {
      $("cinemaStatusMsg").textContent = "🟢 Đã đồng bộ 0.0s delay!";
      applyLoadedMedia(data.media);
    } else {
      $("cinemaStatusMsg").textContent = data.error || "Không nạp được file video.";
    }
  }

  async function openCinemaUrl(urlStr) {
    if (!urlStr) return;
    $("cinemaStatusMsg").textContent = "⏳ Đang giải mã link video & đọc trước +15s...";
    const resp = await fetch("/api/cinema/open-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: urlStr }),
    });
    const data = await resp.json();
    if (data.ok && data.media) {
      $("cinemaStatusMsg").textContent = "🟢 Đã đồng bộ 0.0s delay!";
      applyLoadedMedia(data.media);
    } else {
      $("cinemaStatusMsg").textContent = data.error || "Không mở được link video.";
    }
  }

  async function attachAppStreamUrl(urlStr) {
    if (!urlStr) return;
    $("cinemaStatusMsg").textContent = "⏳ Đang kết nối đồng bộ sóng âm .m3u8 (±15ms) cho App rời...";
    const resp = await fetch("/api/app-stream/attach", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: urlStr, label: "Phim 4K / App HLS (.m3u8)" }),
    });
    const data = await resp.json();
    if (data.ok) {
      $("cinemaStatusMsg").textContent =
        "🟢 Đang khóa sóng âm ±15ms với App xem phim rời (hãy bật Bắt đầu lồng tiếng để nghe)!";
    } else {
      $("cinemaStatusMsg").textContent = data.error || "Không gắn được luồng .m3u8.";
    }
  }

  function initCinemaUI() {
    const dropZone = $("cinemaDropZone");
    const fileInput = $("cinemaFileInput");
    const btnPickFile = $("btnCinemaPickFile");
    const btnOpenUrl = $("btnCinemaOpenUrl");
    const btnSyncApp = $("btnCinemaSyncApp");
    const btnClose = $("btnCinemaClose");
    const urlInput = $("cinemaUrlInput");
    const video = $("cinemaVideo");

    if (!dropZone || !video) return;

    btnPickFile?.addEventListener("click", () => {
      if (isNative()) {
        window.webkit.messageHandlers.vibedub.postMessage({ cmd: "pick_cinema_file" });
      } else {
        fileInput?.click();
      }
    });

    fileInput?.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) uploadCinemaFile(f);
      e.target.value = "";
    });

    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
      const f = e.dataTransfer?.files?.[0];
      if (f) uploadCinemaFile(f);
    });

    btnOpenUrl?.addEventListener("click", () => openCinemaUrl(urlInput.value.trim()));
    urlInput?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") openCinemaUrl(urlInput.value.trim());
    });

    btnSyncApp?.addEventListener("click", () => attachAppStreamUrl(urlInput.value.trim()));

    btnClose?.addEventListener("click", async () => {
      video.pause();
      video.removeAttribute("src");
      video.load();
      currentSession = null;
      streamStartOffset = 0.0;
      cinemaHoldingGate = false;
      cinemaResumingFromGate = false;
      if (cinemaHoldTimer) clearTimeout(cinemaHoldTimer);
      flushDubNodes(true);
      $("cinemaPlayerWrap").hidden = true;
      if ($("cinemaSeekBarWrap")) $("cinemaSeekBarWrap").hidden = true;
      $("cinemaEmptyState").hidden = false;
      $("cinemaStatusMsg").textContent = "";
      await fetch("/api/cinema/stop", { method: "POST" });
    });

    const seekRange = $("cinemaSeekRange");
    seekRange?.addEventListener("input", () => {
      userDraggingSeek = true;
      if ($("cinemaTimeCur")) $("cinemaTimeCur").textContent = formatClock(Number(seekRange.value));
    });
    seekRange?.addEventListener("change", () => {
      userDraggingSeek = false;
      if (!currentSession) return;
      const targetS = Math.max(0, Number(seekRange.value) || 0);
      if (currentSession.needs_fmp4_remux || !currentSession.is_local_file) {
        streamStartOffset = targetS;
        flushDubNodes(true);
        syncServerClock(true, targetS);
        video.src = `${currentSession.stream_url}&start=${targetS.toFixed(2)}`;
        video.load();
        video.play().catch(() => {});
      } else {
        streamStartOffset = 0.0;
        video.currentTime = targetS;
      }
    });

    video.addEventListener("play", () => {
      if (audioCtx && audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
      ensureCinemaGhostUI();
      if (cinemaResumingFromGate) {
        cinemaResumingFromGate = false;
        syncServerClock(false);
        pumpCinemaSchedule();
        return;
      }
      if (cinemaDubEnabled && currentSession && !cinemaHoldingGate) {
        const curT = getTruePlayhead(video);
        const gate = cinemaReadinessFSM.onPlayRequest(curT, [...scheduledSegments.values()], performance.now());
        if (gate.shouldHold) {
          cinemaHoldingGate = true;
          video.pause();
          if ($("cinemaStatusMsg")) $("cinemaStatusMsg").textContent = "⏳ Đang chuẩn bị giọng Studio 48kHz (0/1)...";
          if (cinemaHoldTimer) clearTimeout(cinemaHoldTimer);
          cinemaHoldTimer = setTimeout(() => {
            if (cinemaHoldingGate) {
              cinemaHoldingGate = false;
              cinemaResumingFromGate = true;
              cinemaReadinessFSM.onSegmentDecoded([...scheduledSegments.values()], performance.now() + MAX_READINESS_HOLD_MS);
              if ($("cinemaStatusMsg")) $("cinemaStatusMsg").textContent = "🟢 Đã đồng bộ 0.0s delay!";
              video.play().catch(() => { cinemaResumingFromGate = false; });
            }
          }, Math.min(MAX_READINESS_HOLD_MS, 6000));
          syncServerClock(false);
          return;
        }
      }
      syncServerClock(false);
      pumpCinemaSchedule();
    });
    video.addEventListener("ratechange", () => {
      syncCinemaPlaybackRateAndDrift(true);
      syncServerClock(false);
    });
    video.addEventListener("pause", () => {
      if (cinemaHoldingGate) return;
      cinemaReadinessFSM.onPause();
      flushDubNodes(false);
      syncServerClock(false);
    });
    video.addEventListener("seeking", () => {
      const seekT = getTruePlayhead(video);
      const gate = cinemaReadinessFSM.onSeekRequest(seekT, [...scheduledSegments.values()], performance.now());
      // Keep decoded segments in memory for instant 0ms buffered rewind; just stop active playback nodes!
      flushDubNodes(false);
      playedIds.clear();
      syncServerClock(true);
      if (gate.shouldHold && !video.paused && cinemaDubEnabled) {
        cinemaHoldingGate = true;
        video.pause();
        if ($("cinemaStatusMsg")) $("cinemaStatusMsg").textContent = "⏳ Đang chuẩn bị giọng tại điểm tua...";
        if (cinemaHoldTimer) clearTimeout(cinemaHoldTimer);
        cinemaHoldTimer = setTimeout(() => {
          if (cinemaHoldingGate) {
            cinemaHoldingGate = false;
            cinemaResumingFromGate = true;
            cinemaReadinessFSM.onSegmentDecoded([...scheduledSegments.values()], performance.now() + MAX_READINESS_HOLD_MS);
            if ($("cinemaStatusMsg")) $("cinemaStatusMsg").textContent = "🟢 Đã đồng bộ 0.0s delay!";
            video.play().catch(() => { cinemaResumingFromGate = false; });
          }
        }, Math.min(MAX_READINESS_HOLD_MS, 5500));
      }
    });
    video.addEventListener("timeupdate", () => {
      pumpCinemaSchedule();
      syncCinemaPlaybackRateAndDrift(false);
      renderCinemaPaginatedSubtitle();
    });

    document.addEventListener("fullscreenchange", () => {
      cinemaPageCache.clear();
      lastCinemaSubKey = "";
      ensureCinemaGhostUI();
      renderCinemaPaginatedSubtitle();
    });

    setInterval(() => {
      if (currentSession) {
        syncServerClock(false);
      }
    }, 1200);
  }

  window.__vibedubCinema = {
    onScheduledDub: ingestScheduledDub,
    onFlush: (msg) => {
      if (msg.source_id !== "cinema_player") return;
      if (msg.reason === "pause") {
        flushDubNodes(false);
        return;
      }
      if (!cinemaReadinessFSM.shouldAcceptFlush(msg.play_epoch, msg.reason)) {
        return; // F04: Suppress duplicate/stale seek flush!
      }
      flushDubNodes(msg.reason !== "seek");
    },
    openLocalPath,
    setDubVolume: (v) => {
      cinemaDubVolume = Number(v || 1.0);
      if (dubGain) dubGain.gain.value = cinemaDubVolume;
      const slider = ghostShadow?.getElementById("cg-vol");
      const txt = ghostShadow?.getElementById("cg-vol-txt");
      if (slider) slider.value = String(cinemaDubVolume);
      if (txt) txt.textContent = `${Math.round(cinemaDubVolume * 100)}%`;
    },
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initCinemaUI, { once: true });
  } else {
    initCinemaUI();
  }
})();
