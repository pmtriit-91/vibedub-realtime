// extension/content_player_sync.js — In-Player Shadow DOM Ghost Interface, Strict Readiness Gate FSM, Weighted Subtitle Paginator & Sample-Accurate Handoff/Rate Sync (v5.0)

(() => {
  // ---------------------------------------------------------------------------
  // Pure Exportable Algorithms (Readiness Gate FSM, Subtitle Paginator, Multilingual Cue Stitcher & Audio Sync Math)
  // ---------------------------------------------------------------------------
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

  const INCOMPLETE_ENDINGS = new Set([
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "and", "or", "but", "nor", "so", "yet", "is", "are", "was", "were", "be",
    "been", "being", "am", "has", "have", "had", "do", "does", "did", "will",
    "would", "could", "should", "might", "may", "can", "must", "shall",
    "this", "that", "these", "those", "my", "your", "his", "her", "its", "our",
    "their", "some", "any", "no", "every", "each", "not", "very", "really",
    "just", "also", "more", "most", "less", "least", "too", "quite", "rather",
    "who", "whom", "whose", "which", "where", "when", "how", "what", "why",
    "if", "then", "than", "as", "whether",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "us", "them",
    "there", "here", "because", "since", "until", "till", "unless", "while",
    "though", "although", "even", "about", "above", "across", "after", "against",
    "along", "among", "around", "before", "behind", "below", "beneath", "beside",
    "between", "beyond", "down", "during", "except", "inside", "into", "like",
    "near", "off", "onto", "out", "outside", "over", "past", "through",
    "throughout", "toward", "towards", "under", "underneath", "up", "upon",
    "within", "without", "via", "per", "using", "called", "named",
    // Russian prepositions, conjunctions & pronouns (Cyrillic preserved - F13)
    "и", "но", "а", "или", "что", "чтобы", "как", "если", "когда",
    "в", "во", "на", "с", "со", "к", "ко", "по", "из", "у", "о", "об",
    "от", "до", "для", "за", "под", "над", "при", "без", "про", "через",
    "не", "ни", "я", "ты", "он", "она", "оно", "мы", "вы", "они",
  ]);

  const CJK_INCOMPLETE_TAILS = [
    "が", "を", "に", "へ", "と", "で", "から", "まで", "けど", "のに", "ので",
    "的", "和", "跟", "在", "把", "被", "因为", "所以", "但是", "如果",
  ];

  /**
   * 4-State Strict Readiness Gate FSM (fixes F03 & F04):
   * States: `IDLE` -> `INITIAL_BUFFERING` -> `PLAYING` <-> `SEEK_BUFFERING`
   * - Cold-Open fast-start: if first known upcoming cue is `>= 4.5s` ahead of `targetPts`, play immediately!
   * - Instant 0ms seek: if `readySegments` already covers `[targetPts .. targetPts + 2.5s]`, transition straight to `PLAYING`!
   * - `play_epoch` guard: rejects stale `flush_audio` messages so seeking never double-flushes fresh segments!
   */
  function createReadinessGateFSM(opts = {}) {
    const requiredSegments = Math.max(1, Number(opts.requiredSegments || 2));
    const coldOpenLeadS = Number(opts.coldOpenLeadS || COLD_OPEN_FAST_START_S);
    const maxHoldMs = Number(opts.maxHoldMs || MAX_READINESS_HOLD_MS);

    let state = "IDLE"; // IDLE | INITIAL_BUFFERING | PLAYING | SEEK_BUFFERING
    let targetPts = 0;
    let holdStartedMs = 0;
    let currentPlayEpoch = 0;
    let localSeekEpoch = 0;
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

    function evaluateReady(readySegs, nowMs) {
      if (state !== "INITIAL_BUFFERING" && state !== "SEEK_BUFFERING") {
        return { ready: state === "PLAYING", reason: state, progress: 1.0, readyCount: 0 };
      }
      if (isColdOpen(targetPts)) {
        state = "PLAYING";
        return { ready: true, reason: "cold_open_fast_start", progress: 1.0, readyCount: 0 };
      }
      const stats = countReadyAhead(readySegs, targetPts);
      const elapsed = Math.max(0, (nowMs || 0) - holdStartedMs);
      const minNeeded = state === "SEEK_BUFFERING" ? 1 : requiredSegments;

      if ((stats.count >= minNeeded && stats.hasImmediate) || stats.bufferedS >= 5.5) {
        state = "PLAYING";
        return { ready: true, reason: "buffer_ready", progress: 1.0, readyCount: stats.count };
      }
      if (elapsed >= maxHoldMs) {
        state = "PLAYING";
        return { ready: true, reason: "max_hold_timeout", progress: 1.0, readyCount: stats.count };
      }
      return {
        ready: false,
        reason: state,
        progress: Math.min(0.95, stats.count / Math.max(minNeeded, 1)),
        readyCount: stats.count,
      };
    }

    return {
      getState: () => state,
      getEpoch: () => currentPlayEpoch,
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
        if (stats.hasImmediate && (stats.count >= 1 || stats.bufferedS >= 3.0)) {
          state = "PLAYING";
          return { shouldHold: false, state, reason: "already_buffered" };
        }
        state = "INITIAL_BUFFERING";
        holdStartedMs = nowMs;
        return { shouldHold: true, state, reason: "waiting_initial_buffer" };
      },
      onSeekRequest: (newPts, readySegs, nowMs = 0) => {
        targetPts = Math.max(0, Number(newPts) || 0);
        localSeekEpoch += 1;
        const stats = countReadyAhead(readySegs, targetPts);
        if (stats.hasImmediate || isColdOpen(targetPts)) {
          state = "PLAYING";
          return { shouldHold: false, state, instantSeek: true, localSeekEpoch };
        }
        state = "SEEK_BUFFERING";
        holdStartedMs = nowMs;
        return { shouldHold: true, state, instantSeek: false, localSeekEpoch };
      },
      onSegmentDecoded: (readySegs, nowMs = 0) => evaluateReady(readySegs, nowMs),
      onServerEpoch: (serverEpoch) => {
        const ep = Number(serverEpoch || 0);
        if (ep > currentPlayEpoch) currentPlayEpoch = ep;
      },
      shouldAcceptFlush: (flushEpoch, flushReason) => {
        const ep = Number(flushEpoch || 0);
        if (flushReason === "seek" && ep > 0 && ep <= currentPlayEpoch) {
          return false; // F04: Suppress duplicate/stale seek flush!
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
      // Hold N+1 cleanly until N finishes (+20ms breath) and apply gentle micro-catchup (<= +12%)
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
    // Overrun exceeds 1.2s grace -> smoothly fade out previous node right before ideal start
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
        // Unspaced CJK long line fallback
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
            if (wordCnt >= 4 && cand.length >= minC) {
              weakCommaEnd = end;
            }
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
    const words = norm.split(/\s+/).length;
    return Math.max(MIN_SUBTITLE_PAGE_WEIGHT, norm.length + words * 4);
  }

  function selectWeightedPageIndex(weights, ratio) {
    if (!Array.isArray(weights) || weights.length <= 1) return 0;
    const clampedRatio = Math.max(0, Math.min(1, Number(ratio) || 0));
    const total = weights.reduce((s, w) => s + Math.max(MIN_SUBTITLE_PAGE_WEIGHT, Number(w) || 1), 0);
    const target = Math.min(total - Number.EPSILON, clampedRatio * total);
    let cursor = 0;
    for (let i = 0; i < weights.length; i++) {
      cursor += Math.max(MIN_SUBTITLE_PAGE_WEIGHT, Number(weights[i]) || 1);
      if (target < cursor) return i;
    }
    return weights.length - 1;
  }

  const INNER_MONOLOGUE_CLIENT_RE = /[\(（]\s*(?:心の声|内心|独白|モノローグ|inner\s*thought|thinking)\s*[:：]\s*([^\)）]+)\s*[\)）]/gi;

  function cleanCaptionClient(raw) {
    let txt = String(raw || "")
      .replace(/&nbsp;/g, " ")
      .replace(/&amp;/g, "&")
      .replace(/<[^>]+>|\{\\[^}]+\}/g, "");
    // F13: Preserve inner monologue `(心の声：...)` instead of deleting it!
    txt = txt.replace(INNER_MONOLOGUE_CLIENT_RE, (_, inner) => ` ${String(inner || "").trim()} `);
    const cleaned = txt
      .replace(/\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|[♪♫🎵🎶♯♭]+/g, "")
      .replace(/\s+/g, " ")
      .trim();
    if (!/[\p{L}\p{N}]/u.test(cleaned)) return "";
    return cleaned;
  }

  function deduplicateAutoCaptionsClient(cues) {
    if (!Array.isArray(cues) || cues.length <= 1) return cues || [];
    const work = cues.map((c) => ({ ...c, text: String(c.text || "").trim() })).filter((c) => c.text);
    const deduped = [];
    for (let i = 0; i < work.length; i++) {
      const curr = work[i];
      if (i + 1 < work.length) {
        const nxt = work[i + 1];
        const cClean = curr.text.replace(/[^\p{L}\p{N}]/gu, "").toLowerCase();
        const nClean = nxt.text.replace(/[^\p{L}\p{N}]/gu, "").toLowerCase();
        if (cClean && nClean) {
          if (cClean === nClean && Math.abs(nxt.pts_start - curr.pts_end) < 1.5) {
            nxt.pts_start = Math.min(curr.pts_start, nxt.pts_start);
            nxt.pts_end = Math.max(curr.pts_end, nxt.pts_end);
            continue;
          }
          if (nClean.startsWith(cClean) && nxt.pts_start - curr.pts_start < 6.0) {
            nxt.pts_start = Math.min(curr.pts_start, nxt.pts_start);
            continue;
          }
        }
      }
      deduped.push(curr);
    }
    return deduped;
  }

  function getLastNormalizedWordClient(text) {
    const last = String(text || "").trim().split(/\s+/).pop() || "";
    // Preserve Cyrillic (`\u0400-\u04ff`) alongside Latin letters (F13)
    return last.toLowerCase().replace(/[^a-z\u0400-\u04ff']/g, "");
  }

  function endsWithIncompleteCjkClient(text) {
    const t = String(text || "").trim();
    if (!t || !/[\u3040-\u30ff\u4e00-\u9fff]$/.test(t)) return false;
    return CJK_INCOMPLETE_TAILS.some((tail) => t.endsWith(tail));
  }

  function stitchSubtitleCuesClient(cues) {
    const ordered = deduplicateAutoCaptionsClient(
      [...(cues || [])].sort((a, b) => a.pts_start - b.pts_start)
    );
    if (ordered.length === 0) return [];

    const stitched = [];
    let group = [];

    const flush = () => {
      if (!group.length) return;
      const combined = group
        .map((g, i) => {
          if (i === 0) return g.text;
          const prev = group[i - 1].text;
          const sep = /[\u3040-\u30ff\u4e00-\u9fff]$/.test(prev) ? "" : " ";
          return `${sep}${g.text}`;
        })
        .join("")
        .replace(/\s+/g, " ")
        .trim();
      if (combined) {
        stitched.push({
          pts_start: Number(group[0].pts_start.toFixed(3)),
          pts_end: Number(Math.max(...group.map((g) => g.pts_end)).toFixed(3)),
          text: combined,
          lang: group[0].lang || "auto",
        });
      }
      group = [];
    };

    for (let i = 0; i < ordered.length; i++) {
      const cue = ordered[i];
      if (!cue.text) continue;
      if (group.length > 0) {
        const gap = cue.pts_start - group[group.length - 1].pts_end;
        const acc = group.map((g) => g.text).join(" ").trim();
        const speakerDash = /^[-—–「『]/.test(cue.text);
        if (speakerDash) {
          flush();
        } else if (gap > 0.85) {
          const term = /[.!?。！？…]["'”’）」』]*$/.test(acc);
          const weakComma = /[,，、]["'”’]*$/.test(acc);
          const inc = INCOMPLETE_ENDINGS.has(getLastNormalizedWordClient(acc)) || endsWithIncompleteCjkClient(acc);
          if (term || (!weakComma && !inc && gap >= 1.5) || gap >= 3.0) {
            flush();
          }
        }
      }

      group.push(cue);
      const acc = group.map((g) => g.text).join(" ").trim();
      const dur = Math.max(...group.map((g) => g.pts_end)) - group[0].pts_start;
      const term = /[.!?。！？…]["'”’）」』]*$/.test(cue.text);
      const weakComma = /[,，、]["'”’]*$/.test(cue.text);
      const inc = INCOMPLETE_ENDINGS.has(getLastNormalizedWordClient(cue.text)) || endsWithIncompleteCjkClient(cue.text);

      if (term) {
        flush();
      } else if ((acc.length > 160 || dur > 11.0) && !weakComma && !inc) {
        flush();
      } else if (acc.length > 350 || dur > 20.0) {
        flush();
      }
    }
    flush();

    // Merge <5-word unpunctuated orphan fragments within 1.5s
    if (stitched.length <= 1) return stitched;
    const merged = [];
    for (let i = 0; i < stitched.length; i++) {
      const cur = stitched[i];
      const isCjk = /[\u3040-\u30ff\u4e00-\u9fff]/.test(cur.text);
      const hasTerm = /[.!?。！？…]["'”’）」』]*$/.test(cur.text);
      const wordCnt = cur.text.split(/\s+/).length;
      const isOrphan = !hasTerm && !/^[-—–「『]/.test(cur.text) && (isCjk ? cur.text.length < 4 : wordCnt < 5);

      if (merged.length > 0 && isOrphan && cur.pts_start - merged[merged.length - 1].pts_end < 1.5) {
        const prev = merged[merged.length - 1];
        const sep = /[\u3040-\u30ff\u4e00-\u9fff]$/.test(prev.text) || /^[\u3040-\u30ff\u4e00-\u9fff]/.test(cur.text) ? "" : " ";
        prev.text = `${prev.text}${sep}${cur.text}`.replace(/\s+/g, " ").trim();
        prev.pts_end = Math.max(prev.pts_end, cur.pts_end);
        continue;
      }
      if (i + 1 < stitched.length && isOrphan && stitched[i + 1].pts_start - cur.pts_end < 1.5) {
        const nxt = stitched[i + 1];
        const sep = /[\u3040-\u30ff\u4e00-\u9fff]$/.test(cur.text) || /^[\u3040-\u30ff\u4e00-\u9fff]/.test(nxt.text) ? "" : " ";
        nxt.text = `${cur.text}${sep}${nxt.text}`.replace(/\s+/g, " ").trim();
        nxt.pts_start = Math.min(cur.pts_start, nxt.pts_start);
        continue;
      }
      merged.push({ ...cur });
    }
    return merged;
  }

  /**
   * Resolve a stable canonical media URL that NEVER degrades into an ephemeral MediaSource `blob:` UUID
   * (prevents Play/Resume state wipes and keeps backend SQLite `vod_segments` `media_key` intact!).
   */
  function resolveCanonicalMediaUrl(videoSrc, activeMediaUrl, pageHref) {
    const isEphemeral = (u) => {
      const s = String(u || "").trim().toLowerCase();
      return !s || s.startsWith("blob:") || s.startsWith("mediasource:") || s.startsWith("data:");
    };
    const extractYtWatchUrl = (u) => {
      const raw = String(u || "").trim();
      if (!raw) return "";
      try {
        if (typeof URL !== "undefined") {
          const parsed = new URL(raw);
          const host = (parsed.hostname || "").toLowerCase();
          if (host.includes("youtube.com") || host.includes("youtube-nocookie.com")) {
            const v = parsed.searchParams.get("v") || "";
            if (/^[A-Za-z0-9_-]{11}$/.test(v)) return `https://www.youtube.com/watch?v=${v}`;
            const m = (parsed.pathname || "").match(/\/(?:shorts|embed|live|v)\/([A-Za-z0-9_-]{11})/);
            if (m) return `https://www.youtube.com/watch?v=${m[1]}`;
          }
          if (host.includes("youtu.be")) {
            const seg = (parsed.pathname || "").replace(/^\/+/, "").split("/")[0];
            if (/^[A-Za-z0-9_-]{11}$/.test(seg)) return `https://www.youtube.com/watch?v=${seg}`;
          }
          return "";
        }
      } catch (_) {}
      if (/youtube(?:-nocookie)?\.com/i.test(raw)) {
        const mv = raw.match(/[?&]v=([A-Za-z0-9_-]{11})(?:[&#]|$)/);
        if (mv) return `https://www.youtube.com/watch?v=${mv[1]}`;
        const mp = raw.match(/\/(?:shorts|embed|live|v)\/([A-Za-z0-9_-]{11})(?:[/?#]|$)/);
        if (mp) return `https://www.youtube.com/watch?v=${mp[1]}`;
      }
      if (/youtu\.be\//i.test(raw)) {
        const mb = raw.match(/youtu\.be\/([A-Za-z0-9_-]{11})(?:[/?#]|$)/i);
        if (mb) return `https://www.youtube.com/watch?v=${mb[1]}`;
      }
      return "";
    };

    const ytFromActive = extractYtWatchUrl(activeMediaUrl);
    if (ytFromActive) return ytFromActive;
    const ytFromPage = extractYtWatchUrl(pageHref);
    if (ytFromPage) return ytFromPage;
    if (!isEphemeral(activeMediaUrl)) return String(activeMediaUrl).trim();
    if (!isEphemeral(videoSrc)) return String(videoSrc).trim();
    if (!isEphemeral(pageHref)) return String(pageHref).trim();
    return String(pageHref || videoSrc || activeMediaUrl || "").trim();
  }

  globalThis.__vibedubSyncExports = {
    AUDIO_HANDOFF_GRACE_MS,
    INCOMPLETE_ENDINGS,
    createReadinessGateFSM,
    normalizePlaybackRate,
    computeHandoffSchedule,
    computeDriftMicroAdjustRate,
    advanceEntryPlaybackState,
    paginateSubtitleText,
    calculateSubtitlePageWeight,
    selectWeightedPageIndex,
    cleanCaptionClient,
    getLastNormalizedWordClient,
    deduplicateAutoCaptionsClient,
    stitchSubtitleCuesClient,
    resolveCanonicalMediaUrl,
  };

  if (typeof window === "undefined" || typeof document === "undefined") {
    return;
  }

  if (window.__vibedubContentSyncInstalled) return;
  window.__vibedubContentSyncInstalled = true;

  const MSG_NS = "__VIBEDUB_PAGE_HOOK__";
  const CTRL_NS = "__VIBEDUB_PAGE_CTRL__";

  let settings = {
    enabled: true,
    sourceLang: "auto",
    vocalCut: true,
    showWebSub: true,
    subMode: "bilingual",
    dubVolume: 1.0,
  };
  let port = null;
  let activeVideo = null;
  let currentMediaUrl = "";
  let hasSubTrack = false;
  let cachedSubCues = [];
  let sentCueCursor = -1;
  let lastSubUrl = "";
  let syncHoldTimer = null;
  let holdingForFirstCue = false;
  let resumingFromGate = false;
  let nativeViPassthrough = false;
  let adActive = false;
  let activeYoutubeIngestOk = false;
  let activeYoutubeIngestMediaKey = "";
  let ytSubFallbackTimer = null;
  const readinessFSM = createReadinessGateFSM({ requiredSegments: 2, coldOpenLeadS: 4.5, maxHoldMs: MAX_READINESS_HOLD_MS });

  // WebAudio graph state
  let audioCtx = null;
  let midCutFilter1 = null;
  let midCutFilter2 = null;
  let midVocalGain = null;
  let dubMasterGain = null;
  const webAudioHookedVideos = new WeakSet();
  let useElementDuckFallback = false;
  let baseVideoVolume = 1.0;

  // Scheduled dubbed segments & active sources
  const readySegments = new Map(); // seg_id -> seg
  const playedSegIds = new Set();
  const scheduledEntries = new Map(); // seg_id -> { seg, node, segGain, startTimer, startAtCtxTime, endAtCtxTime, started, aborted }
  let activePresentingSeg = null;
  const subtitlePageCache = new Map();
  let lastSubtitleRenderKey = "";

  // ---------------------------------------------------------------------------
  // Shadow DOM Ghost Interface (Template + Constructed Stylesheet + Reparent-Safe)
  // ---------------------------------------------------------------------------
  const GHOST_CSS = `
    :host {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      z-index: 2147483645;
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
    .vd-hover-pill {
      position: absolute;
      top: 14px;
      right: 16px;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 11px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.14);
      background: rgba(15, 18, 25, 0.82);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      color: #e2e8f0;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      pointer-events: auto;
      opacity: 0;
      transform: translateY(-2px);
      transition: opacity 180ms ease, transform 180ms ease, border-color 180ms ease;
    }
    .vd-hover-pill.visible,
    .vd-hover-pill:hover,
    .vd-hover-pill.popover-open {
      opacity: 0.96;
      transform: translateY(0);
    }
    .vd-hover-pill.dub-on {
      border-color: rgba(16, 185, 129, 0.55);
      color: #ecfdf5;
    }
    .vd-hover-pill.yt-hidden {
      display: none;
    }
    .vd-toast-badge {
      position: absolute;
      top: 14px;
      left: 16px;
      padding: 5px 11px;
      border-radius: 999px;
      background: rgba(13, 16, 23, 0.86);
      border: 1px solid rgba(52, 211, 153, 0.44);
      color: #ecfdf5;
      font-size: 12px;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      opacity: 0;
      transition: opacity 180ms ease;
    }
    .vd-toast-badge.visible { opacity: 0.94; }

    #vd-popover {
      position: absolute;
      right: 14px;
      bottom: 58px;
      width: 288px;
      background: rgba(16, 18, 24, 0.92);
      backdrop-filter: blur(22px);
      -webkit-backdrop-filter: blur(22px);
      border: 1px solid rgba(255, 255, 255, 0.10);
      border-radius: 14px;
      box-shadow: 0 18px 48px rgba(0, 0, 0, 0.72);
      padding: 15px 16px;
      color: #f3f4f6;
      box-sizing: border-box;
      display: none;
      pointer-events: auto;
    }
    #vd-popover.open { display: block; }
    #vd-popover.top-anchored {
      bottom: auto;
      top: 48px;
    }
    .vd-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding-bottom: 10px;
      margin-bottom: 12px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    .vd-brand {
      display: flex;
      align-items: center;
      gap: 7px;
      font-size: 13px;
      font-weight: 700;
      color: #f8fafc;
      letter-spacing: 0.01em;
    }
    .vd-ver {
      font-size: 10px;
      padding: 1px 6px;
      border-radius: 6px;
      background: rgba(99, 102, 241, 0.2);
      color: #a5b4fc;
    }
    .vd-status {
      font-size: 10px;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 999px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    .vd-status.ready { background: rgba(99, 102, 241, 0.18); color: #a5b4fc; }
    .vd-status.active { background: rgba(16, 185, 129, 0.18); color: #34d399; }
    .vd-status.offline { background: rgba(239, 68, 68, 0.18); color: #f87171; }
    .vd-status.paused { background: rgba(245, 158, 11, 0.18); color: #fbbf24; }

    .vd-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 12px;
    }
    .vd-row-left {
      display: flex;
      align-items: center;
      gap: 9px;
    }
    .vd-lbl {
      font-size: 12px;
      font-weight: 600;
      color: #e5e7eb;
    }
    .vd-switch {
      position: relative;
      display: inline-block;
      width: 36px;
      height: 20px;
      flex-shrink: 0;
    }
    .vd-switch input { opacity: 0; width: 0; height: 0; }
    .vd-slider {
      position: absolute;
      cursor: pointer;
      inset: 0;
      background: #3f3f46;
      transition: 0.18s;
      border-radius: 999px;
    }
    .vd-slider::before {
      position: absolute;
      content: "";
      height: 14px;
      width: 14px;
      left: 3px;
      bottom: 3px;
      background: #fff;
      transition: 0.18s;
      border-radius: 50%;
    }
    .vd-switch input:checked + .vd-slider { background: #10b981; }
    .vd-switch input:checked + .vd-slider::before { transform: translateX(16px); }

    .vd-visualizer {
      display: inline-flex;
      align-items: flex-end;
      gap: 2.5px;
      width: 16px;
      height: 13px;
    }
    .vd-bar {
      width: 3px;
      height: 3px;
      background: #10b981;
      border-radius: 1.5px;
      transition: height 120ms ease;
    }
    @keyframes vd-bounce {
      0%, 100% { height: 3px; }
      50% { height: 13px; }
    }
    .vd-visualizer.active .vd-bar:nth-child(1) { animation: vd-bounce 0.58s infinite 0.08s; }
    .vd-visualizer.active .vd-bar:nth-child(2) { animation: vd-bounce 0.58s infinite 0.26s; }
    .vd-visualizer.active .vd-bar:nth-child(3) { animation: vd-bounce 0.58s infinite 0.16s; }

    .vd-group {
      display: flex;
      flex-direction: column;
      margin-bottom: 11px;
    }
    .vd-group-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 5px;
      font-size: 11px;
      color: #9ca3af;
      font-weight: 600;
    }
    .vd-val {
      color: #34d399;
      font-variant-numeric: tabular-nums;
      font-weight: 700;
    }
    input[type="range"] {
      -webkit-appearance: none;
      appearance: none;
      width: 100%;
      height: 5px;
      border-radius: 3px;
      background: #3f3f46;
      outline: none;
    }
    input[type="range"]::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 14px;
      height: 14px;
      border-radius: 50%;
      background: #10b981;
      cursor: pointer;
    }
    select.vd-select {
      background: #1c1f28;
      border: 1px solid #3f3f46;
      border-radius: 8px;
      color: #f8fafc;
      padding: 6px 9px;
      font-size: 12px;
      outline: none;
      cursor: pointer;
    }
    .vd-cast-foot {
      margin-top: 8px;
      padding-top: 9px;
      border-top: 1px solid rgba(255, 255, 255, 0.08);
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 11px;
      color: #94a3b8;
    }
    .vd-cast-pill {
      color: #e2e8f0;
      font-weight: 600;
      max-width: 185px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    #vd-sub-overlay {
      position: absolute;
      bottom: 9%;
      left: 50%;
      transform: translateX(-50%);
      width: min(86%, 900px);
      text-align: center;
      pointer-events: none;
      box-sizing: border-box;
      opacity: 0;
      transition: opacity 120ms ease;
    }
    #vd-sub-overlay.visible { opacity: 1; }
    .vd-sub-box {
      display: inline-block;
      max-width: 100%;
      padding: 8px 16px;
      border-radius: 10px;
      background: rgba(8, 10, 15, 0.78);
      backdrop-filter: blur(6px);
      -webkit-backdrop-filter: blur(6px);
    }
    .vd-spk-chip {
      display: inline-block;
      padding: 1px 7px;
      margin-right: 6px;
      border-radius: 5px;
      font-size: 11px;
      font-weight: 700;
      color: #090d16;
      background: #38bdf8;
      vertical-align: middle;
    }
    .sub-en {
      margin: 0 0 4px 0;
      color: #cbd5e1;
      font-size: clamp(13px, 0.8rem + 0.35vw, 17px);
      line-height: 1.35;
      font-weight: 500;
      text-shadow: 0 1px 3px rgba(0, 0, 0, 0.92);
      overflow-wrap: break-word;
    }
    .sub-vi {
      margin: 0;
      color: #facc15;
      font-size: clamp(16px, 1.05rem + 0.55vw, 24px);
      line-height: 1.35;
      font-weight: 700;
      text-shadow: -1px -1px 0 #000, 1px -1px 0 #000, -1px 1px 0 #000, 1px 1px 0 #000, 0 2px 6px rgba(0, 0, 0, 0.95);
      overflow-wrap: break-word;
    }
  `;

  let sharedGhostSheet = null;
  if (typeof CSSStyleSheet !== "undefined" && "replaceSync" in CSSStyleSheet.prototype) {
    try {
      sharedGhostSheet = new CSSStyleSheet();
      sharedGhostSheet.replaceSync(GHOST_CSS);
    } catch (_) {
      sharedGhostSheet = null;
    }
  }

  const ghostTemplate = document.createElement("template");
  ghostTemplate.innerHTML = `
    <div id="vd-toast" class="vd-toast-badge">🟢 VibeDub Web 0.0s</div>
    <button type="button" id="vd-hover-btn" class="vd-hover-pill" title="Cấu hình Lồng Tiếng VibeDub 0.0s">
      <span>🎧 VibeDub</span>
      <span id="vd-pill-state">0.0s</span>
    </button>
    <div id="vd-popover" role="dialog" aria-label="Cấu hình VibeDub">
      <div class="vd-head">
        <div class="vd-brand">
          <span>🎧 VibeDub</span>
          <span class="vd-ver">v5.0</span>
        </div>
        <span id="vd-status-badge" class="vd-status ready">Ready</span>
      </div>
      <div class="vd-row">
        <div class="vd-row-left">
          <label class="vd-switch">
            <input type="checkbox" id="vd-chk-enabled" checked />
            <span class="vd-slider"></span>
          </label>
          <span class="vd-lbl">Bật Lồng Tiếng Việt</span>
        </div>
        <div id="vd-visualizer" class="vd-visualizer" aria-hidden="true">
          <div class="vd-bar"></div>
          <div class="vd-bar"></div>
          <div class="vd-bar"></div>
        </div>
      </div>
      <div class="vd-row">
        <div class="vd-row-left">
          <label class="vd-switch">
            <input type="checkbox" id="vd-chk-vocalcut" checked />
            <span class="vd-slider"></span>
          </label>
          <span class="vd-lbl">Lọc giọng gốc Mid-Side</span>
        </div>
      </div>
      <div class="vd-group">
        <div class="vd-group-head">
          <span>Âm lượng lồng tiếng</span>
          <span id="vd-vol-val" class="vd-val">100%</span>
        </div>
        <input type="range" id="vd-vol-slider" min="0" max="1.5" step="0.05" value="1.0" />
      </div>
      <div class="vd-group">
        <div class="vd-group-head">
          <span>Chế độ phụ đề trên video</span>
        </div>
        <select id="vd-sub-mode" class="vd-select">
          <option value="bilingual">Song ngữ (Gốc + Tiếng Việt)</option>
          <option value="vi">Chỉ phụ đề Tiếng Việt</option>
          <option value="off">Tắt phụ đề nổi</option>
        </select>
      </div>
      <div class="vd-cast-foot">
        <span id="vd-cast-info" class="vd-cast-pill">🎭 Tự động bám vai</span>
        <span id="vd-rate-info">1.0x</span>
      </div>
    </div>
    <div id="vd-sub-overlay">
      <div class="vd-sub-box">
        <p id="vd-sub-orig" class="sub-en" style="display:none;"></p>
        <p id="vd-sub-vi" class="sub-vi"><span id="vd-sub-spk" class="vd-spk-chip" style="display:none;"></span><span id="vd-sub-vi-txt"></span></p>
      </div>
    </div>
  `;

  let ghostHost = null;
  let ghostShadow = null;
  let ytControlBtn = null;
  let subtitleMeasureEl = null;
  let hoverHideTimer = null;

  function ensureGlobalYtButtonStyle() {
    const styleId = "vibedub-ytp-btn-style";
    if (document.getElementById(styleId)) return;
    const st = document.createElement("style");
    st.id = styleId;
    st.textContent = `
      .vibedub-dub-button {
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 46px !important;
        height: 100% !important;
        background: none !important;
        border: none !important;
        cursor: pointer !important;
        padding: 0 !important;
        color: #e5e7eb !important;
        vertical-align: top !important;
        transition: transform 0.18s ease, color 0.18s ease !important;
      }
      .vibedub-dub-button:hover {
        transform: scale(1.12) !important;
        color: #818cf8 !important;
      }
      .vibedub-dub-button.dubbing-on {
        color: #10b981 !important;
        filter: drop-shadow(0 0 5px rgba(16, 185, 129, 0.65)) !important;
      }
    `;
    (document.head || document.documentElement).appendChild(st);
  }

  function resolvePlayerContainer(video) {
    const fsEl = document.fullscreenElement;
    if (fsEl && fsEl instanceof HTMLElement && fsEl.tagName !== "VIDEO") {
      if (!video || fsEl.contains(video)) {
        return fsEl;
      }
    }
    const ytPlayer = video?.closest?.(".html5-video-player") || document.querySelector(".html5-video-player");
    if (ytPlayer instanceof HTMLElement) return ytPlayer;
    const parent = video?.parentElement;
    if (parent instanceof HTMLElement && parent.tagName !== "VIDEO") {
      const pos = window.getComputedStyle(parent).position;
      if (pos === "static") {
        parent.style.position = "relative";
      }
      return parent;
    }
    return document.body || document.documentElement;
  }

  function reparentPreservingState(targetParent, node) {
    if (!targetParent || !node || targetParent.tagName === "VIDEO" || node.parentNode === targetParent) return;
    if ("moveBefore" in Element.prototype && node.isConnected) {
      try {
        targetParent.moveBefore(node, null);
        return;
      } catch (_) {}
    }
    targetParent.insertBefore(node, null);
  }

  function syncTopLayerForRawVideoFullscreen(video) {
    if (!ghostHost) return;
    const isRawVideoFs = !!(
      document.fullscreenElement &&
      document.fullscreenElement.tagName === "VIDEO" &&
      (!video || document.fullscreenElement === video)
    );
    if (isRawVideoFs) {
      if (!ghostHost.hasAttribute("popover")) {
        ghostHost.setAttribute("popover", "manual");
      }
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

  function ensureGhostUI(video = activeVideo) {
    const container = resolvePlayerContainer(video);
    if (!container) return;

    if (!ghostHost) {
      ghostHost = document.createElement("div");
      ghostHost.id = "vibedub-ghost-host";
      ghostShadow = ghostHost.attachShadow({ mode: "open" });

      if (sharedGhostSheet && "adoptedStyleSheets" in ghostShadow) {
        ghostShadow.adoptedStyleSheets = [sharedGhostSheet];
      } else {
        const fallbackStyle = document.createElement("style");
        fallbackStyle.textContent = GHOST_CSS;
        ghostShadow.appendChild(fallbackStyle);
      }
      ghostShadow.appendChild(ghostTemplate.content.cloneNode(true));
      bindGhostUIEvents();
    }

    reparentPreservingState(container, ghostHost);
    syncTopLayerForRawVideoFullscreen(video);

    // Mount YouTube control bar button when on YouTube `.ytp-right-controls`
    const rightControls = container.querySelector?.(".ytp-right-controls") || document.querySelector(".ytp-right-controls");
    const hoverBtn = ghostShadow.getElementById("vd-hover-btn");
    const popover = ghostShadow.getElementById("vd-popover");

    if (rightControls instanceof HTMLElement) {
      ensureGlobalYtButtonStyle();
      hoverBtn?.classList.add("yt-hidden");
      popover?.classList.remove("top-anchored");
      if (!ytControlBtn || !rightControls.contains(ytControlBtn)) {
        ytControlBtn = rightControls.querySelector(".vibedub-dub-button");
        if (!ytControlBtn) {
          ytControlBtn = document.createElement("button");
          ytControlBtn.type = "button";
          ytControlBtn.className = "ytp-button vibedub-dub-button";
          ytControlBtn.title = "VibeDub Zero-Delay v5.0";
          ytControlBtn.innerHTML = `
            <svg viewBox="0 0 24 24" style="width:22px;height:22px;fill:none;stroke:currentColor;stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round;">
              <path d="M3 14c0-4.97 4.03-9 9-9s9 4.03 9 9"></path>
              <rect x="2" y="12" width="4" height="6" rx="1.5"></rect>
              <rect x="18" y="12" width="4" height="6" rx="1.5"></rect>
            </svg>
          `;
          ytControlBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            toggleGhostPopover();
          });
          const settingsBtn = rightControls.querySelector(".ytp-settings-button");
          if (settingsBtn) settingsBtn.before(ytControlBtn);
          else rightControls.appendChild(ytControlBtn);
        }
      }
      ytControlBtn.classList.toggle("dubbing-on", !!settings.enabled);
    } else {
      hoverBtn?.classList.remove("yt-hidden");
      popover?.classList.add("top-anchored");
      if (!container.__vibedubHoverBound) {
        container.__vibedubHoverBound = true;
        container.addEventListener("mousemove", revealHoverPillBriefly, { passive: true });
        container.addEventListener("mouseenter", revealHoverPillBriefly, { passive: true });
      }
    }

    syncGhostControlsWithSettings();
  }

  function revealHoverPillBriefly() {
    if (!ghostShadow) return;
    const hoverBtn = ghostShadow.getElementById("vd-hover-btn");
    if (!hoverBtn || hoverBtn.classList.contains("yt-hidden")) return;
    hoverBtn.classList.add("visible");
    if (hoverHideTimer) clearTimeout(hoverHideTimer);
    hoverHideTimer = setTimeout(() => {
      const pop = ghostShadow?.getElementById("vd-popover");
      if (!pop?.classList.contains("open")) {
        hoverBtn.classList.remove("visible");
      }
    }, 2600);
  }

  function toggleGhostPopover(forceOpen) {
    if (!ghostShadow) return;
    const pop = ghostShadow.getElementById("vd-popover");
    const hoverBtn = ghostShadow.getElementById("vd-hover-btn");
    if (!pop) return;
    const nextOpen = typeof forceOpen === "boolean" ? forceOpen : !pop.classList.contains("open");

    if (nextOpen && ytControlBtn && ghostHost) {
      const hostRect = ghostHost.getBoundingClientRect();
      const btnRect = ytControlBtn.getBoundingClientRect();
      if (hostRect.width > 0 && btnRect.width > 0) {
        pop.style.bottom = `${Math.max(48, Math.round(hostRect.bottom - btnRect.top + 10))}px`;
        pop.style.right = `${Math.max(10, Math.round(hostRect.right - btnRect.right))}px`;
      }
    }

    pop.classList.toggle("open", nextOpen);
    hoverBtn?.classList.toggle("popover-open", nextOpen);
  }

  function bindGhostUIEvents() {
    if (!ghostShadow) return;
    const hoverBtn = ghostShadow.getElementById("vd-hover-btn");
    const chkEnabled = ghostShadow.getElementById("vd-chk-enabled");
    const chkVocalCut = ghostShadow.getElementById("vd-chk-vocalcut");
    const volSlider = ghostShadow.getElementById("vd-vol-slider");
    const subModeSel = ghostShadow.getElementById("vd-sub-mode");
    const pop = ghostShadow.getElementById("vd-popover");

    hoverBtn?.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleGhostPopover();
    });

    pop?.addEventListener("click", (e) => e.stopPropagation());

    chkEnabled?.addEventListener("change", () => {
      applyLocalSettingsPatch({ enabled: chkEnabled.checked });
    });

    chkVocalCut?.addEventListener("change", () => {
      applyLocalSettingsPatch({ vocalCut: chkVocalCut.checked });
    });

    volSlider?.addEventListener("input", () => {
      const vol = Number(volSlider.value);
      const volVal = ghostShadow.getElementById("vd-vol-val");
      if (volVal) volVal.textContent = `${Math.round(vol * 100)}%`;
      if (dubMasterGain) dubMasterGain.gain.value = vol;
      applyLocalSettingsPatch({ dubVolume: vol });
    });

    subModeSel?.addEventListener("change", () => {
      const subMode = subModeSel.value;
      subtitlePageCache.clear();
      lastSubtitleRenderKey = "";
      applyLocalSettingsPatch({ subMode, showWebSub: subMode !== "off" });
      renderActiveSubtitles();
    });

    document.addEventListener("click", (e) => {
      if (!pop?.classList.contains("open")) return;
      const path = e.composedPath ? e.composedPath() : [];
      if (!path.includes(pop) && (!ytControlBtn || !path.includes(ytControlBtn)) && (!hoverBtn || !path.includes(hoverBtn))) {
        toggleGhostPopover(false);
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && pop?.classList.contains("open")) {
        toggleGhostPopover(false);
      }
    });
  }

  function syncGhostControlsWithSettings() {
    if (!ghostShadow) return;
    const chkEnabled = ghostShadow.getElementById("vd-chk-enabled");
    const chkVocalCut = ghostShadow.getElementById("vd-chk-vocalcut");
    const volSlider = ghostShadow.getElementById("vd-vol-slider");
    const volVal = ghostShadow.getElementById("vd-vol-val");
    const subModeSel = ghostShadow.getElementById("vd-sub-mode");
    const hoverBtn = ghostShadow.getElementById("vd-hover-btn");
    const pillState = ghostShadow.getElementById("vd-pill-state");

    const effSubMode = settings.showWebSub === false ? "off" : (settings.subMode || "bilingual");
    const effVol = Number.isFinite(Number(settings.dubVolume)) ? Number(settings.dubVolume) : 1.0;

    if (chkEnabled) chkEnabled.checked = settings.enabled !== false;
    if (chkVocalCut) chkVocalCut.checked = settings.vocalCut !== false;
    if (volSlider) volSlider.value = String(effVol);
    if (volVal) volVal.textContent = `${Math.round(effVol * 100)}%`;
    if (subModeSel) subModeSel.value = effSubMode;
    if (dubMasterGain) dubMasterGain.gain.value = effVol;

    hoverBtn?.classList.toggle("dub-on", settings.enabled !== false);
    if (pillState) pillState.textContent = settings.enabled !== false ? "0.0s" : "OFF";
    ytControlBtn?.classList.toggle("dubbing-on", settings.enabled !== false);
  }

  function applyLocalSettingsPatch(patch) {
    settings = { ...settings, ...patch };
    syncGhostControlsWithSettings();
    const p = connectBackgroundPort();
    if (p) {
      try {
        p.postMessage({ type: "content_set_settings", patch });
      } catch (_) {}
    }
    if (!settings.enabled) {
      stopAllDubPlayback(false);
      updateGhostStatus("paused", "Tạm tắt");
    } else if (activeVideo && !activeVideo.paused && isAudibleContentVideo(activeVideo)) {
      updateGhostStatus("active", "Active 0.0s");
      sendToBackend({ type: "hello", has_subtitles: hasSubTrack, paused: false, takeover: true });
      pumpSubtitleWindow(true);
      scheduleDueSegments();
    }
  }

  function updateGhostStatus(kind, label) {
    if (!ghostShadow) return;
    const badge = ghostShadow.getElementById("vd-status-badge");
    if (badge) {
      badge.className = `vd-status ${kind}`;
      badge.textContent = label;
    }
  }

  function setVisualizerActive(active) {
    if (!ghostShadow) return;
    const vis = ghostShadow.getElementById("vd-visualizer");
    vis?.classList.toggle("active", !!active);
  }

  function showBadge(text, autoHideMs = 3500) {
    if (!settings.enabled) return;
    ensureGhostUI(activeVideo);
    if (!ghostShadow) return;
    const toast = ghostShadow.getElementById("vd-toast");
    if (!toast) return;
    toast.textContent = text;
    toast.classList.add("visible");
    if (autoHideMs > 0) {
      setTimeout(() => {
        if (toast.textContent === text) toast.classList.remove("visible");
      }, autoHideMs);
    }
  }

  // ---------------------------------------------------------------------------
  // Layout-Aware Multi-Page Subtitle Renderer inside Shadow DOM
  // ---------------------------------------------------------------------------
  function getSubtitleLayoutSignature() {
    if (!ghostShadow) return "unmounted";
    const ov = ghostShadow.getElementById("vd-sub-overlay");
    const viEl = ghostShadow.getElementById("vd-sub-vi");
    const w = Math.round(ov?.getBoundingClientRect().width || 0);
    const fs = viEl ? window.getComputedStyle(viEl).fontSize : "0px";
    return `${w}:${fs}`;
  }

  function doesSubtitlePageFitDom(text, variant) {
    if (!ghostShadow) return text.length <= (variant === "vi" ? 72 : 88);
    const ov = ghostShadow.getElementById("vd-sub-overlay");
    const ovWidth = Math.round((ov?.getBoundingClientRect().width || 0) - 36);
    if (ovWidth <= 80) {
      return text.length <= (variant === "vi" ? 72 : 88);
    }
    if (!subtitleMeasureEl || !subtitleMeasureEl.isConnected) {
      subtitleMeasureEl = document.createElement("p");
      subtitleMeasureEl.setAttribute("aria-hidden", "true");
      subtitleMeasureEl.style.cssText =
        "position:absolute;visibility:hidden;pointer-events:none;left:0;top:0;max-height:none;overflow:visible;display:block;";
      ghostShadow.appendChild(subtitleMeasureEl);
    }
    subtitleMeasureEl.className = variant === "vi" ? "sub-vi" : "sub-en";
    subtitleMeasureEl.style.width = `${ovWidth}px`;
    subtitleMeasureEl.textContent = text;

    const st = window.getComputedStyle(subtitleMeasureEl);
    const fs = parseFloat(st.fontSize) || 18;
    const lh = parseFloat(st.lineHeight) || fs * 1.35;
    return subtitleMeasureEl.scrollHeight <= lh * 2 + 3;
  }

  function getSubtitleBundleForSeg(seg, subMode) {
    const sig = `${seg.seg_id}:${subMode}:${getSubtitleLayoutSignature()}`;
    const cached = subtitlePageCache.get(sig);
    if (cached) return cached;

    const viFull = String(seg.vi_text || "").replace(/\s+/g, " ").trim();
    const srcFull = String(seg.source_text || "").replace(/\s+/g, " ").trim();
    let viPages = paginateSubtitleText(viFull, "vi", doesSubtitlePageFitDom);
    let srcPages = subMode === "bilingual" ? paginateSubtitleText(srcFull, "en", doesSubtitlePageFitDom) : [];

    if (subMode === "bilingual") {
      const cnt = Math.max(viPages.length, srcPages.length, 1);
      while (viPages.length < cnt) viPages.push("");
      while (srcPages.length < cnt) srcPages.push("");
    }
    const weights = viPages.map((p, idx) => calculateSubtitlePageWeight(p || srcPages[idx] || ""));
    const bundle = { viPages, srcPages, weights: weights.length ? weights : [1] };
    if (subtitlePageCache.size > 120) subtitlePageCache.clear();
    subtitlePageCache.set(sig, bundle);
    return bundle;
  }

  function hideGhostSubtitles() {
    if (!ghostShadow) return;
    const ov = ghostShadow.getElementById("vd-sub-overlay");
    ov?.classList.remove("visible");
    lastSubtitleRenderKey = "hidden";
  }

  function renderActiveSubtitles() {
    if (!ghostShadow) return;
    const effMode = settings.showWebSub === false ? "off" : (settings.subMode || "bilingual");
    if (effMode === "off" || !activePresentingSeg || !settings.enabled) {
      hideGhostSubtitles();
      return;
    }

    const seg = activePresentingSeg;
    const curT = activeVideo ? activeVideo.currentTime : seg.pts_start;
    const dur = Math.max(0.15, (seg.pts_end || seg.pts_start + 1.5) - seg.pts_start);
    const ratio = Math.max(0, Math.min(1, (curT - seg.pts_start) / dur));
    const bundle = getSubtitleBundleForSeg(seg, effMode);
    const pageIdx = selectWeightedPageIndex(bundle.weights, ratio);

    const viTxt = bundle.viPages[pageIdx] || "";
    const origTxt = effMode === "bilingual" ? bundle.srcPages[pageIdx] || "" : "";
    const key = `${effMode}:${seg.seg_id}:${pageIdx}:${viTxt}:${origTxt}`;
    if (key === lastSubtitleRenderKey) return;
    lastSubtitleRenderKey = key;

    const ov = ghostShadow.getElementById("vd-sub-overlay");
    const origEl = ghostShadow.getElementById("vd-sub-orig");
    const spkEl = ghostShadow.getElementById("vd-sub-spk");
    const viTxtEl = ghostShadow.getElementById("vd-sub-vi-txt");
    const castEl = ghostShadow.getElementById("vd-cast-info");

    if (castEl && seg.speaker_name) {
      castEl.textContent = `🎭 ${seg.speaker_name}${seg.pronoun_pair ? " · " + seg.pronoun_pair : ""}`;
    }

    if (origEl) {
      if (effMode === "bilingual" && origTxt) {
        origEl.textContent = origTxt;
        origEl.style.display = "block";
      } else {
        origEl.style.display = "none";
      }
    }
    if (spkEl) {
      if (seg.speaker_name && pageIdx === 0) {
        spkEl.textContent = seg.speaker_name;
        spkEl.style.background = seg.speaker_color || "#38bdf8";
        spkEl.style.display = "inline-block";
      } else {
        spkEl.style.display = "none";
      }
    }
    if (viTxtEl) viTxtEl.textContent = viTxt;
    ov?.classList.add("visible");
  }

  // ---------------------------------------------------------------------------
  // Extension Background Bridge
  // ---------------------------------------------------------------------------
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
        syncGhostControlsWithSettings();
        if (!settings.enabled) {
          stopAllDubPlayback(false);
          setVocalCutActive(false);
          hideGhostSubtitles();
          updateGhostStatus("paused", "Tạm tắt");
        }
        return;
      }
      if (msg?.type === "backend_disconnected") {
        updateGhostStatus("offline", "Offline");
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
      const canonicalUrl = resolveCanonicalMediaUrl(
        activeVideo ? activeVideo.currentSrc : "",
        (payload && payload.media_url) || currentMediaUrl,
        location.href
      );
      p.postMessage({
        pageTitle: document.title || location.hostname,
        playhead_s: activeVideo ? Number(activeVideo.currentTime.toFixed(3)) : 0,
        playback_rate: activeVideo ? normalizePlaybackRate(activeVideo.playbackRate) : 1.0,
        paused: activeVideo ? activeVideo.paused && !holdingForFirstCue : false,
        ...payload,
        media_url: canonicalUrl || location.href,
      });
    } catch (_) {}
  }

  // ---------------------------------------------------------------------------
  // WebAudio Stereo Mid-Side Vocal Cut & Sample-Accurate Scheduler
  // ---------------------------------------------------------------------------
  function setupWebAudioForVideo(video) {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      audioCtx = new AC({ sampleRate: 48000 });
      dubMasterGain = audioCtx.createGain();
      dubMasterGain.gain.value = Number.isFinite(Number(settings.dubVolume)) ? Number(settings.dubVolume) : 1.0;
      dubMasterGain.connect(audioCtx.destination);
    }
    if (webAudioHookedVideos.has(video)) return;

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

      midVocalGain.connect(merger, 0, 0);
      sideSum.connect(merger, 0, 0);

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
      activeVideo.volume = applyCut ? Math.min(baseVideoVolume, 0.25) : baseVideoVolume;
    }
  }

  function stopAllDubPlayback(hardFlush = false) {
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
    activePresentingSeg = null;
    if (hardFlush) {
      readySegments.clear();
      playedSegIds.clear();
      subtitlePageCache.clear();
    }
    setVocalCutActive(false);
    setVisualizerActive(false);
    hideGhostSubtitles();
  }

  function parseTsClient(h, m, s, ms) {
    return (h ? Number(h) : 0) * 3600 + Number(m) * 60 + Number(s) + Number(ms) / 1000;
  }

  function parseVttOrSrtClient(rawText) {
    const textAll = String(rawText || "");
    const isAutoCaption = textAll.includes("<") && /<\d{2}:\d{2}:\d{2}/.test(textAll);
    const out = [];
    const blocks = textAll.trim().split(/\r?\n\r?\n+/);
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
      const bodyLines = lines.slice(tsIdx + 1);
      const pickedRaw = isAutoCaption && bodyLines.length > 1 ? bodyLines[bodyLines.length - 1] : bodyLines.join(" ");
      const txt = cleanCaptionClient(pickedRaw);
      if (txt && pe > ps + 0.05) {
        out.push({ pts_start: Number(ps.toFixed(3)), pts_end: Number(pe.toFixed(3)), text: txt });
      }
    }
    return stitchSubtitleCuesClient(out);
  }

  function parseJson3Client(rawJson) {
    try {
      const data = typeof rawJson === "string" ? JSON.parse(rawJson) : rawJson;
      const events = data?.events || [];
      const out = [];
      for (let i = 0; i < events.length; i++) {
        const ev = events[i];
        if (!Array.isArray(ev.segs)) continue;
        const txt = cleanCaptionClient(ev.segs.map((s) => s.utf8 || "").join(""));
        if (!txt) continue;
        const ps = Number(ev.tStartMs || 0) / 1000;
        let pe = ps + Number(ev.dDurationMs || 2000) / 1000;
        if (i + 1 < events.length && events[i + 1].tStartMs != null) {
          const nxt = Number(events[i + 1].tStartMs) / 1000;
          if (nxt > ps + 0.12) pe = Math.min(pe, nxt);
        }
        out.push({ pts_start: Number(ps.toFixed(3)), pts_end: Number(Math.max(pe, ps + 0.25).toFixed(3)), text: txt });
      }
      return stitchSubtitleCuesClient(out);
    } catch (_) {
      return [];
    }
  }

  function parseTimedtextXmlClient(rawXml) {
    try {
      const txt = String(rawXml || "").trim();
      if (!txt || typeof DOMParser === "undefined") return [];
      const head = txt.slice(0, 300).toLowerCase();
      if (head.includes("<!doctype html") || head.includes("<html") || head.includes("<title>sorry")) {
        return [];
      }
      const doc = new DOMParser().parseFromString(txt, "text/xml");
      const rootName = String(doc?.documentElement?.nodeName || "").toLowerCase();
      if (!["timedtext", "transcript", "tt"].includes(rootName)) return [];
      let nodes = Array.from(doc.getElementsByTagName("p"));
      if (nodes.length === 0) nodes = Array.from(doc.getElementsByTagName("text"));
      const out = [];
      for (const n of nodes) {
        const hasT = n.hasAttribute("t");
        const hasStart = n.hasAttribute("start");
        if (!hasT && !hasStart) continue;
        const cleaned = cleanCaptionClient(n.textContent || "");
        if (!cleaned) continue;
        const ps = hasT ? Number(n.getAttribute("t") || 0) / 1000 : Number(n.getAttribute("start") || 0);
        const dur = hasT ? Number(n.getAttribute("d") || 2000) / 1000 : Number(n.getAttribute("dur") || 2.0);
        out.push({
          pts_start: Number(ps.toFixed(3)),
          pts_end: Number(Math.max(ps + dur, ps + 0.25).toFixed(3)),
          text: cleaned,
        });
      }
      return stitchSubtitleCuesClient(out);
    } catch (_) {
      return [];
    }
  }

  function pumpSubtitleWindow(forceFromPlayhead = false) {
    if (!settings.enabled || !hasSubTrack || cachedSubCues.length === 0) return;
    if (activeYoutubeIngestOk || ytSubFallbackTimer) return;
    const curT = activeVideo ? activeVideo.currentTime || 0 : 0;
    if (forceFromPlayhead || sentCueCursor < curT - 0.5 || sentCueCursor > curT + 30.0) {
      sentCueCursor = Math.max(curT - 0.4, 0);
    }
    if (sentCueCursor >= curT + 12.0) return;
    const winStart = Math.max(sentCueCursor, curT - 0.4);
    const winEnd = curT + 22.0;
    const winCues = cachedSubCues.filter((c) => c.pts_end > winStart && c.pts_start <= winEnd).slice(0, 18);
    if (winCues.length > 0) {
      sentCueCursor = Math.max(winEnd, winCues[winCues.length - 1].pts_end);
      // Cues are already grammar-stitched across the full file, so send stitch: false to preserve exact boundaries
      sendToBackend({ type: "cues_window", cues: winCues, stitch: false });
    }
  }

  function base64ToArrayBuffer(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes.buffer;
  }

  async function handleBackendPayload(payload) {
    if (payload.type === "lease_ack") {
      readinessFSM.onServerEpoch(payload.play_epoch);
      ensureGhostUI(activeVideo);
      updateGhostStatus("active", payload.ready ? "Active 0.0s" : "Warming...");
      if (payload.badge) showBadge(payload.badge, 3000);
      return;
    }

    if (payload.type === "seek_ack") {
      readinessFSM.onServerEpoch(payload.play_epoch);
      return;
    }

    if (payload.type === "fetch_caption_url" && (payload.url || payload.media_key)) {
      window.postMessage(
        {
          ns: CTRL_NS,
          cmd: "fetch_caption_url",
          req_id: payload.req_id || "",
          url: payload.url || "",
          media_key: payload.media_key || "",
          source_lang: payload.source_lang || "auto",
        },
        "*"
      );
      return;
    }

    if (payload.type === "active_ingest_status") {
      if (ytSubFallbackTimer) {
        clearTimeout(ytSubFallbackTimer);
        ytSubFallbackTimer = null;
      }
      const ingestHandled = Boolean(
        payload.ok &&
          ((payload.total_cues || 0) > 0 || payload.native_vi_passthrough || payload.audio_fallback_dispatched)
      );
      if (ingestHandled) {
        activeYoutubeIngestOk = true;
        if (payload.media_key) activeYoutubeIngestMediaKey = String(payload.media_key);
      } else {
        activeYoutubeIngestOk = false;
        activeYoutubeIngestMediaKey = "";
        if (hasSubTrack && cachedSubCues.length > 0 && !nativeViPassthrough) {
          pumpSubtitleWindow(true);
        }
      }
      if (payload.native_vi_passthrough) {
        nativeViPassthrough = true;
        if (holdingForFirstCue && activeVideo) {
          holdingForFirstCue = false;
          if (syncHoldTimer) clearTimeout(syncHoldTimer);
          resumingFromGate = true;
          activeVideo.play().catch(() => { resumingFromGate = false; });
        }
        stopAllDubPlayback(false);
        setVocalCutActive(false);
        updateGhostStatus("active", "VN gốc");
        showBadge("🇻🇳 Video Tiếng Việt gốc — giữ nguyên âm thanh", 3200);
        return;
      }
      if (Number.isFinite(payload.first_cue_pts_s)) {
        readinessFSM.setFirstKnownCuePts(payload.first_cue_pts_s);
        if (holdingForFirstCue && activeVideo) {
          const check = readinessFSM.onSegmentDecoded([...readySegments.values()], performance.now());
          if (check.ready) {
            holdingForFirstCue = false;
            if (syncHoldTimer) clearTimeout(syncHoldTimer);
            resumingFromGate = true;
            showBadge("🟢 Cold-Open Fast-Start (0.0s)", 2600);
            activeVideo.play().catch(() => { resumingFromGate = false; });
          }
        }
      }
      return;
    }

    if (payload.type === "flush_audio") {
      if (!readinessFSM.shouldAcceptFlush(payload.play_epoch, payload.reason)) {
        return; // F04: Ignore stale/duplicate seek flush!
      }
      stopAllDubPlayback(payload.reason !== "seek");
      return;
    }

    if (payload.type === "scheduled_dub") {
      const isPassthrough = !!(payload.is_music_passthrough || payload.is_native_vi_passthrough);
      const rawAudioB64 = payload.audio_b64 || payload.wav_b64 || "";
      if (isPassthrough || !rawAudioB64) {
        const seg = { ...payload, audioBuf: null, isPassthrough: true };
        readySegments.set(seg.seg_id, seg);
        if (holdingForFirstCue && activeVideo) {
          const check = readinessFSM.onSegmentDecoded([...readySegments.values()], performance.now());
          if (check.ready) {
            holdingForFirstCue = false;
            if (syncHoldTimer) clearTimeout(syncHoldTimer);
            resumingFromGate = true;
            activeVideo.play().catch(() => { resumingFromGate = false; });
          }
        }
        scheduleDueSegments();
        return;
      }

      if (!audioCtx && activeVideo) setupWebAudioForVideo(activeVideo);
      if (!audioCtx) return;

      try {
        const audioDataBuf = base64ToArrayBuffer(rawAudioB64);
        const audioBuf = await audioCtx.decodeAudioData(audioDataBuf);
        const seg = { ...payload, audioBuf, isPassthrough: false };
        readySegments.set(seg.seg_id, seg);

        if (holdingForFirstCue && activeVideo) {
          const check = readinessFSM.onSegmentDecoded([...readySegments.values()], performance.now());
          if (check.ready) {
            holdingForFirstCue = false;
            if (syncHoldTimer) clearTimeout(syncHoldTimer);
            resumingFromGate = true;
            showBadge("🟢 VibeDub v5.0 Studio 0.0s", 2800);
            activeVideo.play().catch(() => { resumingFromGate = false; });
          } else {
            showBadge(`⏳ Đang chuẩn bị giọng Studio (${check.readyCount}/2)...`, 3000);
          }
        }

        scheduleDueSegments();
      } catch (_) {}
    }
  }

  function getLatestScheduledEndCtxTime() {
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

  function scheduleDueSegments() {
    if (!settings.enabled || !activeVideo || activeVideo.paused || !audioCtx) return;
    if (audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }

    const vTime = activeVideo.currentTime;
    const baseRate = normalizePlaybackRate(activeVideo.playbackRate);
    const rateInfo = ghostShadow?.getElementById("vd-rate-info");
    if (rateInfo) rateInfo.textContent = `${baseRate.toFixed(2).replace(/\.00$/, ".0")}x`;

    const sortedSegs = [...readySegments.entries()].sort((a, b) => a[1].pts_start - b[1].pts_start);

    for (const [segId, seg] of sortedSegs) {
      if (playedSegIds.has(segId) || scheduledEntries.has(segId)) continue;
      const deltaVideoS = seg.pts_start - vTime;
      if (deltaVideoS < -0.65) {
        playedSegIds.add(segId);
        readySegments.delete(segId);
        continue;
      }
      if (deltaVideoS <= 2.5) {
        if (seg.isPassthrough || !seg.audioBuf) {
          // OP/ED Music or Native Vietnamese passthrough: show subtitle ONLY, 0 vocal cut, keep original singer!
          const delayMs = Math.max(0, Math.round((Math.max(deltaVideoS, 0) / baseRate) * 1000));
          const durMs = Math.max(400, Math.round((((seg.pts_end || seg.pts_start + 2.0) - seg.pts_start) / baseRate) * 1000));
          const passEntry = { seg, node: null, segGain: null, startTimer: null, endAtCtxTime: audioCtx.currentTime, started: false, aborted: false };
          scheduledEntries.set(segId, passEntry);
          passEntry.startTimer = setTimeout(() => {
            if (passEntry.aborted || !activeVideo || activeVideo.paused || !settings.enabled) return;
            passEntry.started = true;
            playedSegIds.add(segId);
            activePresentingSeg = seg;
            setVocalCutActive(false);
            ensureGhostUI(activeVideo);
            renderActiveSubtitles();
            setTimeout(() => {
              scheduledEntries.delete(segId);
              readySegments.delete(segId);
              if (activePresentingSeg === seg) {
                activePresentingSeg = null;
                hideGhostSubtitles();
              }
            }, durMs);
          }, delayMs);
          continue;
        }
        const idealDelayWallS = Math.max(deltaVideoS / baseRate, 0);
        const idealStartCtxTime = audioCtx.currentTime + idealDelayWallS;
        const { latestEnd, latestEntry } = getLatestScheduledEndCtxTime();

        const handoff = computeHandoffSchedule(
          idealStartCtxTime,
          latestEnd,
          baseRate,
          seg.audioBuf.duration
        );

        if (handoff.fadePreviousAtCtxTime !== null && latestEntry?.segGain) {
          try {
            latestEntry.segGain.gain.setValueAtTime(1.0, handoff.fadePreviousAtCtxTime);
            latestEntry.segGain.gain.linearRampToValueAtTime(0.0, handoff.fadePreviousAtCtxTime + 0.035);
          } catch (_) {}
        }

        const srcNode = audioCtx.createBufferSource();
        srcNode.buffer = seg.audioBuf;
        srcNode.playbackRate.value = handoff.initialPlaybackRate;

        const segGain = audioCtx.createGain();
        segGain.gain.value = 1.0;
        srcNode.connect(segGain);
        segGain.connect(dubMasterGain);

        const wallDurS = seg.audioBuf.duration / handoff.initialPlaybackRate;
        const startAt = Math.max(audioCtx.currentTime, handoff.startAtCtxTime);
        const delayMs = Math.max(0, Math.round((startAt - audioCtx.currentTime) * 1000));

        const entry = {
          seg,
          node: srcNode,
          segGain,
          startTimer: null,
          startAtCtxTime: startAt,
          endAtCtxTime: startAt + wallDurS,
          bufDurationS: seg.audioBuf.duration,
          playedBufS: 0.0,
          lastRateCtxTime: startAt,
          currentRate: handoff.initialPlaybackRate,
          anchorVideoPts: seg.pts_start,
          playStartVideoTime: seg.pts_start,
          started: false,
          aborted: false,
        };
        scheduledEntries.set(segId, entry);
        srcNode.start(startAt);

        entry.startTimer = setTimeout(() => {
          if (entry.aborted || !activeVideo || activeVideo.paused || !settings.enabled) return;
          entry.started = true;
          entry.playStartVideoTime = activeVideo.currentTime;
          entry.anchorVideoPts =
            Math.abs(entry.playStartVideoTime - seg.pts_start) <= 1.35 ? seg.pts_start : entry.playStartVideoTime;
          entry.startAtCtxTime = audioCtx.currentTime;
          entry.lastRateCtxTime = audioCtx.currentTime;
          entry.playedBufS = 0.0;
          playedSegIds.add(segId);
          activePresentingSeg = seg;
          setVocalCutActive(true);
          setVisualizerActive(true);
          updateGhostStatus("active", "Active 0.0s");
          ensureGhostUI(activeVideo);
          renderActiveSubtitles();
        }, delayMs);

        srcNode.onended = () => {
          scheduledEntries.delete(segId);
          try {
            segGain.disconnect();
          } catch (_) {}
          if (entry.aborted) return;
          playedSegIds.add(segId);
          readySegments.delete(segId);
          const stillPlaying = [...scheduledEntries.values()].find((e) => e.started && !e.aborted);
          if (stillPlaying) {
            activePresentingSeg = stillPlaying.seg;
            renderActiveSubtitles();
          } else {
            activePresentingSeg = null;
            setVocalCutActive(false);
            setVisualizerActive(false);
            hideGhostSubtitles();
          }
        };
      }
    }
  }

  function applyMicroDriftAndRateSync(rescheduleFuture = false) {
    if (!activeVideo || !audioCtx || !settings.enabled) return;
    const baseRate = normalizePlaybackRate(activeVideo.playbackRate);
    const rateInfo = ghostShadow?.getElementById("vd-rate-info");
    if (rateInfo) rateInfo.textContent = `${baseRate.toFixed(2).replace(/\.00$/, ".0")}x`;

    const nowCtx = audioCtx.currentTime;
    const vTime = activeVideo.currentTime;

    for (const [segId, entry] of [...scheduledEntries.entries()]) {
      if (entry.aborted) continue;
      if (!entry.started) {
        if (rescheduleFuture) {
          // Cancel unstarted future node so scheduleDueSegments re-queues it at the new video.playbackRate
          entry.aborted = true;
          if (entry.startTimer) clearTimeout(entry.startTimer);
          try {
            entry.node.stop(0);
            entry.node.disconnect();
            entry.segGain?.disconnect();
          } catch (_) {}
          scheduledEntries.delete(segId);
        }
        continue;
      }

      const curNodeRate = entry.node.playbackRate.value || baseRate;
      entry.currentRate = curNodeRate;
      const upd = advanceEntryPlaybackState(entry, nowCtx, vTime, baseRate, rescheduleFuture);
      if (rescheduleFuture || Math.abs(upd.nextRate - curNodeRate) >= 0.004) {
        entry.node.playbackRate.value = upd.nextRate;
      }
    }

    if (rescheduleFuture && !activeVideo.paused) {
      scheduleDueSegments();
    }
  }

  function harvestDomTextTracks(video) {
    if (!video) return;
    // F01: Force disabled `<track>` elements into `"hidden"` mode (never `"showing"`) and also fetch `<track src>` directly!
    const trackEls = Array.from(video.querySelectorAll?.("track") || []);
    for (const trEl of trackEls) {
      const lang = (trEl.srclang || "").toLowerCase();
      if (lang.startsWith("vi")) continue;
      if (trEl.track && trEl.track.mode === "disabled") {
        try { trEl.track.mode = "hidden"; } catch (_) {}
      }
      if (!hasSubTrack && trEl.src) {
        fetch(trEl.src, { credentials: "include" })
          .then((r) => (r.ok ? r.text() : ""))
          .then((txt) => {
            if (!txt) return;
            const parsed = parseVttOrSrtClient(txt);
            if (parsed.length > 0 && !hasSubTrack) {
              hasSubTrack = true;
              cachedSubCues = parsed;
              readinessFSM.setFirstKnownCuePts(parsed[0].pts_start);
              sentCueCursor = -1;
              pumpSubtitleWindow(true);
            }
          })
          .catch(() => {});
      }
    }

    if (!video.textTracks || video.textTracks.length === 0) return;
    for (let i = 0; i < video.textTracks.length; i++) {
      const trk = video.textTracks[i];
      if ((trk.language || "").toLowerCase().startsWith("vi")) continue;
      if (trk.mode === "disabled") {
        try { trk.mode = "hidden"; } catch (_) {}
      }
      if (!trk.cues || trk.cues.length === 0) continue;
      const cues = [];
      for (let j = 0; j < trk.cues.length; j++) {
        const c = trk.cues[j];
        const cleaned = cleanCaptionClient(c.text);
        if (cleaned && c.endTime > c.startTime) {
          cues.push({
            pts_start: Number(c.startTime.toFixed(3)),
            pts_end: Number(c.endTime.toFixed(3)),
            text: cleaned,
            lang: trk.language || "auto",
          });
        }
      }
      if (cues.length > 0) {
        hasSubTrack = true;
        cachedSubCues = stitchSubtitleCuesClient(cues);
        if (cachedSubCues.length > 0) {
          readinessFSM.setFirstKnownCuePts(cachedSubCues[0].pts_start);
        }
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
      const nextUrl = resolveCanonicalMediaUrl(video.currentSrc, "", location.href);
      if (currentMediaUrl && nextUrl && nextUrl !== currentMediaUrl) {
        hasSubTrack = false;
        nativeViPassthrough = false;
        activeYoutubeIngestOk = false;
        activeYoutubeIngestMediaKey = "";
        lastSubUrl = "";
        if (ytSubFallbackTimer) {
          clearTimeout(ytSubFallbackTimer);
          ytSubFallbackTimer = null;
        }
        cachedSubCues = [];
        sentCueCursor = -1;
        readinessFSM.reset();
        stopAllDubPlayback(true);
      }
      activeVideo = video;
      if (nextUrl) currentMediaUrl = nextUrl;
      setupWebAudioForVideo(video);
      ensureGhostUI(video);
      harvestDomTextTracks(video);
    };

    video.addEventListener("play", () => {
      if (!isAudibleContentVideo(video) || adActive) return;
      if (resumingFromGate) {
        resumingFromGate = false;
        scheduleDueSegments();
        return;
      }
      activateThisVideo();
      if (!settings.enabled || nativeViPassthrough) return;
      updateGhostStatus("active", "Active 0.0s");
      sendToBackend({
        type: "hello",
        binary_audio: true,
        has_subtitles: hasSubTrack,
        paused: false,
        takeover: !document.hidden,
      });
      // F08 & F01: Ask page_hook to replay 0..25s pre-play MSE ring + probe active platform metadata
      window.postMessage({ ns: CTRL_NS, cmd: "flush_mse_ring" }, "*");
      window.postMessage(
        { ns: CTRL_NS, cmd: "probe_active_media", preferred_lang: settings.sourceLang || "auto" },
        "*"
      );
      pumpSubtitleWindow(false);

      // F03: 4-State Strict Readiness Gate FSM (replaces blind 1450ms timer; guarded against infinite re-pause!)
      if (!holdingForFirstCue && video.readyState >= 2 && video.duration > 5) {
        const gate = readinessFSM.onPlayRequest(video.currentTime, [...readySegments.values()], performance.now());
        if (gate.shouldHold) {
          holdingForFirstCue = true;
          video.pause();
          showBadge("⏳ Đang chuẩn bị giọng Studio 48kHz (0/2)...", MAX_READINESS_HOLD_MS + 400);
          if (syncHoldTimer) clearTimeout(syncHoldTimer);
          syncHoldTimer = setTimeout(() => {
            if (holdingForFirstCue) {
              holdingForFirstCue = false;
              resumingFromGate = true;
              readinessFSM.onSegmentDecoded([...readySegments.values()], performance.now() + MAX_READINESS_HOLD_MS);
              showBadge("🟢 VibeDub v5.0 Studio 0.0s", 2600);
              video.play().catch(() => { resumingFromGate = false; });
            }
          }, MAX_READINESS_HOLD_MS);
        } else {
          scheduleDueSegments();
        }
      } else {
        scheduleDueSegments();
      }
    });

    video.addEventListener("ratechange", () => {
      if (activeVideo !== video) return;
      applyMicroDriftAndRateSync(true);
      sendToBackend({
        type: "sync",
        has_subtitles: hasSubTrack,
        paused: video.paused && !holdingForFirstCue,
      });
    });

    video.addEventListener("volumechange", () => {
      if (activeVideo === video && (video.muted || video.volume === 0)) {
        stopAllDubPlayback(false);
        sendToBackend({ type: "pause", paused: true });
      } else if (!video.paused && isAudibleContentVideo(video) && settings.enabled) {
        activateThisVideo();
        sendToBackend({ type: "hello", binary_audio: true, has_subtitles: hasSubTrack, paused: false, takeover: !document.hidden });
        pumpSubtitleWindow(false);
      }
    });

    video.addEventListener("pause", () => {
      if (holdingForFirstCue) return;
      readinessFSM.onPause();
      stopAllDubPlayback(false);
      if (activeVideo === video) {
        updateGhostStatus("paused", "Paused");
        sendToBackend({ type: "pause", paused: true });
      }
    });

    video.addEventListener("seeking", () => {
      if (activeVideo !== video) return;
      if (nativeViPassthrough) return;
      const seekT = Number(video.currentTime.toFixed(3));
      const gate = readinessFSM.onSeekRequest(seekT, [...readySegments.values()], performance.now());
      // Keep already-ready segments in memory for instant 0ms rewind/buffered seeks!
      stopAllDubPlayback(false);
      playedSegIds.clear();
      sendToBackend({ type: "seek", playhead_s: seekT });
      pumpSubtitleWindow(true);
      if (gate.shouldHold && !video.paused && settings.enabled && !adActive) {
        holdingForFirstCue = true;
        video.pause();
        showBadge("⏳ Đang nạp lời thoại tại điểm tua...", MAX_READINESS_HOLD_MS);
        if (syncHoldTimer) clearTimeout(syncHoldTimer);
        syncHoldTimer = setTimeout(() => {
          if (holdingForFirstCue) {
            holdingForFirstCue = false;
            resumingFromGate = true;
            readinessFSM.onSegmentDecoded([...readySegments.values()], performance.now() + MAX_READINESS_HOLD_MS);
            video.play().catch(() => { resumingFromGate = false; });
          }
        }, Math.min(MAX_READINESS_HOLD_MS, 5500));
      } else {
        scheduleDueSegments();
      }
    });

    video.addEventListener("timeupdate", () => {
      if (activeVideo === video && !video.paused && isAudibleContentVideo(video)) {
        pumpSubtitleWindow(false);
        scheduleDueSegments();
        applyMicroDriftAndRateSync(false);
        renderActiveSubtitles();
      }
    });

    if (!video.paused && isAudibleContentVideo(video)) {
      activateThisVideo();
      sendToBackend({ type: "hello", binary_audio: true, has_subtitles: hasSubTrack, paused: false, takeover: !document.hidden });
      window.postMessage({ ns: CTRL_NS, cmd: "flush_mse_ring" }, "*");
      window.postMessage(
        { ns: CTRL_NS, cmd: "probe_active_media", preferred_lang: settings.sourceLang || "auto" },
        "*"
      );
      pumpSubtitleWindow(false);
    }
  }

  window.addEventListener("message", (evt) => {
    if (evt.source !== window || evt.data?.ns !== MSG_NS) return;
    if (!settings.enabled) return;

    const { eventType, detail } = evt.data;

    if (eventType === "ad_state") {
      adActive = !!detail?.is_ad;
      sendToBackend({ type: "ad_state", is_ad: adActive });
      if (adActive) {
        stopAllDubPlayback(false);
        setVocalCutActive(false);
        updateGhostStatus("paused", "Ad Guard");
      } else {
        updateGhostStatus("active", "Active 0.0s");
        scheduleDueSegments();
      }
      return;
    }

    if (eventType === "caption_url_result" && detail?.req_id) {
      sendToBackend({
        type: "caption_url_result",
        req_id: detail.req_id,
        ok: !!detail.ok,
        status: Number(detail.status || 0),
        url: detail.url || "",
        media_key: detail.media_key || "",
        caption_lang: detail.source_lang || "auto",
        source_lang: detail.source_lang || "auto",
        body: detail.body || "",
      });
      return;
    }

    if (eventType === "active_media_info" && detail?.media_url) {
      if (adActive) return;
      const canonUrl = resolveCanonicalMediaUrl("", detail.media_url, location.href);
      currentMediaUrl = canonUrl || detail.media_url;
      const prefLang = String(settings.sourceLang || "auto").toLowerCase().split("-")[0];
      if (detail.is_native_vi && (!prefLang || prefLang === "auto" || prefLang === "vi")) {
        nativeViPassthrough = true;
        activeYoutubeIngestOk = true;
        if (detail.media_key) activeYoutubeIngestMediaKey = String(detail.media_key);
        if (holdingForFirstCue && activeVideo) {
          holdingForFirstCue = false;
          if (syncHoldTimer) clearTimeout(syncHoldTimer);
          resumingFromGate = true;
          activeVideo.play().catch(() => { resumingFromGate = false; });
        }
        stopAllDubPlayback(false);
        setVocalCutActive(false);
        updateGhostStatus("active", "VN gốc");
        showBadge("🇻🇳 Video Tiếng Việt gốc — giữ nguyên âm thanh", 3200);
      }
      sendToBackend({
        type: "active_media_info",
        media_url: currentMediaUrl,
        media_key: detail.media_key || "",
        video_id: detail.video_id || "",
        title: detail.title || document.title || "",
        duration_s: detail.duration_s || 0,
        is_native_vi: !!detail.is_native_vi,
        caption_lang: detail.source_lang || "auto",
      });
      return;
    }

    if (eventType === "hls_manifest" && detail?.manifest) {
      if (adActive) return;
      sendToBackend({ type: "hls_manifest", base_url: detail.base_url || "", manifest: detail.manifest });
      return;
    }

    if (eventType === "subtitle_payload") {
      if (adActive) return;
      let parsed = [];
      if (detail.format === "vtt") {
        parsed = parseVttOrSrtClient(detail.raw);
      } else if (detail.format === "json3") {
        parsed = parseJson3Client(detail.raw);
      } else if (detail.format === "xml") {
        parsed = parseTimedtextXmlClient(detail.raw);
      } else if (detail.format === "cues" && Array.isArray(detail.cues)) {
        parsed = stitchSubtitleCuesClient(detail.cues);
      }
      const mk = String(detail.media_key || "");
      if (parsed.length > 0) {
        hasSubTrack = true;
        readinessFSM.setFirstKnownCuePts(parsed[0].pts_start);
        if (detail.url && detail.url !== lastSubUrl) {
          lastSubUrl = detail.url;
          cachedSubCues = parsed;
          sentCueCursor = -1;
        } else if (parsed.length >= cachedSubCues.length) {
          cachedSubCues = parsed;
        }
      }
      if (detail.relay_only) {
        return;
      }
      if (mk.startsWith("yt:") && detail.raw) {
        if (!activeYoutubeIngestOk || mk !== activeYoutubeIngestMediaKey) {
          sendToBackend({
            type: "subtitle_payload",
            format: detail.format,
            url: detail.url || "",
            raw: detail.raw,
            caption_lang: detail.lang || "auto",
            lang: detail.lang || "auto",
            source_lang: detail.lang || "auto",
            media_key: mk,
          });
          if (ytSubFallbackTimer) clearTimeout(ytSubFallbackTimer);
          ytSubFallbackTimer = setTimeout(() => {
            ytSubFallbackTimer = null;
            if (!activeYoutubeIngestOk && !nativeViPassthrough && hasSubTrack && cachedSubCues.length > 0) {
              pumpSubtitleWindow(false);
            }
          }, 6500);
        }
      } else if (parsed.length > 0) {
        pumpSubtitleWindow(false);
      }
      return;
    }

    if (eventType === "mse_audio_segment" && detail?.data_b64) {
      if (adActive || nativeViPassthrough) return;
      if (activeVideo && !isAudibleContentVideo(activeVideo)) return;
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

  function scanVideos() {
    const vids = Array.from(document.querySelectorAll("video"));
    if (vids.length === 0) return;
    requestAnimationFrame(() => {
      for (const v of vids) bindVideoElement(v);
      if (activeVideo) ensureGhostUI(activeVideo);
    });
  }

  const domObs = new MutationObserver(() => scanVideos());
  domObs.observe(document.documentElement, { childList: true, subtree: true });

  document.addEventListener("fullscreenchange", () => {
    subtitlePageCache.clear();
    lastSubtitleRenderKey = "";
    if (activeVideo) {
      ensureGhostUI(activeVideo);
      renderActiveSubtitles();
    }
  });

  document.addEventListener("yt-navigate-finish", () => {
    currentMediaUrl = "";
    lastSubUrl = "";
    hasSubTrack = false;
    nativeViPassthrough = false;
    activeYoutubeIngestOk = false;
    activeYoutubeIngestMediaKey = "";
    if (ytSubFallbackTimer) {
      clearTimeout(ytSubFallbackTimer);
      ytSubFallbackTimer = null;
    }
    cachedSubCues = [];
    sentCueCursor = -1;
    readinessFSM.reset();
    stopAllDubPlayback(true);
    setTimeout(scanVideos, 600);
  });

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
