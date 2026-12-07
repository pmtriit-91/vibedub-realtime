// extension/page_hook.js — MAIN World Non-Destructive MediaSource & Active Subtitle Interceptor (v5.0)
// Fixes F01 (Active YT/Bilibili/VK/HLS subtitle extraction without CC), F06 (Byte-exact ISO-BMFF moof & WebM Cluster
// splitter), F07 (Full TimeRanges diff for backward seeks), F08 (0..25s Pre-Play Ring Buffer), & Ad-Guard!

(() => {
  // -------------------------------------------------------------------------
  // Pure Testable Binary / MSE / HLS Helpers (also exported for Node.js tests)
  // -------------------------------------------------------------------------
  function readUint32BE(u8, off) {
    return (
      ((u8[off] << 24) >>> 0) |
      (u8[off + 1] << 16) |
      (u8[off + 2] << 8) |
      u8[off + 3]
    ) >>> 0;
  }

  function readFourCC(u8, off) {
    return String.fromCharCode(u8[off], u8[off + 1], u8[off + 2], u8[off + 3]);
  }

  /**
   * Byte-exact ISO-BMFF (fMP4) splitter (fixes F06!):
   * Walks top-level boxes (`ftyp`, `styp`, `moov`, `sidx`, `moof`, `mdat`, ...).
   * If a single appendBuffer contains BOTH `ftyp+moov` AND `moof+mdat` (common in HLS.js/Shaka/YouTube),
   * returns BOTH `initBytes` AND `mediaBytes` so the opening 0..10s of dialogue is NEVER swallowed!
   */
  function splitIsoBmffInitAndMedia(u8) {
    if (!u8 || u8.length < 8) {
      return { initBytes: null, mediaBytes: u8 || null };
    }
    let offset = 0;
    let initEnd = 0;
    let firstMediaOffset = -1;
    let sawInitBox = false;
    let sawMediaBox = false;
    let boxesParsed = 0;

    while (offset + 8 <= u8.length) {
      let size = readUint32BE(u8, offset);
      const fourcc = readFourCC(u8, offset + 4);
      let hdrLen = 8;

      if (size === 1) {
        if (offset + 16 > u8.length) break;
        const hi = readUint32BE(u8, offset + 8);
        const lo = readUint32BE(u8, offset + 12);
        size = hi * 4294967296 + lo;
        hdrLen = 16;
      } else if (size === 0) {
        size = u8.length - offset;
      }

      if (size < hdrLen || offset + size > u8.length) {
        break;
      }
      boxesParsed += 1;

      if (fourcc === "ftyp" || fourcc === "moov") {
        sawInitBox = true;
        if (firstMediaOffset < 0) {
          initEnd = offset + size;
        }
      } else if (fourcc === "moof" || fourcc === "mdat") {
        sawMediaBox = true;
        if (firstMediaOffset < 0) {
          firstMediaOffset = offset;
        }
      } else if (sawInitBox && firstMediaOffset < 0 && (fourcc === "free" || fourcc === "skip" || fourcc === "sidx" || fourcc === "styp")) {
        initEnd = offset + size;
      }

      offset += size;
    }

    if (boxesParsed === 0) {
      return { initBytes: null, mediaBytes: u8 };
    }
    if (sawInitBox && sawMediaBox && firstMediaOffset > 0) {
      return {
        initBytes: u8.subarray(0, initEnd > 0 ? initEnd : firstMediaOffset),
        mediaBytes: u8.subarray(firstMediaOffset),
      };
    }
    if (sawInitBox && !sawMediaBox) {
      return { initBytes: u8, mediaBytes: null };
    }
    return { initBytes: null, mediaBytes: u8 };
  }

  /**
   * Byte-exact WebM (EBML) splitter (fixes F06 for YouTube Opus WebM!):
   * EBML header starts with `0x1A 0x45 0xDF 0xA3`; Media `Cluster` starts with `0x1F 0x43 0xB6 0x75`.
   */
  function splitWebmInitAndCluster(u8) {
    if (!u8 || u8.length < 4) {
      return { initBytes: null, mediaBytes: u8 || null };
    }
    const isEbml = u8[0] === 0x1a && u8[1] === 0x45 && u8[2] === 0xdf && u8[3] === 0xa3;
    if (!isEbml) {
      return { initBytes: null, mediaBytes: u8 };
    }
    const scanLim = Math.min(u8.length - 4, 65536);
    for (let i = 4; i <= scanLim; i++) {
      if (u8[i] === 0x1f && u8[i + 1] === 0x43 && u8[i + 2] === 0xb6 && u8[i + 3] === 0x75) {
        return {
          initBytes: u8.subarray(0, i),
          mediaBytes: u8.subarray(i),
        };
      }
    }
    return { initBytes: u8, mediaBytes: null };
  }

  /**
   * Snapshot a browser `TimeRanges` object into `[[start, end], ...]`.
   */
  function snapshotTimeRanges(tr) {
    const out = [];
    if (!tr || !tr.length) return out;
    for (let i = 0; i < tr.length; i++) {
      try {
        out.push([Number(tr.start(i)), Number(tr.end(i))]);
      } catch (_) {}
    }
    return out;
  }

  /**
   * Diff two `TimeRanges` snapshots `before` and `after` (fixes F07 backward seek!):
   * Finds the newly added interval OR the exact interval whose start moved earlier / end moved later.
   * Returns `{ pts_start, pts_end }` or `null`.
   */
  function diffTimeRanges(beforeRanges, afterRanges) {
    const before = Array.isArray(beforeRanges) ? beforeRanges : [];
    const after = Array.isArray(afterRanges) ? afterRanges : [];
    if (after.length === 0) return null;

    let bestDelta = null;
    let bestSpan = 0;

    for (const [aStart, aEnd] of after) {
      if (!(aEnd > aStart + 0.05)) continue;
      // Subtract every overlapping `before` interval from `[aStart, aEnd]`
      let pieces = [[aStart, aEnd]];
      for (const [bStart, bEnd] of before) {
        const nextPieces = [];
        for (const [pS, pE] of pieces) {
          if (bEnd <= pS + 0.02 || bStart >= pE - 0.02) {
            nextPieces.push([pS, pE]);
          } else {
            if (bStart > pS + 0.05) nextPieces.push([pS, bStart]);
            if (bEnd < pE - 0.05) nextPieces.push([bEnd, pE]);
          }
        }
        pieces = nextPieces;
      }
      for (const [dS, dE] of pieces) {
        const span = dE - dS;
        if (span > bestSpan && span >= 0.15) {
          bestSpan = span;
          bestDelta = {
            pts_start: Number(dS.toFixed(3)),
            pts_end: Number(dE.toFixed(3)),
          };
        }
      }
    }
    return bestDelta;
  }

  /**
   * Strip fake PNG/JPG/GIF wrapper bytes prepended before MPEG-TS `0x47` 188-byte sync packets (F01!).
   */
  function stripFakeTsHeader(u8) {
    if (!u8 || u8.length < 376) return u8;
    if (u8[0] === 0x47 && u8[188] === 0x47) return u8;
    const lim = Math.min(u8.length - 376, 8192);
    for (let i = 1; i <= lim; i++) {
      if (u8[i] === 0x47 && u8[i + 188] === 0x47) {
        if (i + 376 < u8.length) {
          if (u8[i + 376] === 0x47) return u8.subarray(i);
        } else {
          return u8.subarray(i);
        }
      }
    }
    return u8;
  }

  /**
   * Extract `#EXT-X-MEDIA:TYPE=SUBTITLES` tracks from an HLS master `.m3u8`.
   */
  function parseM3u8Subtitles(manifestText, baseUrl) {
    const tracks = [];
    if (!manifestText || typeof manifestText !== "string") return tracks;
    const lines = manifestText.split(/\r?\n/);
    for (const raw of lines) {
      const line = raw.trim();
      if (!line.startsWith("#EXT-X-MEDIA:") || !line.includes("TYPE=SUBTITLES")) continue;
      const uriM = line.match(/URI="([^"]+)"/);
      if (!uriM) continue;
      const langM = line.match(/LANGUAGE="([^"]+)"/);
      const nameM = line.match(/NAME="([^"]+)"/);
      let resolved = uriM[1];
      try {
        if (baseUrl && typeof URL !== "undefined") {
          resolved = new URL(uriM[1], baseUrl).href;
        }
      } catch (_) {}
      tracks.push({
        lang: (langM ? langM[1] : "auto").toLowerCase(),
        name: nameM ? nameM[1] : "",
        url: resolved,
      });
    }
    return tracks;
  }

  /**
   * Parse HLS Media Playlist (`#EXTINF:` segments) into timed URL entries (F01 in-page `.ts`/fake-`.png` prefetch).
   */
  function parseM3u8MediaSegments(manifestText, baseUrl) {
    const segments = [];
    if (!manifestText || typeof manifestText !== "string") {
      return { isMediaPlaylist: false, encrypted: false, segments };
    }
    const lines = manifestText.split(/\r?\n/).map((l) => l.trim());
    let encrypted = false;
    let pendingDur = null;
    let cursorS = 0.0;
    for (const line of lines) {
      if (!line) continue;
      if (line.startsWith("#EXT-X-KEY:") && !/METHOD=NONE/i.test(line)) {
        encrypted = true;
      } else if (line.startsWith("#EXTINF:")) {
        const m = line.match(/^#EXTINF:\s*([0-9]+(?:\.[0-9]+)?)/);
        if (m) pendingDur = parseFloat(m[1]);
      } else if (!line.startsWith("#") && pendingDur !== null && Number.isFinite(pendingDur) && pendingDur > 0) {
        let resolved = line;
        try {
          if (baseUrl && typeof URL !== "undefined") {
            resolved = new URL(line, baseUrl).href;
          }
        } catch (_) {}
        const ptsStart = Number(cursorS.toFixed(3));
        const ptsEnd = Number((cursorS + pendingDur).toFixed(3));
        segments.push({ url: resolved, duration: pendingDur, pts_start: ptsStart, pts_end: ptsEnd });
        cursorS += pendingDur;
        pendingDur = null;
      }
    }
    return { isMediaPlaylist: segments.length > 0, encrypted, segments };
  }

  // Export pure algorithms for automated Node.js unit verification
  if (typeof globalThis !== "undefined") {
    globalThis.__vibedubPageHookExports = {
      splitIsoBmffInitAndMedia,
      splitWebmInitAndCluster,
      snapshotTimeRanges,
      diffTimeRanges,
      stripFakeTsHeader,
      parseM3u8Subtitles,
      parseM3u8MediaSegments,
    };
  }

  if (typeof window === "undefined" || typeof document === "undefined") {
    return;
  }
  if (window.__vibedubPageHookInstalled) return;
  window.__vibedubPageHookInstalled = true;

  const MSG_NS = "__VIBEDUB_PAGE_HOOK__";
  const CTRL_NS = "__VIBEDUB_PAGE_CTRL__";
  const MAX_SEG_BYTES = 3.5 * 1024 * 1024;
  const PREPLAY_RING_LIMIT = 10;

  // F08: Ring buffer retaining pre-buffered MSE segments (0..25s) before Play / port ready
  const prePlayRing = [];
  const prefetchedHlsSegUrls = new Set();
  let lastAdState = false;
  let lastActiveVideoKey = "";

  function emitToContent(eventType, detail) {
    window.postMessage({ ns: MSG_NS, eventType, detail }, "*");
  }

  function isYouTubeAdPlaying() {
    try {
      const player = document.querySelector(".html5-video-player") || document.getElementById("movie_player");
      if (player) {
        if (player.classList.contains("ad-showing") || player.classList.contains("ad-interrupting")) {
          return true;
        }
        if (typeof player.getAdState === "function" && player.getAdState() === 1) {
          return true;
        }
      }
      if (document.querySelector(".ytp-ad-player-overlay, .ytp-ad-module .ytp-ad-text")) {
        return true;
      }
    } catch (_) {}
    return false;
  }

  function syncAdGuard() {
    const adNow = isYouTubeAdPlaying();
    if (adNow !== lastAdState) {
      lastAdState = adNow;
      emitToContent("ad_state", { is_ad: adNow });
    }
    return adNow;
  }

  setInterval(syncAdGuard, 700);

  function arrayBufferToBase64(u8) {
    let binary = "";
    const step = 0x8000;
    for (let i = 0; i < u8.length; i += step) {
      binary += String.fromCharCode.apply(null, u8.subarray(i, i + step));
    }
    return btoa(binary);
  }

  function toUint8Array(data) {
    if (!data) return null;
    if (data instanceof Uint8Array) return data;
    if (data instanceof ArrayBuffer) return new Uint8Array(data);
    if (ArrayBuffer.isView(data)) {
      return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    }
    return null;
  }

  function pushToRingAndEmit(payload) {
    prePlayRing.push(payload);
    if (prePlayRing.length > PREPLAY_RING_LIMIT) {
      prePlayRing.splice(0, prePlayRing.length - PREPLAY_RING_LIMIT);
    }
    emitToContent("mse_audio_segment", payload);
  }

  // Allow content script to request replay of 0..25s pre-buffered MSE segments on Play/reconnect (F08)
  window.addEventListener("message", (evt) => {
    if (evt.source !== window || !evt.data || evt.data.ns !== CTRL_NS) return;
    if (evt.data.cmd === "flush_mse_ring") {
      if (syncAdGuard()) return;
      for (const seg of prePlayRing) {
        emitToContent("mse_audio_segment", seg);
      }
    } else if (evt.data.cmd === "probe_active_media") {
      probeActivePlatformMedia(true);
    }
  });

  // -------------------------------------------------------------------------
  // Branch B: MediaSource / SourceBuffer.prototype.appendBuffer Hook (F06 + F07 + F08)
  // -------------------------------------------------------------------------
  if (typeof window.MediaSource !== "undefined" && typeof window.SourceBuffer !== "undefined") {
    const sbMeta = new WeakMap();
    const msHasAudioSB = new WeakMap();

    const origAddSB = MediaSource.prototype.addSourceBuffer;
    MediaSource.prototype.addSourceBuffer = function (mimeType) {
      const sb = origAddSB.call(this, mimeType);
      const mime = String(mimeType || "").toLowerCase();
      const isAudioOnly = mime.startsWith("audio/");
      if (isAudioOnly) {
        msHasAudioSB.set(this, true);
      }
      sbMeta.set(sb, {
        ms: this,
        mime,
        isAudioOnly,
        initSeg: null,
        sentKeys: new Set(),
      });
      return sb;
    };

    const origAppend = SourceBuffer.prototype.appendBuffer;
    SourceBuffer.prototype.appendBuffer = function (data) {
      const meta = sbMeta.get(this);
      const beforeRanges = snapshotTimeRanges(this.buffered);
      const u8 = toUint8Array(data);
      const copy = u8 && u8.byteLength <= MAX_SEG_BYTES ? new Uint8Array(u8) : null;

      // Call native browser appendBuffer FIRST with zero modification -> 0ms impact on video player!
      const ret = origAppend.call(this, data);

      if (meta && copy && !syncAdGuard()) {
        const skipMuxedVideo = !meta.isAudioOnly && msHasAudioSB.get(meta.ms) === true;
        if (!skipMuxedVideo) {
          let splitRes = { initBytes: null, mediaBytes: copy };
          if (meta.mime.includes("mp4")) {
            splitRes = splitIsoBmffInitAndMedia(copy);
          } else if (meta.mime.includes("webm")) {
            splitRes = splitWebmInitAndCluster(copy);
          }

          if (splitRes.initBytes && splitRes.initBytes.byteLength > 0) {
            meta.initSeg = new Uint8Array(splitRes.initBytes);
          }

          if (splitRes.mediaBytes && splitRes.mediaBytes.byteLength > 0) {
            const mediaChunk = new Uint8Array(splitRes.mediaBytes);
            this.addEventListener(
              "updateend",
              () => {
                try {
                  if (syncAdGuard()) return;
                  const afterRanges = snapshotTimeRanges(this.buffered);
                  const delta = diffTimeRanges(beforeRanges, afterRanges);
                  if (!delta || delta.pts_end <= delta.pts_start + 0.15) return;

                  const dedupKey = `${Math.round(delta.pts_start * 4)}_${Math.round(delta.pts_end * 4)}`;
                  if (meta.sentKeys.has(dedupKey)) return;
                  meta.sentKeys.add(dedupKey);
                  if (meta.sentKeys.size > 400) meta.sentKeys.clear();

                  let combined = mediaChunk;
                  if (meta.initSeg) {
                    combined = new Uint8Array(meta.initSeg.length + mediaChunk.length);
                    combined.set(meta.initSeg, 0);
                    combined.set(mediaChunk, meta.initSeg.length);
                  }
                  if (combined.byteLength > MAX_SEG_BYTES) return;

                  pushToRingAndEmit({
                    mime: meta.mime,
                    pts_start: delta.pts_start,
                    pts_end: delta.pts_end,
                    data_b64: arrayBufferToBase64(combined),
                  });
                } catch (_) {}
              },
              { once: true }
            );
          }
        }
      }
      return ret;
    };
  }

  // -------------------------------------------------------------------------
  // Branch A: Passive + Active Subtitle Extraction WITHOUT CC (F01)
  // -------------------------------------------------------------------------
  const origFetch = window.fetch;

  function looksLikeSubtitleUrl(url) {
    if (!url || typeof url !== "string") return false;
    const u = url.toLowerCase();
    return (
      u.includes("/api/timedtext") ||
      u.includes(".vtt") ||
      u.includes(".srt") ||
      (u.includes("aisubtitle.hdslb.com") && u.includes(".json"))
    );
  }

  function looksLikeM3u8Url(url) {
    if (!url || typeof url !== "string") return false;
    return url.toLowerCase().includes(".m3u8");
  }

  function handleSubtitleBody(url, text, langHint) {
    if (syncAdGuard()) return;
    if (!text || text.length < 12 || text.length > 2000000) return;
    const trimmed = text.trim();
    if (trimmed.startsWith("WEBVTT") || trimmed.includes("-->")) {
      emitToContent("subtitle_payload", { format: "vtt", url, raw: trimmed, lang: langHint || "auto" });
      return;
    }
    if (trimmed.startsWith("{")) {
      try {
        const obj = JSON.parse(trimmed);
        if (Array.isArray(obj.events)) {
          emitToContent("subtitle_payload", { format: "json3", url, raw: trimmed, lang: langHint || "auto" });
        } else if (Array.isArray(obj.body)) {
          const cues = obj.body
            .filter((b) => b && b.content)
            .map((b) => ({
              pts_start: Number(b.from || 0),
              pts_end: Number(b.to || 0),
              text: String(b.content).trim(),
            }));
          if (cues.length > 0) {
            emitToContent("subtitle_payload", { format: "cues", url, cues, lang: langHint || "zh" });
          }
        }
      } catch (_) {}
    }
  }

  async function fetchSubtitleUrlInPage(subUrl, langHint) {
    if (!subUrl || typeof origFetch !== "function") return;
    try {
      const resp = await origFetch.call(window, subUrl, { credentials: "include" });
      if (!resp.ok) return;
      const txt = await resp.text();
      if (txt.includes("#EXTM3U") && !txt.includes("WEBVTT")) {
        // Sub-playlist pointing to segmented .vtt chunks: fetch first few segments
        const segUrls = txt
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter((l) => l && !l.startsWith("#"))
          .slice(0, 12);
        let mergedVtt = "WEBVTT\n\n";
        for (const rel of segUrls) {
          try {
            const abs = new URL(rel, subUrl).href;
            const r2 = await origFetch.call(window, abs, { credentials: "include" });
            if (r2.ok) {
              const t2 = await r2.text();
              mergedVtt += t2.replace(/^WEBVTT[^\n]*\n+/i, "") + "\n\n";
            }
          } catch (_) {}
        }
        handleSubtitleBody(subUrl, mergedVtt, langHint);
      } else {
        handleSubtitleBody(subUrl, txt, langHint);
      }
    } catch (_) {}
  }

  async function probeYouTubeActiveMedia(force) {
    try {
      const host = location.hostname || "";
      if (!host.includes("youtube.com") && !host.includes("youtu.be")) return;
      const player = document.getElementById("movie_player");
      const pr =
        (player && typeof player.getPlayerResponse === "function" ? player.getPlayerResponse() : null) ||
        window.ytInitialPlayerResponse ||
        null;
      const vd = pr && pr.videoDetails ? pr.videoDetails : null;
      const videoId = (vd && vd.videoId) || new URLSearchParams(location.search).get("v") || "";
      if (!videoId) return;
      const key = `yt:${videoId}`;
      if (!force && key === lastActiveVideoKey) return;
      lastActiveVideoKey = key;

      const tracks =
        pr && pr.captions && pr.captions.playerCaptionsTracklistRenderer
          ? pr.captions.playerCaptionsTracklistRenderer.captionTracks || []
          : [];

      emitToContent("active_media_info", {
        platform: "youtube",
        video_id: videoId,
        media_url: `https://www.youtube.com/watch?v=${videoId}`,
        title: (vd && vd.title) || document.title || "",
        duration_s: Number((vd && vd.lengthSeconds) || 0),
        caption_tracks_count: tracks.length,
      });

      // Also proactively fetch non-VI caption track in-page with YouTube cookies (`&fmt=json3`) even if CC is OFF!
      if (tracks.length > 0 && typeof origFetch === "function") {
        const nonVi = tracks.filter((t) => !String(t.languageCode || "").toLowerCase().startsWith("vi"));
        const manual = nonVi.find((t) => t.kind !== "asr");
        const picked = manual || nonVi[0];
        if (picked && picked.baseUrl) {
          const u = picked.baseUrl.includes("fmt=")
            ? picked.baseUrl.replace(/fmt=[^&]+/, "fmt=json3")
            : `${picked.baseUrl}&fmt=json3`;
          fetchSubtitleUrlInPage(u, String(picked.languageCode || "auto").split("-")[0]);
        }
      }
    } catch (_) {}
  }

  async function probeBilibiliActiveMedia(force) {
    try {
      const host = location.hostname || "";
      if (!host.includes("bilibili.com")) return;
      const st = window.__INITIAL_STATE__;
      if (!st || !st.bvid) return;
      const cid = st.cid || (st.videoData && st.videoData.cid) || 0;
      if (!cid) return;
      const key = `bili:${st.bvid}:${cid}`;
      if (!force && key === lastActiveVideoKey) return;
      lastActiveVideoKey = key;

      const apiUrl = `https://api.bilibili.com/x/player/wbi/v2?bvid=${encodeURIComponent(st.bvid)}&cid=${encodeURIComponent(cid)}`;
      const resp = await origFetch.call(window, apiUrl, { credentials: "include" });
      if (!resp.ok) return;
      const data = await resp.json();
      const subs = data && data.data && data.data.subtitle && data.data.subtitle.subtitles;
      if (Array.isArray(subs) && subs.length > 0) {
        const picked = subs.find((s) => !String(s.lan || "").startsWith("vi")) || subs[0];
        if (picked && picked.subtitle_url) {
          const fullSubUrl = picked.subtitle_url.startsWith("//")
            ? `https:${picked.subtitle_url}`
            : picked.subtitle_url;
          fetchSubtitleUrlInPage(fullSubUrl, String(picked.lan || "zh").split("-")[0]);
        }
      }
    } catch (_) {}
  }

  function probeVkActiveMedia(force) {
    try {
      const host = location.hostname || "";
      if (!host.includes("vk.com") && !host.includes("vkvideo.ru")) return;
      const mv = window.mvData || (window.cur && window.cur.mvData) || null;
      if (!mv || !mv.playerParams) return;
      const vidKey = `vk:${mv.videoRaw || location.pathname}`;
      if (!force && vidKey === lastActiveVideoKey) return;
      lastActiveVideoKey = vidKey;
      const subs = mv.playerParams.subtitles || [];
      if (Array.isArray(subs) && subs.length > 0) {
        const picked = subs.find((s) => !String(s.lang || "").startsWith("vi")) || subs[0];
        if (picked && picked.url) {
          fetchSubtitleUrlInPage(picked.url, String(picked.lang || "ru").split("-")[0]);
        }
      }
    } catch (_) {}
  }

  function probeActivePlatformMedia(force = false) {
    if (syncAdGuard()) return;
    probeYouTubeActiveMedia(force);
    probeBilibiliActiveMedia(force);
    probeVkActiveMedia(force);
  }

  // Trigger active subtitle discovery automatically on load and YouTube SPA navigation!
  setTimeout(() => probeActivePlatformMedia(false), 900);
  window.addEventListener("yt-navigate-finish", () => {
    prePlayRing.length = 0;
    lastActiveVideoKey = "";
    setTimeout(() => probeActivePlatformMedia(true), 600);
  });

  async function prefetchHlsMediaSegmentsInPage(manifestText, baseUrl) {
    if (syncAdGuard() || typeof origFetch !== "function") return;
    const parsed = parseM3u8MediaSegments(manifestText, baseUrl);
    if (!parsed.isMediaPlaylist || parsed.encrypted || parsed.segments.length === 0) return;

    const vid = document.querySelector("video");
    const curT = vid && Number.isFinite(vid.currentTime) ? vid.currentTime : 0;
    const upcoming = parsed.segments
      .filter((s) => s.pts_end >= curT - 0.5 && s.pts_start <= curT + 30.0)
      .slice(0, 6);

    for (const seg of upcoming) {
      if (syncAdGuard()) return;
      if (prefetchedHlsSegUrls.has(seg.url)) continue;
      prefetchedHlsSegUrls.add(seg.url);
      if (prefetchedHlsSegUrls.size > 300) prefetchedHlsSegUrls.clear();
      try {
        const r = await origFetch.call(window, seg.url, { credentials: "include" });
        if (!r.ok) continue;
        const buf = await r.arrayBuffer();
        if (!buf || buf.byteLength < 188 || buf.byteLength > MAX_SEG_BYTES) continue;
        // Strip fake `.png`/`.jpg`/`.gif` headers prepended before MPEG-TS `0x47` sync byte (F01)!
        const cleanU8 = stripFakeTsHeader(new Uint8Array(buf));
        if (!cleanU8 || cleanU8.byteLength < 188 || cleanU8.byteLength > MAX_SEG_BYTES) continue;
        pushToRingAndEmit({
          mime: "video/mp2t",
          pts_start: seg.pts_start,
          pts_end: seg.pts_end,
          data_b64: arrayBufferToBase64(cleanU8),
        });
      } catch (_) {}
    }
  }

  function handleM3u8Manifest(reqUrl, txt) {
    if (!txt || typeof txt !== "string") return;
    const tracks = parseM3u8Subtitles(txt, reqUrl);
    if (tracks.length > 0) {
      emitToContent("hls_manifest", { base_url: reqUrl, manifest: txt, tracks });
      const nonVi = tracks.find((t) => !t.lang.startsWith("vi")) || tracks[0];
      if (nonVi && nonVi.url) {
        fetchSubtitleUrlInPage(nonVi.url, nonVi.lang);
      }
    }
    if (txt.includes("#EXTINF:")) {
      prefetchHlsMediaSegmentsInPage(txt, reqUrl);
    }
  }

  if (typeof origFetch === "function") {
    window.fetch = async function (...args) {
      const resp = await origFetch.apply(this, args);
      try {
        const reqUrl = typeof args[0] === "string" ? args[0] : args[0]?.url || "";
        if (looksLikeSubtitleUrl(reqUrl)) {
          const clone = resp.clone();
          const txt = await clone.text();
          handleSubtitleBody(reqUrl, txt);
        } else if (looksLikeM3u8Url(reqUrl)) {
          const clone = resp.clone();
          const txt = await clone.text();
          handleM3u8Manifest(reqUrl, txt);
        }
      } catch (_) {}
      return resp;
    };
  }

  const origXhrOpen = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function (method, url, ...rest) {
    this.__vibedubUrl = typeof url === "string" ? url : String(url || "");
    this.addEventListener("load", function () {
      try {
        if (looksLikeSubtitleUrl(this.__vibedubUrl) && typeof this.responseText === "string") {
          handleSubtitleBody(this.__vibedubUrl, this.responseText);
        } else if (looksLikeM3u8Url(this.__vibedubUrl) && typeof this.responseText === "string") {
          handleM3u8Manifest(this.__vibedubUrl, this.responseText);
        }
      } catch (_) {}
    });
    return origXhrOpen.call(this, method, url, ...rest);
  };
})();
