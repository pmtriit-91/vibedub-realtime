// extension/page_hook.js — MAIN World Non-Destructive MediaSource & Subtitle Interceptor (v4.0)
// Hooks `SourceBuffer.prototype.appendBuffer` (for +10..25s future audio lookahead on hardsub/no-sub sites)
// AND intercepts `.vtt` / `.srt` / YouTube `timedtext` / Bilibili subtitle tracks for Branch A Cue Stitching.

(() => {
  if (window.__vibedubPageHookInstalled) return;
  window.__vibedubPageHookInstalled = true;

  const MSG_NS = "__VIBEDUB_PAGE_HOOK__";
  const MAX_SEG_BYTES = 3.5 * 1024 * 1024; // Cap per-chunk relay to keep IPC ultra-light

  function emitToContent(eventType, detail) {
    window.postMessage({ ns: MSG_NS, eventType, detail }, "*");
  }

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

  function hasMp4Box(u8, fourcc) {
    const c0 = fourcc.charCodeAt(0);
    const c1 = fourcc.charCodeAt(1);
    const c2 = fourcc.charCodeAt(2);
    const c3 = fourcc.charCodeAt(3);
    const lim = Math.min(u8.length - 4, 4096);
    for (let i = 4; i <= lim; i++) {
      if (u8[i] === c0 && u8[i + 1] === c1 && u8[i + 2] === c2 && u8[i + 3] === c3) {
        return true;
      }
    }
    return false;
  }

  function isInitSegment(u8, mime) {
    if (!u8 || u8.length < 12) return false;
    if (mime.includes("mp4")) {
      return hasMp4Box(u8, "ftyp") || hasMp4Box(u8, "moov");
    }
    if (mime.includes("webm")) {
      // EBML magic 0x1A 0x45 0xDF 0xA3
      return u8[0] === 0x1a && u8[1] === 0x45 && u8[2] === 0xdf && u8[3] === 0xa3;
    }
    return false;
  }

  // -------------------------------------------------------------------------
  // Branch B: MediaSource / SourceBuffer.prototype.appendBuffer Hook (+10..25s Ahead)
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
        lastSentEnd: -1,
      });
      return sb;
    };

    const origAppend = SourceBuffer.prototype.appendBuffer;
    SourceBuffer.prototype.appendBuffer = function (data) {
      const meta = sbMeta.get(this);
      let prevEnd = 0;
      try {
        if (this.buffered && this.buffered.length > 0) {
          prevEnd = this.buffered.end(this.buffered.length - 1);
        }
      } catch (_) {}

      const u8 = toUint8Array(data);
      const copy = u8 && u8.byteLength <= MAX_SEG_BYTES ? new Uint8Array(u8) : null;

      // Call native browser appendBuffer FIRST with zero modification -> 0ms impact on video player!
      const ret = origAppend.call(this, data);

      if (meta && copy) {
        // Prefer dedicated audio SourceBuffer; if player uses muxed single SourceBuffer (e.g. HLS .ts), use that
        const skipMuxedVideo = !meta.isAudioOnly && msHasAudioSB.get(meta.ms) === true;
        if (!skipMuxedVideo) {
          if (isInitSegment(copy, meta.mime)) {
            meta.initSeg = copy;
          } else {
            this.addEventListener(
              "updateend",
              () => {
                try {
                  if (!this.buffered || this.buffered.length === 0) return;
                  const rIdx = this.buffered.length - 1;
                  const newEnd = this.buffered.end(rIdx);
                  const segStart = Math.max(prevEnd, this.buffered.start(rIdx));
                  if (newEnd <= segStart + 0.25) return;
                  if (Math.abs(newEnd - meta.lastSentEnd) < 0.2) return;
                  meta.lastSentEnd = newEnd;

                  let combined = copy;
                  if (meta.initSeg && !isInitSegment(copy, meta.mime)) {
                    combined = new Uint8Array(meta.initSeg.length + copy.length);
                    combined.set(meta.initSeg, 0);
                    combined.set(copy, meta.initSeg.length);
                  }
                  if (combined.byteLength > MAX_SEG_BYTES) return;

                  emitToContent("mse_audio_segment", {
                    mime: meta.mime,
                    pts_start: Number(segStart.toFixed(3)),
                    pts_end: Number(newEnd.toFixed(3)),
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
  // Branch A: Subtitle Network Interceptor (YouTube timedtext json3/vtt, .vtt, .srt, Bilibili)
  // -------------------------------------------------------------------------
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

  function handleSubtitleBody(url, text) {
    if (!text || text.length < 12 || text.length > 1500000) return;
    const trimmed = text.trim();
    if (trimmed.startsWith("WEBVTT") || trimmed.includes("-->")) {
      emitToContent("subtitle_payload", { format: "vtt", url, raw: trimmed });
      return;
    }
    if (trimmed.startsWith("{")) {
      try {
        const obj = JSON.parse(trimmed);
        if (Array.isArray(obj.events)) {
          emitToContent("subtitle_payload", { format: "json3", url, raw: trimmed });
        } else if (Array.isArray(obj.body)) {
          // Bilibili JSON subtitle format `{ body: [{ from, to, content }] }`
          const cues = obj.body
            .filter((b) => b && b.content)
            .map((b) => ({
              pts_start: Number(b.from || 0),
              pts_end: Number(b.to || 0),
              text: String(b.content).trim(),
            }));
          if (cues.length > 0) {
            emitToContent("subtitle_payload", { format: "cues", url, cues });
          }
        }
      } catch (_) {}
    }
  }

  const origFetch = window.fetch;
  if (typeof origFetch === "function") {
    window.fetch = async function (...args) {
      const resp = await origFetch.apply(this, args);
      try {
        const reqUrl = typeof args[0] === "string" ? args[0] : args[0]?.url || "";
        if (looksLikeSubtitleUrl(reqUrl)) {
          const clone = resp.clone();
          const txt = await clone.text();
          handleSubtitleBody(reqUrl, txt);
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
        }
      } catch (_) {}
    });
    return origXhrOpen.call(this, method, url, ...rest);
  };
})();
