// extension/popup.js — VibeDub Web Zero-Delay Popup Controller (MV3 async/await)

(() => {
  const $ = (id) => document.getElementById(id);

  function syncUI(settings, health) {
    $("chkEnabled").checked = settings.enabled !== false;
    $("chkVocalCut").checked = settings.vocalCut !== false;
    $("chkShowSub").checked = settings.showWebSub !== false;

    const lang = settings.sourceLang || "auto";
    document.querySelectorAll("#langRow .pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.lang === lang);
    });

    const stEl = $("serverStatus");
    const badgeEl = $("routerBadge");
    if (!health) {
      stEl.textContent = "Chưa bật VibeDub.app (127.0.0.1:18765)";
      badgeEl.textContent = "⚪ Hãy mở VibeDub.app trên máy Mac";
    } else if (!health.ready) {
      stEl.textContent = health.stage || "Đang nạp mô hình AI...";
      badgeEl.textContent = "⏳ Đang khởi tạo AI...";
    } else {
      stEl.textContent = "Đã kết nối Local AI (0 tốn phí)";
      badgeEl.textContent = settings.enabled !== false
        ? (health.active_badge || "🟢 Web Zero-Delay 0.0s")
        : "⚪ Đã tạm tắt trên trình duyệt";
    }
  }

  async function pushPatch(patch) {
    const resp = await chrome.runtime.sendMessage({ type: "popup_set_settings", patch });
    if (resp?.settings) {
      const stateResp = await chrome.runtime.sendMessage({ type: "popup_get_state" });
      syncUI(stateResp.settings, stateResp.health);
    }
  }

  $("chkEnabled").addEventListener("change", (e) => pushPatch({ enabled: e.target.checked }));
  $("chkVocalCut").addEventListener("change", (e) => pushPatch({ vocalCut: e.target.checked }));
  $("chkShowSub").addEventListener("change", (e) => pushPatch({ showWebSub: e.target.checked }));

  $("langRow").addEventListener("click", (e) => {
    const btn = e.target.closest(".pill");
    if (!btn) return;
    pushPatch({ sourceLang: btn.dataset.lang });
  });

  $("btnOpenStudio").addEventListener("click", async () => {
    await chrome.tabs.create({ url: "http://127.0.0.1:18765/" });
  });

  (async () => {
    const resp = await chrome.runtime.sendMessage({ type: "popup_get_state" });
    if (resp?.ok) {
      syncUI(resp.settings, resp.health);
    }
  })();
})();
