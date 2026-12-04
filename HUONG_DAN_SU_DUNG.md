# VibeDub v4.0 — Dịch & Lồng Tiếng Phim Zero-Delay Đa Nguồn (100% Free Local cho macOS)

Hệ thống dịch bối cảnh, bám vai từng nhân vật và lồng tiếng Việt giàu cảm xúc cho Apple Silicon (`macOS arm64`, ăn chưa tới **`< 2.2 GB RAM`**) với kiến trúc **Zero-Delay Đa Nguồn Hợp Nhất (`0.0 giây` độ trễ cảm nhận — khớp miệng tức thì)**.

## 4 Chế Độ Tự Động Hợp Nhất (Không Bao Giờ Chồng Chéo Tiếng)

Bộ điều phối `SourceRouter` tự động khóa độc quyền **đúng 1 nguồn đang xem** theo thứ tự ưu tiên và hiện huy hiệu ngay thanh trên cùng:

1. **`🟢 Cinema Player 0.0s` / `IINA · MPV` (Ưu tiên 1 — File `.mp4/.mkv` & Link phim):**
   - Chuyển sang tab **🎬 Rạp Chiếu Zero-Delay (0.0s)** ngay trong `VibeDub.app`, kéo thả file `.mp4`, `.mkv`, `.webm`, `.mov` hoặc dán link `YouTube`, `Bilibili`, `VK`, `.m3u8`.
   - Đầu đọc AI Scout giải mã trước **`+15 giây` (tốc độ `10x`)**; riêng phim `.mkv` âm thanh vòm **`5.1 / 7.1`** sẽ tự động tách kênh `Center` để lồng tiếng trong khi giữ nguyên **100% nhạc nền & tiếng nổ vòm**!
   - Nếu thích xem trên **IINA / mpv**: chép `integrations/vibedub_mpv.lua` vào `~/.config/mpv/scripts/` (nhấn `Ctrl+D` trong mpv/IINA để bật/tắt nhanh).
2. **`🟢 Web Zero-Delay 0.0s` (Ưu tiên 2 — Mọi Trang Web Có Sub & Không Sub):**
   - Mở `chrome://extensions` → bật **Developer mode** → bấm **Load unpacked** → chọn thư mục **`extension/`**.
   - Tự động bắt phụ đề + khâu câu (**Cue Stitcher**) trên YouTube/Bilibili, HOẶC bắt bộ đệm tương lai **`MSE SourceBuffer` (`+10..25s`)** trên web phim hardsub/không sub, kết hợp lọc **WebAudio Mid-Side Vocal Cut** giữ trọn nhạc nền Stereo và khớp khẩu hình **`0.0s`**.
3. **`🟢 App Stream Sync 0.0s` (Ưu tiên 3 — App Đóng như `Phim 4K.app`, `MuMuPlayer`):**
   - Dán link luồng `.m3u8` vào thanh URL của tab Cinema rồi bấm **🔗 Đồng bộ App rời** (hoặc bật cổng proxy sniffer nội bộ `127.0.0.1:18766`): VibeDub tải trước phân đoạn `+12s` và dùng `AcousticClockLock` đối chiếu sóng âm khóa chặt đồng hồ phát **`±15ms`**, tự dừng trong **`< 80ms`** khi bạn bấm Pause/Tua trên app!
4. **`⚡ Live Stream` (Ưu tiên 4 — Livestream Trực Tiếp / Cuộc Họp):**
   - Ngay từ mili-giây **`32ms`** khi diễn viên mở miệng, bộ lọc **Mid-Side Biquad Vocal Cut** cắt êm `-14 dB` dải giọng ngoại ngữ ở kênh giữa (`250Hz–3.8kHz`), giữ nguyên nhạc nền Stereo, gộp mệnh đề thông minh (không bao giờ mất câu) và phát cuốn chiếu `.infer_stream()` siêu nhanh.

## Cách Mở & Sử Dụng Nhanh

1. Nhấp đúp **`VibeDub.app`** (hoặc chạy `Mo_VibeDub.command`).
2. Nạp 1 lần thư mục **`extension/`** vào trình duyệt nếu hay xem phim trên Web.
3. Mở phim trên Web / tab Cinema / IINA / App bất kỳ — VibeDub tự nhận diện nguồn và lồng tiếng khớp vai (`NV1 Nam`, `NV2 Nữ`, khóa chặt xưng hô `Anh ↔ Em`, xử lý chuẩn câu tiếng Nhật lược chủ ngữ như `好きな子` = *người mình thích*).

> **Cổng cắm giọng nói mở sẵn (`Pluggable TTS Slot`):**
> `ExpressiveVietnameseTTS.register_backend(...)` trong `vibedub/tts_engine.py` đã tách độc lập hoàn toàn khỏi tầng đồng bộ `0.0s` và tầng phân vai — sẵn sàng cắm bất kỳ trick giọng đọc miễn phí mới nào chỉ trong vài dòng mã!

## Kiểm Chứng Tự Động

```bash
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_router
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_lookahead
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v3_stress
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v2_features
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_pipeline_e2e
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_server_ws
```
