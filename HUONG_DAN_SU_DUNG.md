# VibeDub v4.1 — Dịch & Lồng Tiếng Phim Zero-Delay Đa Nguồn (100% Free Local cho macOS)

Hệ thống dịch bối cảnh thông minh, bám vai từng nhân vật và lồng tiếng Việt giàu cảm xúc cho Apple Silicon (`macOS arm64`, ăn chưa tới **`< 2.2 GB RAM`**) với kiến trúc **Zero-Delay Đa Nguồn Hợp Nhất (`0.0 giây` độ trễ cảm nhận — khớp miệng tức thì)**.

## Điểm Mới Nổi Bật Trên Bản v4.1

1. **Bảo Vệ Thuật Ngữ `TermLedger` + Tự Chấm Sửa Lỗi Dịch `MQM Judge`:**
   - Tự động đóng băng tên nhân vật, thương hiệu, framework, `API/SDK` (`TypeScript`, `FastAPI`, `Gemini Live API`, `CI/CD`, `SQLite`) bằng thẻ `__VD_TERM_NNN__` trước khi dịch để không bao giờ bị dịch méo tên riêng.
   - Tự nhận diện ngữ cảnh (`ai_systems`, `technical_tutorial`, `entertainment`, `conversation`) và tự sửa lỗi dịch sai chuyên ngành (ví dụ trong video lập trình/AI: `"agent"` → **`"tác nhân AI"`** thay vì *"tổng đài viên / đại lý"*, còn trong phim hành động vẫn giữ chuẩn *"đặc vụ"*).
2. **Nút Điều Khiển Nổi Trong Khung Phim (`Shadow DOM Ghost Interface`) & Phân Trang Phụ Đề Thông Minh:**
   - Gắn trực tiếp nút tai nghe ngay thanh công cụ dưới của **YouTube** (`.ytp-right-controls`) và nút thu gọn tinh tế trên mọi trình phát video HTML5 / **Rạp Chiếu Cinema** (hỗ trợ trọn vẹn khi phóng **Toàn màn hình Fullscreen**).
   - Bảng kính mờ tùy chỉnh nhanh: bật/tắt lồng tiếng, thanh kéo âm lượng, chế độ phụ đề (`Song ngữ` / `Chỉ Tiếng Việt` / `Tắt`), cột sóng nhạc 3 thanh và huy hiệu nhân vật đang nói.
   - Bộ chia trang phụ đề tự động ngắt câu dài thành từng trang gọn 1–2 dòng và lật trang mượt theo đúng tiến độ câu nói.
3. **Khâu Câu Theo Ngữ Pháp (`Grammar-Aware Cue Stitcher`) & Chống Đè Câu (`1.2s Handoff Grace` + Đồng Bộ Tua Nhanh `0.5x..2.5x`):**
   - Khử lặp phụ đề tự động YouTube, chặn ngắt câu giữa chừng tại hơn 120 giới từ/đại từ/liên từ và dấu phẩy ngắn (`< 3.0s`), tự gộp các mảnh câu cụt `< 5` từ.
   - Tự nhường nhịp nối câu `<= 1.2s` để hai câu sát nhau không bao giờ đè tiếng hoặc cụt chữ cuối, đồng thời bám mượt tốc độ xem video `1.25x`, `1.5x`, `2.0x`!
4. **Bộ Nhớ Đệm SQLite Bền Vững (`0ms` Khi Tua Lại) & Hủy Tác Vụ Ngoài Vùng Tua (`SEEK`):**
   - Lưu bản dịch & âm thanh đã tổng hợp vào `.vibedub_cache.sqlite3` (tự dọn theo dung lượng & thời hạn) giúp tua lại xem cảnh cũ phát ngay trong **`0ms`** không tốn GPU, và hủy tức thì các tác vụ nằm ngoài cửa sổ đang xem khi tua nhảy cóc.

## 4 Chế Độ Tự Động Hợp Nhất (Không Bao Giờ Chồng Chéo Tiếng)

Bộ điều phối `SourceRouter` tự động khóa độc quyền **đúng 1 nguồn đang xem** theo thứ tự ưu tiên:

1. **`🟢 Cinema Player 0.0s` / `IINA · MPV` (Ưu tiên 1 — File `.mp4/.mkv` & Link phim):**
   - Mở tab **🎬 Rạp Chiếu Zero-Delay (0.0s)** trong `VibeDub.app`, kéo thả file `.mp4`, `.mkv`, `.webm`, `.mov` hoặc dán link `YouTube`, `Bilibili`, `VK`, `.m3u8` (tự tách kênh thoại `Center` trên phim vòm `5.1 / 7.1`, giữ 100% nhạc nền).
   - Hoặc chép `integrations/vibedub_mpv.lua` vào `~/.config/mpv/scripts/` nếu xem bằng **IINA / mpv** (`Ctrl+D` để bật/tắt nhanh).
2. **`🟢 Web Zero-Delay 0.0s` (Ưu tiên 2 — Mọi Trang Web Có Sub & Không Sub):**
   - Mở `chrome://extensions` → bật **Developer mode** → bấm **Load unpacked** → chọn thư mục **`extension/`** (nếu đã cài bản cũ chỉ cần bấm nút **Reload ↻**).
3. **`🟢 App Stream Sync 0.0s` (Ưu tiên 3 — App Đóng như `Phim 4K.app`, `MuMuPlayer`):**
   - Dán link `.m3u8` vào thanh URL tab Cinema rồi bấm **🔗 Đồng bộ App rời**: `AcousticClockLock` đối chiếu sóng âm khóa chặt đồng hồ phát **`±15ms`**, tự dừng trong **`< 80ms`** khi bấm Pause/Tua.
4. **`⚡ Live Stream` (Ưu tiên 4 — Livestream Trực Tiếp / Cuộc Họp):**
   - Bộ lọc **Mid-Side Biquad Vocal Cut** cắt êm `-14 dB` giọng gốc từ mili-giây **`32ms`**, phát cuốn chiếu `.infer_stream()` siêu nhanh.

## Cách Mở & Kiểm Chứng Tự Động

1. Nhấp đúp **`VibeDub.app`** (hoặc chạy `Mo_VibeDub.command`).
2. Nạp thư mục **`extension/`** vào trình duyệt nếu xem phim trên Web.

```bash
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_1_livetube_gems
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_router
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_lookahead
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v3_stress
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v2_features
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_pipeline_e2e
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_server_ws
```
