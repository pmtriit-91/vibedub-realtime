# VibeDub v5.0 — Trục DB-First VOD Zero-Delay & Giọng Studio 48kHz (100% Free Local cho macOS)

Hệ thống dịch bối cảnh thông minh, gom nhân vật toàn cục và lồng tiếng Việt chuẩn phòng thu **48kHz Studio** trên Apple Silicon (`macOS arm64`, RAM thực đo **`~1.18 GB` < `2.2 GB`**) với kiến trúc **DB-First VOD Zero-Delay (`0.0 giây` độ trễ cảm nhận)** + tích hợp thẳng **CIT Voice Studio Bridge**.

## Điểm Mới Đột Phá Trên Bản v5.0 (Bước 1)

1. **Giọng Đọc Phòng Thu Pure 48kHz Studio + Cầu Nối `CIT Voice Studio`:**
   - Mặc định dùng **`VieNeu-TTS v3 Turbo (int8 ONNX 48kHz)`** khởi động offline siêu nhanh, giữ nguyên dải tần trong trẻo (bỏ toàn bộ bộ lọc low-pass / kéo pitch / `tanh` gây méo tiếng) và bỏ hẳn cơ chế tự hạ cấp xuống Nano giữa chừng làm đổi giọng nhân vật.
   - Mở khóa trọn bộ **25 giọng VieNeu-TTS v3 Turbo** (**14 Nam + 11 Nữ** đủ 3 miền **Bắc · Trung · Nam**: *Hải Đăng, Adam bựa, Trúc Ly, Thiện Minh, Thiền Tâm Đức, Ngọc Huyền, Quang Sơn, Ngọc Trân...*), tự động đồng bộ nóng giọng custom từ `CIT Voice Studio` (`custom_voices_v3_turbo.json`) và hỗ trợ **Clone giọng diễn viên Zero-Disk** ngay trong RAM.
   - Tích hợp 3 mô-đun phòng thu chuẩn Apache-2.0 từ CIT Voice Studio: **WSOLA kéo giãn thời gian chuẩn `0.000s` (`0.85x..1.45x`)**, **Từ điển phát âm nóng `pronunciation-dict.json`** (đọc mượt `AI`, `API`, `FBI`, `CEO` mà không làm bẩn chữ phụ đề hiển thị), và **Nhịp nghỉ `[nghỉ Ns]` + cảm xúc SDH** (`[laughs]/(笑い)` → `[cười]`, `[sighs]/(ため息)` → `[thở dài]`, `[clears throat]/(咳払い)` → `[hắng giọng]`).
   - Hỗ trợ tùy chọn **`Blaze AI v3-Turbo-d3 (fp32)`** trong mục *Tùy chọn nâng cao* (chỉ tải `521MB` khi bạn chủ động chọn).
2. **Trục DB-First VOD SQLite (`FLAC` Không Nén Hao) & Khung WebSocket Nhị Phân:**
   - Quản lý trạng thái từng câu phim trong SQLite WAL (`vod_media`, `vod_cast`, `vod_segments`), nén âm thanh bằng **FLAC lossless** (nhỏ hơn WAV ~3.5–6 lần), ghim chặt phim đang xem không bị xóa nhầm bộ đệm khi tua (`F15`), và gửi âm thanh qua **Binary WebSocket** không phình base64.
3. **Chủ Động Lấy Phụ Đề Không Cần Bật CC (`F01`/`F17`) + Bảo Vệ Quảng Cáo, Video Việt & Nhạc OP/ED:**
   - Chủ động trích xuất phụ đề & luồng âm thanh gốc từ **YouTube InnerTube**, **Bilibili (`wbi/v2`)**, **VK**, DOM `<track>`, và playlist **HLS `.m3u8`** (tự bóc header giả `.png/.jpg` trước gói MPEG-TS `0x47`) ngay cả khi người xem chưa bật nút CC.
   - **Ad-Guard** tự tạm ngưng khi YouTube chạy quảng cáo; **Native-VI Passthrough** tự bỏ qua video tiếng Việt gốc; **Music Passthrough** giữ nguyên giọng ca sĩ hát nhạc mở đầu/kết phim (`♪ ... ♪`) và chỉ hiện phụ đề.
4. **Cổng Sẵn Sàng 4 Trạng Thái (`Strict Readiness Gate FSM`) & Gom Nhân Vật Toàn Cục (`F02`–`F18`):**
   - Thay thế thời gian chờ cứng `1450ms` bằng máy trạng thái thông minh (vào phim tức thì khi mở đầu không thoại `>= 4.5s`, tua trong vùng đã đệm không khựng `0ms`, chống xóa nhầm hàng đợi khi tua).
   - Gom nhóm giọng nhân vật theo từng phim riêng biệt (`AgglomerativeClustering` Mean-Centered + loại trừ câu gọi tên ngắn *"Hi Phil!"*), dịch theo lô 20 câu bằng HTTP `POST clients5`, chuẩn hóa xưng hô Nhật (`お兄ちゃんは`), kiếm hiệp (`师兄/师妹/师父`), Nga (`Вы/ты`), giữ trọn câu độc thoại nội tâm `(心の声：...)`, sửa triệt để tua phim `.mkv` và chống macOS App Nap bóp xung CPU.

## Cách Mở & Nâng Cấp Nhanh

1. Nhấp đúp **`VibeDub.app`** (hoặc chạy `bash native/build_app.sh && open VibeDub.app`).
2. Vào `chrome://extensions` → bấm **Reload ↻** trên **VibeDub Web Zero-Delay** (hoặc **Load unpacked** thư mục **`extension/`** nếu cài mới).
3. *(Tùy chọn)* Chép bản mới `integrations/vibedub_mpv.lua` vào `~/.config/mpv/scripts/` để dùng bộ lọc giọng **động** (chỉ tách thoại lúc nhân vật nói, không làm đục nhạc nền).

## Bộ Kiểm Thử Tự Động (100% Im Lặng)

```bash
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v5_vod_backbone
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_1_livetube_gems
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_router
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v4_lookahead
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v3_stress
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v2_features
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_pipeline_e2e
VIBEDUB_CONFIG_FILE=/tmp/vibedub_clean_cfg.json HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_server_ws
```
