# VibeDub — Dịch & Lồng Tiếng Phim Realtime (100% Free Local cho macOS)

Ứng dụng macOS native cho Apple Silicon giúp **dịch và lồng tiếng Việt có cảm xúc theo thời gian thực** cho **bất kỳ video/phim nào** trên máy bạn: YouTube, Netflix, bilibili, VK, trình duyệt web (Chrome, Safari, Firefox), trình phát local (VLC, IINA, QuickTime, MPV) hay bất kỳ app nào khác.

## Tính năng nổi bật

- **100% Miễn phí (0đ API, chạy local trên Apple Silicon M3):**
  - Nghe đa ngôn ngữ **Anh / Trung / Nhật / Nga** (tự động nhận diện hoặc khóa cứng ngôn ngữ) bằng `MLX Whisper` trên GPU Apple Metal (~0.3s/câu).
  - Giọng lồng tiếng Việt **giàu cảm xúc & chạy nhanh hơn thời gian thực** (`VieNeu-TTS v3 Realtime` mặc định + tùy chọn `VieNeu-TTS v3 Turbo 48kHz`) với nhiều giọng **Bắc / Trung / Nam** tự nhiên & kể chuyện, tự đổi giọng **Nam / Nữ theo giới tính diễn viên** và tùy chọn **Clone chất giọng diễn viên gốc**.
  - Tích hợp sẵn kết nối tới **VoiceStudio** (`http://127.0.0.1:3900` — OmniVoice / CosyVoice) và **Ollama Local** nếu bạn muốn dùng thêm.
- **Bắt âm thanh mọi nơi không cần cài driver ảo (không cần BlackHole):**
  - Dùng `CoreAudio Process Tap` native của macOS — tự động loại bỏ chính giọng lồng tiếng của VibeDub để **không bao giờ bị vọng tiếng (echo)**.
- **Auto-Ducking chuẩn rạp phim:**
  - Tự động hạ nhỏ âm lượng phim gốc (mặc định còn 25%) khi giọng Việt đang nói, rồi trả lại 100% trong cảnh hành động / nhạc nền.
- **Thanh phụ đề song ngữ nổi trên cả video Fullscreen:**
  - Nổi lên trên YouTube/Netflix/VLC/IINA toàn màn hình, khóa click-through không vướng chuột, mở khóa là kéo thả được vị trí tùy thích.

## Cách mở & dùng (3 bước siêu gọn)

1. **Mở ứng dụng:** Nhấp đúp vào **`VibeDub.app`** (hoặc nhấp đúp **`Mo_VibeDub.command`**).
2. **Chờ khoảng 15–25 giây lần đầu** để nạp xong mô hình AI vào RAM (nút vàng **Bắt đầu lồng tiếng** sẽ sáng lên).
3. **Mở bất kỳ phim/video nào** (web hoặc file trên máy) rồi bấm **▶ Bắt đầu lồng tiếng**.

> **Lưu ý lần đầu tiên trên macOS:**
> macOS sẽ hỏi quyền **Ghi âm thanh hệ thống (System Audio Recording Only)** cho `VibeDub`. Hãy bấm **Cho phép (Allow)** — hoặc vào *Cài đặt hệ thống → Quyền riêng tư & Bảo mật → Ghi âm thanh hệ thống* và bật `VibeDub` lên, sau đó mở lại app.

## Mẹo để nghe hay & khớp nhất

- **Biết trước ngôn ngữ phim?** Chọn thẳng nút `Anh`, `Trung`, `Nhật`, hoặc `Nga` thay vì `Tự động` — nhận diện sẽ nhanh và chính xác hơn nữa.
- **Chỉnh cảm xúc & xưng hô:**
  - Kéo thanh **Độ truyền cảm** (mặc định 100%, phim kịch tính có thể tăng lên 120–130%).
  - Trong **Tùy chọn nâng cao**, bạn có thể chọn văn phong xưng hô: *Tình cảm (Anh/Em)*, *Hành động (Tao/Mày)*, *Cổ trang (Ta/Ngươi)*.
- **Muốn bắt riêng 1 app** (không bị dính tiếng tin nhắn/thông báo từ app khác): bấm **↻ Quét lại** ở mục Nguồn âm thanh rồi chọn đúng `Google Chrome`, `Safari`, `VLC` hoặc `IINA`.
- **Muốn dùng thêm VoiceStudio (OmniVoice):** Cài `brew install --cask debpalash/tap/voicestudio`, mở VoiceStudio rồi chọn *VoiceStudio Local (:3900)* trong mục Nâng cao của VibeDub.

## Kiểm thử kỹ thuật

- Chạy test toàn bộ pipeline 4 ngôn ngữ (Anh / Trung / Nhật / Nga → lồng tiếng Việt 48kHz):
  ```bash
  HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_pipeline_e2e
  ```
- Chạy test server HTTP + WebSocket binary audio streaming:
  ```bash
  HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_server_ws
  ```
- Build lại ứng dụng native macOS sau khi sửa `native/VibeDubApp.swift`:
  ```bash
  bash native/build_app.sh
  ```
