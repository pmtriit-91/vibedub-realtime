# VibeDub v3 — Dịch & Lồng Tiếng Phim Realtime (100% Free Local cho macOS)

Ứng dụng macOS native cho Apple Silicon giúp **dịch theo ngữ cảnh, bám từng nhân vật và lồng tiếng Việt có cảm xúc theo thời gian thực** cho **bất kỳ video/phim nào** trên máy bạn: YouTube, Netflix, bilibili, VK, trình duyệt web (Chrome, Safari, Firefox), trình phát local (VLC, IINA, QuickTime, MPV) hay bất kỳ app nào khác.

## Điểm nâng cấp lớn ở bản v3

- **Giảm độ trễ cực mạnh (từ ~2.5s xuống chỉ ~0.5–1.0s):**
  - CoreAudio Process Tap truyền âm thanh mỗi **32ms** (giảm 4 lần so với v1).
  - Silero VAD thích ứng tách câu siêu nhạy (**200–240ms**), chạy song song **Nghe (MLX Whisper GPU) + Nhận diện giọng nhân vật (ONNX CPU)** và chồng tầng với **Dịch + Tạo giọng**.
  - DSP cảm xúc in-memory (`SciPy + libsoxr` ~2ms thay vì gọi subprocess FFmpeg 90ms) + `VieNeu-TTS v3 Realtime` (~125ms/câu).
  - Có sẵn 3 nút tốc độ ngay màn hình chính: **⚡ Siêu tốc (~0.5–0.7s)** · **⚖ Cân bằng (~1.0s)** · **🎯 Chính xác cao**.
- **Bám sát từng nhân vật — Không bao giờ nhảy giọng ông A sang bà B:**
  - Tự động trích xuất dấu vân tay giọng nói neural 192 chiều (`speaker_encoder.onnx`) kết hợp khóa giới tính nghiêm ngặt.
  - Mỗi nhân vật (`NV1`, `NV2`, `NV3`...) được ghim **1 giọng Việt riêng cố định xuyên suốt phim** (không còn đổi giọng khi thay đổi cảm xúc).
  - **Bảng Dàn nhân vật & Ghim giọng trực tiếp:** Đổi tên nhân vật, bấm đổi giới tính `♂/♀`, chọn giọng Việt ghim riêng, khóa xưng hô riêng, nghe thử giọng, gộp 2 nhân vật nếu AI tách nhầm, hoặc bấm **↺ Phim mới** khi đổi phim.
- **Dịch thoại phim tự nhiên, đặc biệt chuẩn tiếng Nhật & nhất quán vai vế:**
  - Tự động nhận diện vai vế từ thoại gốc (`お兄ちゃん`, `先輩`, `俺/私`, `哥哥`, `姐姐`...) và **khóa cặp xưng hô đối ứng xuyên suốt** (`Anh ↔ Em`, `Chị ↔ Em`, `Mình ↔ Cậu`, `Tao ↔ Mày`, `Con ↔ Bố/Mẹ`), không còn nhảy loạn giữa *anh-em / tôi-bạn / cậu-mình*.
  - Xử lý chuẩn thành ngữ khẩu ngữ phim Nhật (`ふざけるな`, `お疲れ様`, `大丈夫か`, `嘘だろ`, `君のことが好き`...) và bảo vệ cụm từ tiếng Việt (`bạn thân`, `một mình`, `chúng tôi`, `anh ấy`...).

## Cách mở & dùng (3 bước siêu gọn)

1. **Mở ứng dụng:** Nhấp đúp vào **`VibeDub.app`** (hoặc **`Mo_VibeDub.command`**).
2. **Chờ khoảng 5–10 giây** để nạp AI vào RAM (nút vàng **Bắt đầu lồng tiếng** sẽ sáng lên).
3. **Mở bất kỳ phim/video nào** rồi bấm **▶ Bắt đầu lồng tiếng**.

> **Lưu ý lần đầu trên macOS:**
> Nếu macOS hỏi quyền **Ghi âm thanh hệ thống (System Audio Recording Only)** cho `VibeDub`, hãy bấm **Cho phép (Allow)** trong *Cài đặt hệ thống → Quyền riêng tư & Bảo mật → Ghi âm thanh hệ thống*, sau đó mở lại app.

## Mẹo để nghe hay, nhanh & chuẩn nhất

- **Muốn phản hồi nhanh nhất:** Chọn nút **⚡ Siêu tốc** và chọn đúng ngôn ngữ phim (`Nhật`, `Anh`, `Trung`, hoặc `Nga`) thay vì `Tự động`.
- **Phim tình cảm / Anime có vai vế rõ ràng (ví dụ Anh - Em):** Chọn mục **Vai vế xưng hô xuyên suốt phim → 💑 Anh ↔ Em** (VibeDub v2 tự động đảo đúng chiều: nhân vật Nam xưng **Anh - Em**, nhân vật Nữ xưng **Em - Anh**!). Hoặc khóa xưng hô riêng từng nhân vật ngay trong khung **🎭 Dàn nhân vật & Ghim giọng**.
- **Đổi sang tập / bộ phim khác:** Bấm nút **↺ Phim mới** ở góc trên bên phải để làm mới danh sách nhân vật và vai vế.

## Kiểm thử kỹ thuật

```bash
# Kiểm thử chịu tải thực tế v3 (1 người không nhảy giọng khi có nhạc nền OST, 3 nhân vật tách chuẩn, 8 lượt Nhật lược chủ ngữ)
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v3_stress

# Kiểm thử tính năng khóa đại từ, hội thoại tiếng Nhật nhiều lượt & Cast API
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_v2_features

# Kiểm thử 4 ngôn ngữ (Anh / Trung / Nhật / Nga -> lồng tiếng Việt 48kHz)
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_pipeline_e2e

# Kiểm thử server HTTP + WebSocket binary audio streaming
HF_HUB_DISABLE_XET=1 .venv/bin/python -m tests.test_server_ws

# Build lại ứng dụng native macOS sau khi sửa native/VibeDubApp.swift
bash native/build_app.sh
```
