# Kế Hoạch Triển Khai VibeDub v4.0 — Kiến Trúc Zero-Delay Đa Nguồn Hợp Nhất (`Single-Active Source Router`)

## 1. Mục Tiêu & Nguyên Tắc Cốt Lõi
Triệt tiêu hoàn toàn độ trễ cảm nhận về **`0.0 giây` (khớp miệng tức thì)** trên 98% nhu cầu xem video (Trình duyệt Web có/không có sub, File Local `.mp4/.mkv`, Link phim, App xem phim rời như `Phim 4K.app`, `IINA/MPV`), và kéo độ trễ Livestream trực tiếp xuống sàn vật lý **`~1.1 – 1.8 giây`** mà:
- **100% Miễn phí**, chạy mát nhẹ trong ngân sách **`< 2.2 GB RAM`** trên Apple M3 16GB (`macOS arm64`).
- **Tuyệt đối không nhiễu loạn chế độ**: Tại mọi thời điểm, bộ điều phối `SourceRouter` chỉ cho phép **đúng 1 nguồn đầu vào độc quyền** phát tiếng lồng, tự động tắt vòi thu trùng lặp và chỉ nạp mô hình AI tương ứng với chế độ đang chạy (`Lazy Model Loading`).
- **Giữ nguyên 1 nút bấm duy nhất trên UI**: Tự động nhận diện nguồn đang xem và hiển thị huy hiệu trạng thái (`🟢 Web Zero-Delay 0.0s` / `🟢 Cinema Player 0.0s` / `🟢 App Stream Sync 0.0s` / `⚡ Live Stream`).
- **Cổng cắm giọng nói mở sẵn (`Pluggable TTS Slot`)**: Toàn bộ đầu phát âm thanh đi qua `ExpressiveVietnameseTTS` độc lập, sẵn sàng gắn ngay **trick giọng nói free chất lượng cao** của người dùng mà không ảnh hưởng bất kỳ tầng đồng bộ hay phân vai nào.

---

## 2. Sơ Đồ Kiến Trúc Hợp Nhất (Không Chồng Chéo Nguồn)

```
                     ┌──────────────────────────────────────────────────┐
                     │     4 VÒI ĐẦU VÀO (CHỈ 1 VÒI ĐƯỢC CẦM QUYỀN)     │
                     └────────────────────────┬─────────────────────────┘
     [Ưu tiên 1]                              │                              [Ưu tiên 2]
┌─────────────────────────┐                   │                 ┌──────────────────────────────────┐
│ Cinema Player / MPV IPC │                   │                 │ Browser Extension (MV3)          │
│ • File .mkv/.mp4, Link  │                   │                 │ • Tầng A: Hút Sub + Stitcher     │
│ • Đầu đọc AI đi trước   │                   │                 │ • Tầng B: Hút MSE SourceBuffer   │
│   +12..15s (10x speed)  │                   ▼                 │   (.m3u8/.mp4) đi trước +10..25s │
│ • Tách kênh Center 5.1  │     ┌───────────────────────────┐   │ • WebAudio Mid-Side Vocal Cut    │
└────────────┬────────────┘     │ Single-Active SourceRouter│   └────────────────┬─────────────────┘
             └─────────────────►│ (Khóa độc quyền 1 nguồn + │◄───────────────────┘
                                │  Tự ngắt CoreAudio trùng) │
             ┌─────────────────►│                           │◄───────────────────┐
┌────────────┴────────────┐     └─────────────┬─────────────┘   ┌────────────────┴─────────────────┐
│ App Stream Sniffer      │                   │                 │ Live Clause-Streaming Fallback   │
│ (Phim 4K, MuMuPlayer)   │                   │                 │ (Livestream thật / Họp gọi)      │
│ • Bắt URL .m3u8 +12s    │                   ▼                 │ • Cắt giọng gốc tức thời 32ms    │
│ • Khóa sóng âm ±15ms    │     ┌───────────────────────────┐   │ • Chốt theo mệnh đề + Stream TTS │
└─────────────────────────┘     │ LÕI XỬ LÝ DÙNG CHUNG      │   └──────────────────────────────────┘
     [Ưu tiên 3]                │ 1. Phân vai x-vector ONNX │                [Ưu tiên 4]
                                │ 2. Dịch cụm 6-8 câu chuẩn │
                                │    ngữ cảnh & xưng hô     │
                                │ 3. Cổng TTS + Khớp nhịp   │
                                └───────────────────────────┘
```

---

## 3. Chi Tiết Các Hạng Mục Xây Dựng Theo Từng Giai Đoạn

### Giai đoạn 1 — Bộ Điều Phối Độc Quyền Nguồn (`SourceRouter`), Lõi Đọc Trước (`LookaheadEngine`) & Sửa Lỗi Ngược Pha Âm Lượng Gốc
1. **`vibedub/source_router.py` [MỚI]**:
   - Quản lý trạng thái nguồn đang hoạt động theo thứ tự ưu tiên cứng: `CINEMA_OR_MPV (1) > WEB_EXTENSION (2) > APP_HLS_SYNC (3) > LIVE_TAP (4)`.
   - Khi nguồn ưu tiên cao hơn kết nối (ví dụ tab Chrome có Extension đang phát video), tự động gửi lệnh về `VibeDubApp.swift` để **ngắt thu/ducking trùng trên PID của trình duyệt đó**, đảm bảo không bao giờ phát 2 tiếng chồng nhau.
   - Cơ chế `heartbeat` & `graceful fallback`: khi đóng tab web hoặc tắt Cinema Player, tự động trả về chế độ chờ sạch sẽ trong `<300ms` và dọn sạch hàng đợi cũ khi có sự kiện `seek` / `pause`.
2. **`vibedub/lookahead_engine.py` [MỚI]**:
   - Nhận các đoạn âm thanh tương lai (`[pts_start, pts_end, pcm_16k]`) hoặc cặp `(sub_cues + audio_slice)` đi trước vị trí chiếu `10–20 giây`.
   - Chạy `OnnxSpeakerEncoder` trên từng đoạn thoại tương lai để gán đúng nhân vật (`NV1 Nam`, `NV2 Nữ`, `NV3...`) và cảm xúc âm học thật **trước khi hình ảnh chiếu tới**.
   - Đóng gói kết quả thành hàng đợi gắn nhãn thời gian chuẩn (`ScheduledDubSegment(pts_start, pts_end, wav_48k, meta)`), phát ra loa đúng khoảnh khắc `playhead == pts_start` (**sai số `< 20ms`, độ trễ cảm nhận = `0.0s`**).
3. **`vibedub/translator.py` [NÂNG CẤP] — Dịch Ngữ Cảnh Theo Cụm (`Multi-Turn Sliding Batch`)**:
   - Khi chạy ở chế độ Lookahead (`+10–15s` thời gian dư): gom lô `5–8` câu hội thoại liên tiếp kèm nhãn vai (`[NV1 - Nam]`, `[NV2 - Nữ]`) để dịch nguyên mạch cảnh phim trong 1 lần gọi (~`120ms` cho cả 6 câu với Hedged Batch NMT, hoặc tùy chọn Local MLX LLM `<2.2GB` RAM có gắn mặt nạ `logit_bias` chặn 100% ký tự Hán/Kana rò rỉ).
   - Xử lý triệt để các câu tiếng Nhật lược chủ ngữ và từ đa nghĩa theo ngữ cảnh (như `好きな子` = *người mình thích* trong hội thoại tình cảm, giữ khóa chặt vai vế `Anh ↔ Em` xuyên suốt).
4. **`native/VibeDubApp.swift` [NÂNG CẤP] — Lọc Cắt Dải Giọng Gốc Tức Thời `32ms` (`Mid-Side Vocal Cut`)**:
   - Thay kiểu hạ âm lượng toàn dải bị trễ pha cũ bằng bộ lọc **Mid-Side Biquad Vocal Cut** cắt `-14 dB` riêng dải tần giọng nói ở kênh giữa (`Mid: 250Hz – 3.8kHz`) và giữ nguyên 100% nhạc nền/hiệu ứng ở kênh hai bên (`Side`) + dải trầm.
   - Ở chế độ Live Tap, kích hoạt cắt giọng gốc **ngay từ mili-giây `32ms` khi VAD phát hiện diễn viên mở miệng** (chấm dứt triệt để hiện tượng nghe tiếng ngoại ngữ to rồi vài giây sau nghe tiếng Việt nhại lại).
   - Thống nhất 1 đầu mối điều chỉnh tốc độ duy nhất (bỏ nhân đôi tốc độ giữa Python WSOLA và Swift `timePitch.rate`).

---

### Giai đoạn 2 — Browser Extension `VibeDub Web Zero-Delay` (Manifest V3 — Mọi Trang Web `0.0s Delay`)
1. **`extension/manifest.json`, `extension/background.js` [MỚI]**:
   - Kết nối WebSocket nội bộ siêu nhẹ tới `ws://127.0.0.1:18765/ws/web-lookahead`.
2. **`extension/page_hook.js` [MỚI] — Bắt Bộ Đệm `MediaSource` (`SourceBuffer.appendBuffer`) & Phụ Đề Gốc**:
   - **Nhánh có Sub (YouTube, Bilibili, Web có `.vtt/.srt`)**: Bắt track phụ đề + chạy **Bộ khâu câu (`Cue Stitcher`)** nối các mảnh auto-caption vụn thành câu hoàn chỉnh, đồng thời trích đoạn audio nhẹ đi trước `+12s` để `SpeakerTracker` gán đúng giọng Nam/Nữ từng nhân vật.
   - **Nhánh KHÔNG Sub / Hardsub (Web phim lậu, Anime, VK, JWPlayer, hls.js)**: Hook trực tiếp `SourceBuffer.prototype.appendBuffer` và `fetch/XHR` phân đoạn `.ts`/`.m4s`/`.mp4` để tóm ngay dữ liệu âm thanh tương lai (`t + 10s .. t + 25s`) nằm sẵn trong bộ đệm tự nhiên của trình duyệt — **không vẽ đè Canvas, không làm trễ hình, giữ nguyên 100% nút tua, phụ đề và Fullscreen gốc**.
3. **`extension/content_player_sync.js` [MỚI] — Đồng Bộ Khẩu Hình & WebAudio Vocal Cut**:
   - Khi vừa bấm Play ở giây đầu tiên (hoặc vừa kéo thanh tua sang đoạn mới chưa có đệm dịch), giữ `video.pause()` ngắn **`~1.2 – 1.6s`** hiện nhãn nhỏ *"Đang đồng bộ lồng tiếng..."*, ngay khi câu đầu tiên sẵn sàng thì nhả `video.play()` — từ đó chạy mượt **`0.0s delay`** đến hết phim.
   - Gắn `AudioContext` Mid-Side Vocal Cut trực tiếp lên thẻ `<video>` để dìm êm giọng gốc giữ nhạc phim stereo, phát câu lồng tiếng Việt khớp đúng `video.currentTime == pts_start`, dừng tức khắc `0ms` khi bấm Pause!

---

### Giai đoạn 3 — Rạp Chiếu Tích Hợp `VibeDub Cinema Player` (File Local `.mp4/.mkv` & Link Web) + Cầu Nối `IINA / MPV`
1. **`vibedub/cinema_scout.py` & `web/cinema.js` [MỚI]**:
   - Thêm tab **Rạp Chiếu Zero-Delay (`Cinema`)** ngay trên giao diện `VibeDub.app`: hỗ trợ kéo thả trực tiếp file phim local (`.mp4`, `.mkv`, `.webm`, `.mov`) hoặc dán bất kỳ link video nào (`YouTube`, `Bilibili`, `VK`, `.m3u8` qua `yt-dlp`).
   - **Đầu đọc AI Scout chạy trước `+15 giây`** (giải mã âm thanh tốc độ `10x` thời gian thực):
     - Nếu file `.mkv` có âm thanh vòm `5.1 / 7.1`: tự động tách riêng kênh `Center` (chứa lời thoại gốc) để nhận diện & hạ nhỏ, giữ nguyên **100% kênh Left / Right / Surround / LFE** (nhạc nền & tiếng nổ chuẩn rạp!).
     - Nếu phim `Stereo 2.0`: áp dụng lọc Mid-Side Vocal Cut chính xác theo khung thoại.
   - Đạt **`0.0s delay` khớp miệng tuyệt đối** từ câu đầu tiên đến cuối bộ phim.
2. **`integrations/vibedub_mpv.lua` & `vibedub/mpv_ipc.py` [MỚI]**:
   - Script Lua gọn nhẹ cho người dùng muốn mở bằng `IINA` hoặc `mpv`: đồng bộ `path`, `time-pos`, `pause` và `seek` qua Unix Socket để VibeDub đọc trước file trên ổ cứng `+12s` ngay từ giây `0.00s` (không mất đoạn đầu khi mở hoặc tua).

---

### Giai đoạn 4 — Bắt Luồng App Đóng (`Phim 4K.app` HLS Sync) & Nâng Cấp Lưới Dự Phòng Livestream (`Clause-Streaming`)
1. **`vibedub/stream_sniffer.py` & `vibedub/acoustic_sync.py` [MỚI]**:
   - Cung cấp cổng proxy/sniffer nội bộ tùy chọn (chỉ đọc URL playlist `.m3u8` / media stream khi người dùng xem trên các app đóng như `Phim 4K.app` hoặc `MuMuPlayer`), dùng `ffmpeg` tải trước phân đoạn `N+2, N+3` (`+12s`).
   - Dùng `AcousticSync` đối chiếu tương quan chéo (`cross-correlation`) đường bao năng lượng 0.5s từ `CoreAudio Tap` với luồng tải trước để khóa chặt đồng hồ phát `±15ms` và nhận biết tức thì (`<80ms`) khi người dùng bấm Pause hoặc Tua trên `Phim 4K.app`.
2. **Nâng Cấp Chế Độ Livestream Dự Phòng (`vibedub/tts_engine.py`, `vibedub/vad.py`, `vibedub/pipeline.py`)**:
   - Tích hợp phát cuốn chiếu từng mảnh (`VieNeu v3 Turbo .infer_stream()` với bộ lọc biquad trạng thái theo luồng, `TTFA ~120ms`, tự chuyển nhanh sang `V3Nano` khi `backlog >= 2`).
   - Chốt ngắt câu thông minh theo mệnh đề ngữ nghĩa (`Clause-Streaming`) và gộp lượt ngắn thay vì xóa câu trong hàng đợi khi xem Livestream trực tiếp.
   - Giữ sạch cổng `ExpressiveVietnameseTTS.register_backend()` để lắp **trick giọng nói free** ngay khi người dùng cung cấp.

---

## 4. Kế Hoạch Kiểm Chứng Tự Động & Thực Chiến
1. **Kiểm chứng Không Nhiễu Chế Độ (`tests/test_v4_router.py`)**:
   - Giả lập mở đồng thời Extension Web + CoreAudio Tap + Cinema Player → xác nhận `SourceRouter` khóa độc quyền đúng 1 nguồn ưu tiên cao nhất, tự ngắt nguồn thấp hơn, `0` câu bị phát đúp, và giải phóng sạch khi đóng nguồn hoặc bấm Tua (`seek`).
2. **Kiểm chứng Độ Trễ Cảm Nhận `0.0s` (`tests/test_v4_lookahead.py`)**:
   - Đẩy luồng video thực tế (`f2FlKi3GNvQ` + hội thoại tiếng Nhật 8 lượt có BGM) qua `LookaheadEngine` (`MSE SourceBuffer` / `Cinema Scout`): đo sai số thời điểm phát tiếng Việt so với mốc mở miệng gốc **`|T_dub_play - PTS_speech_start| < 35ms` (`0.0s perceived delay`)**, đúng 100% nhân vật Nam/Nữ và đúng vai vế `Anh ↔ Em`.
3. **Kiểm chứng Hồi Quy Toàn Bộ Suite Cũ & Ngân Sách RAM**:
   - Chạy pass 100% cả `tests.test_v3_stress`, `tests.test_v2_features`, `tests.test_pipeline_e2e`, `tests.test_server_ws`, đo mức chiếm dụng RAM thực tế của tiến trình Python `< 2.2 GB`, build sạch `VibeDub.app` và đóng gói sẵn thư mục `extension/` để nạp 1-click vào trình duyệt.

---

## 5. Điểm Chờ Xác Nhận Trước Khi Triển Khai
1. Bạn duyệt triển khai theo đúng lộ trình 4 giai đoạn hợp nhất trên chưa?
2. Bạn muốn chia sẻ luôn **trick tạo giọng nói free cực hay** ngay bây giờ để tích hợp thẳng vào Giai đoạn 1–4 luôn, hay để hoàn tất khung Zero-Delay 4 giai đoạn xong mới cắm trick giọng vào sau?
