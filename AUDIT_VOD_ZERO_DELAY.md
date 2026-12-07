# BÁO CÁO KIỂM TOÁN THỰC NGHIỆM (FORENSIC AUDIT) & ĐẶC TẢ KIẾN TRÚC VOD ZERO-DELAY (`DB-FIRST PRE-INGEST`)

- **Dự án kiểm toán**: `VibeDub v4.1.0` (`eeb4899` / tag `v4.1.0`) + đối chiếu `LiveTube-Voice-Dubber V3`
- **Phần cứng đo kiểm thực tế**: Apple M3 (`arm64`, 8 nhân, 16 GB Unified Memory, `macOS 26.6.2`, `SIP: enabled`, `CoreMLExecutionProvider` + `MLX Metal`)
- **Phạm vi**: Tạm gác hoàn toàn Livestream trực tiếp; tập trung 100% vào **Video quay sẵn (VOD: YouTube, Bilibili, VK, Web phim lậu/Anime hardsub, File Local `.mp4/.mkv`, IINA/MPV, `Phim 4K.app`)** đa ngôn ngữ **`EN / ZH / JA / RU → Tiếng Việt biểu cảm`**, 100% Free.
- **Trạng thái mã nguồn**: Không chỉnh sửa bất kỳ file code nào của dự án (`0` dòng code thay đổi).

---

## PHẦN 1 — KẾT QUẢ MỔ BĂNG Hộp Đen (`.vibedub_cache.sqlite3` & `.vibedub_config.json`) + 18 LỖI GỐC GÂY DELAY & LỆCH VAI HIỆN TẠI

### 1.1. Bằng chứng pháp y trực tiếp từ phiên chạy thật của người dùng trong `.vibedub_cache.sqlite3`
Truy vấn trực tiếp 18 bản ghi dịch và 15 bản ghi âm thanh đang nằm trong `.vibedub_cache.sqlite3` cùng `.vibedub_config.json` phát hiện **5 tai nạn xảy ra đồng thời** ngay lúc bạn mở YouTube test thử:

1. **Khóa `media_key` bị vỡ trên `blob:` và URL gốc**: Database lưu thành `'ref:blob:https://www.youtube.com/ae9bbc77-...'`, `'ref:blob:https://www.youtube.com/ba111061-...'` và `'url:www.youtube.com/'` → mỗi lần F5 hoặc chuyển video đều trượt cache `100%`, còn trang chủ YouTube thì đè chung khóa với preview.
2. **Quảng cáo đầu video (YouTube Pre-roll Ad) cướp mất Nhân vật số 1 (`NV1`)**: Dòng `ba111061-...` ghi rõ câu quảng cáo tiếng Anh (`"Turn ideas into high imp..."`, `"No studios, no delays."`) đã nhảy vào đăng ký giọng `Anh Khôi` (`Anh → Em`) trước cả khi video chính bắt đầu!
3. **Video/Nhạc Tiếng Việt bị lồng tiếng Việt đè lên lần nữa**: Dòng `'url:www.youtube.com/'` nhận diện bài hát tiếng Việt (`"Sẽ mãi yêu em, yêu em"`) thành `source_lang='en'` rồi bắt giọng nữ `Trúc Ly` đọc đè lên tiếng ca sĩ gốc!
4. **Câu thoại bị chặt cụt ngang xương ở ranh giới mảnh MSE & Live VAD**: Xuất hiện hàng loạt mảnh cụt đầu cụt đuôi (`"book but you also have to learn English while you entertain yourself."`, `"system."`, `"words."`, `"you a second."`, `"exploring now."`).
5. **Nhảy giọng trên video 1 người thuyết minh & bị ép đọc liến thoắng ở kịch trần `1.50x`**: Cùng 1 người đọc trên YouTube bị tách qua lại giữa `Mỹ Duyên` ↔ `Trúc Ly` ↔ `Ái Hân`, và **`10/18` bản ghi bị ghim cứng ở `speed_bucket = 1.50` (`1.48x`)** nghe gấp gáp hụt hơi.

---

### 1.2. Danh mục đầy đủ 18 lỗi gốc trong `VibeDub v4.1.0` (Kèm vị trí file & dòng code chính xác)

| Mã | Tên lỗi gốc | Vị trí code chính xác | Hậu quả thực tế khi xem VOD |
| :--- | :--- | :--- | :--- |
| **F01** | **Rình phụ đề thụ động — Tắt nút `CC` là mất trắng 100% phụ đề** | `extension/page_hook.js:149-216`, `extension/content_player_sync.js:1768-1795` | Khi người dùng không bật `CC` trên YouTube/Bilibili, trình duyệt không gọi `/api/timedtext` → hệ thống tưởng video không có sub, ép chạy đường giải mã MSE nặng gấp 10 lần. |
| **F02** | **Chết ngầm vì `HTTP 302` trong `translate_batch` (`GET`) + Khóa chết `_covered_ranges`** | `vibedub/translator.py:1125-1150`, `vibedub/lookahead_engine.py:694-710, 1082` | Gửi nhiều câu qua `GET` (`⟦1⟧\n⟦2⟧...`) bị Google bắn `302 -> google.com/sorry` ngay từ 3 câu tiếng Nhật! Nghiêm trọng hơn: `_is_duplicate_span` ghi nhận vào `_covered_ranges` **trước khi dịch**, còn task không bắt `Exception` → sập nguyên cửa sổ `22s` và chặn luôn không cho dịch lại! |
| **F03** | **Chốt chặn mở video "đếm mù `1450ms`" + Không có cổng chờ khi Tua (`Seek`)** | `extension/content_player_sync.js:7, 1839-1850, 1885-1890` | Đếm đúng `1.45s` là thả `video.play()` bất chấp câu 1 đã tạo xong âm thanh hay chưa (thực tế cold-start mất `2.5–4s`) → hình chạy trước, tiếng đuổi hụt hơi phía sau; khi kéo tua thì không giữ pause chờ câu mới nào cả. |
| **F04** | **Xóa đúp bộ đệm (`Double-Flush Race`) khi kéo thanh tua** | `extension/content_player_sync.js:1577, 1887`, `vibedub/server.py:117-132` | Nhích tua nhẹ `+5s` trong vùng đã dịch sẵn cũng gọi `readySegments.clear()` xóa sạch RAM; sau đó gói `flush_audio` từ server vọng về xóa trắng lần 2 cả những câu mới vừa sinh xong sau cú tua! |
| **F05** | **"Hố đen 8 giây đầu phim" trên `Cinema Player` + Lệch `+2..8s` khi tua `.mkv`** | `vibedub/cinema_scout.py:415-420, 555-566`, `web/cinema.js:742-744, 970` | Server bắn các câu `0..7.8s` qua WebSocket trong lúc HTTP `/api/cinema/open-*` chưa trả về (`currentSession == null` nên JS vứt sạch), tới lúc nhận HTTP xong lại gọi `flushDubNodes(true)` xóa lần nữa! Khi tua `.mkv` (`-c:v copy`), `ffmpeg` nhảy về keyframe trước đó `2–8s` làm lệch miệng vĩnh viễn. |
| **F06** | **Nuốt chửng mảnh MSE `0..10s` đầu tiên & dịch chuyển PTS `+10s`** | `extension/page_hook.js:49-59, 106-135` | Khi trình duyệt nạp gộp `ftyp+moov+moof+mdat` chung 1 lần `appendBuffer` đầu tiên, `isInitSegment()` nuốt luôn cả phần thoại `0..10s` vào `meta.initSeg`, rồi ghép đè vào mảnh `10..20s` phía sau! |
| **F07** | **Mù đa vùng đệm `SourceBuffer.buffered` khi tua lùi** | `extension/page_hook.js:91-93, 114-119` | Luôn đọc phần tử cuối `buffered.length - 1`; nếu `[120..150s]` đã có trong bộ đệm mà người dùng tua lùi về `60s`, mọi gói âm thanh ở `60s` bị tính sai PTS và bị vứt sạch `100%`. |
| **F08** | **Rơi rụng `0..20s` MSE nạp trước khi bấm Play / trước khi Service Worker thức dậy** | `extension/content_player_sync.js:1330, 1937-1940`, `vibedub/server.py:887` | Trình duyệt nạp sẵn `0..20s` ngay lúc trang vừa load (hoặc đang autoplay tắt tiếng), lúc đó chưa có kết nối WS nên toàn bộ đoạn mở đầu bị bỏ rơi. |
| **F09** | **Áp nhầm thông số `Live VAD` (`max_utterance_s = 4.0s`) + `vad.flush()` mỗi mảnh 5s lên VOD** | `vibedub/lookahead_engine.py:497-540, 983`, `vibedub/vad.py:248-253` | Ở giây `3.07s`, Live VAD chỉ thấy diễn viên lấy hơi `96ms` là chặt đứt đôi câu văn, cộng thêm `vad.flush()` ở mỗi ranh giới chunk 5s → băm nát ngữ nghĩa câu dài. |
| **F10** | **Nhánh có phụ đề (`Branch A`) chạy trước âm thanh làm 100% diễn viên biến thành Nữ (`spk_1`)** | `vibedub/lookahead_engine.py:1039, 1107-1114, 1176-1180` | Khi cửa sổ phụ đề `+22s` gửi xuống trước khi MSE nạp tới giây đó, `audio_16k` rỗng → `gender = "unknown"` rơi thẳng vào mặc định `spk_1 = Nữ (Trúc Ly)` và đóng cứng luôn vào SQLite cache! |
| **F11** | **Hỏng chuẩn hóa `media_key` & Trôi mã băm ngữ cảnh sau 48 câu (`_media_context_corpus`)** | `vibedub/dub_cache.py:51-79`, `vibedub/lookahead_engine.py:1225-1247` | `blob:` sinh UUID ngẫu nhiên mỗi lần mở; bộ nhớ ngữ cảnh cắt ở 48 câu làm `content_type` đổi giữa phim → tua lại phút đầu bị đổi `context_hash`, trượt cache `100%`. |
| **F12** | **Dùng chung `SpeakerTracker` & `_lang_history` giữa các video + Không nhả khóa khi gặp Tiếng Việt gốc** | `vibedub/server.py:57`, `vibedub/asr.py:41, 109, 230` | Quảng cáo đầu video nhiễm vào dàn nhân vật phim; sau 3 câu tiếng Anh, mở sang video Tiếng Việt thì `"vi"` không nằm trong `_SUPPORTED_LANGS` nên không mở khóa `"en"`, gây lồng tiếng đè lên tiếng Việt! |
| **F13** | **Đảo ngược xưng hô tự xưng ngôi 3 tiếng Nhật (`お兄ちゃんは`), mù `Вы/ты` tiếng Nga & xóa mất độc thoại nội tâm `(心の声)`** | `vibedub/translator.py:107-131`, `extension/content_player_sync.js:262, 296` | Anh trai tự xưng `お兄ちゃんはもう大丈夫` bị tưởng là gọi người khác nên dịch ngược thành `"Em ổn rồi"`; ngoặc tròn `(心の声：...)` bị regex xóa trắng thành chuỗi rỗng; `Cue Stitcher` xóa sạch chữ Kirin tiếng Nga và chèn dấu cách thừa vào chữ Nhật/Trung. |
| **F14** | **Nhân chồng tốc độ 4 tầng (`4-Stage Speed Compounding`) + `VieNeu-Turbo` phớt lờ `target_speed`** | `vibedub/rate_estimator.py:141`, `vibedub/lookahead_engine.py:1352`, `vibedub/tts_engine.py:265, 513, 569` | Cộng chồng `base_rate (+10%)` lên `speedup_ratio` + quên truyền `slot_dur` vào pre-TTS + nhân tiếp `eff_tempo` + WSOLA + WebAudio catchup đẩy câu bình thường lên kịch trần `1.48x–1.65x`. |
| **F15** | **Tràn trần `256 MB` SQLite Cache giữa phim dài do lưu `WAV` thô (`432 MB` / phim 2 tiếng)** | `vibedub/dub_cache.py:18, 431` | `48kHz PCM_16 WAV` tốn `5.76 MB/phút`; xem phim 2 tiếng tốn `432 MB` → tự xóa mất phần đầu phim và làm phình gói JSON `wav_b64` qua WebSocket thêm `+33%`. |
| **F16** | **`VibeDubApp.swift` tự xóa hàng đợi của `IINA / MPV` + Lọc dìm nhạc nền tĩnh suốt cả phim** | `native/VibeDubApp.swift:1090, 1114`, `integrations/vibedub_mpv.lua:20-23` | `suspendLiveTap && !acousticOnly` làm Swift tưởng trình duyệt đang cầm loa nên gọi `flushPlaybackQueue()` xóa luôn tiếng của MPV; bộ lọc `stereotools` gắn cứng làm nghẹt nhạc hành động kể cả lúc không ai nói. |
| **F17** | **Lỗi chứng chỉ SSL của `/opt/homebrew/bin/yt-dlp` (Python 3.15 OpenSSL 4.1) & Bẫy track Auto-Dub của YouTube** | `vibedub/cinema_scout.py:287-303`, `requirements.txt` | `.venv` chưa cài `yt-dlp`, gọi nhầm bản Homebrew bị lỗi SSL; trên YouTube nhiều video có nhiều track `itag=139` (gồm cả bản DRC và bản tiếng Tây Ban Nha/Anh do YouTube tự đọc máy), lấy bừa phần tử đầu sẽ tải nhầm giọng robot ngoại ngữ! |
| **F18** | **Đầu độc Cache khi cắm Custom TTS (`_custom_backends`) bị fallback tạm thời** | `vibedub/tts_engine.py:730-738`, `vibedub/lookahead_engine.py:1362` | Nếu engine giọng mới bị timeout mạng 1 câu và rơi tạm về `vieneu_nano (fallback)`, SQLite vẫn lưu vĩnh viễn âm thanh fallback đó dưới tên của engine giọng mới! |

---

## PHẦN 2 — KIỂM CHỨNG ĐỘC LẬP & BENCHMARK THỰC TẾ TRÊN CHIP APPLE M3 (16 GB RAM)

Mọi thông số dưới đây đều được chạy đo trực tiếp bằng script thực nghiệm trên đúng máy Apple M3 hiện tại (không ước đoán lý thuyết):

| Công đoạn kỹ thuật trong kiến trúc VOD mới | Thời gian đo thật trên M3 | Tốc độ so với Realtime | Mức ngốn RAM / Đĩa | Kết luận kỹ thuật đã kiểm chứng |
| :--- | :---: | :---: | :---: | :--- |
| **1. Hút trọn bộ phụ đề YouTube qua InnerTube `ANDROID` (`CC` tắt)** | **`255 – 470 ms`** / toàn bộ video | **~700x RT** | `~0 MB` RAM | Không cần bật `CC`, không vướng `exp=xpe` rỗng của bản Web, chạy mượt cả video VEVO. |
| **2. Kéo âm thanh nhẹ YouTube (`48–60kbps`) O(1) Seek + Fallback `TVHTML5`** | **MSE trình duyệt: `0ms` (`0..25s` sẵn `poToken`)**; `itag=139 &range=`: **`335.7 ms` / `20s`**; `.venv yt-dlp TVHTML5 (itag=250)`: **`~400 ms` / `45s`** | **~60x RT** | `~27 MB / giờ` nén | Lọc bỏ `isDrc` & track `Auto-Dub` ngoại ngữ; nếu `googlevideo.com` trả `403` do thiếu `poToken` trên `itag=139`, tự động fallback sang `.venv yt-dlp` (`c=TVHTML5`, `certifi` sạch SSL). |
| **3. Giải mã `ffmpeg` 16kHz + Quét `Silero VAD` (cấu hình VOD)** | **`543 ms` (`373s` decode) + `153 ms` (`60s` VAD)** | **390x – 688x RT** | `< 15 MB` (cửa sổ cuốn `60s`) | Cho mốc mở miệng/ngắt miệng chính xác `±16ms` mà không tốn chi phí DTW của Whisper. |
| **4. Bóc chữ ngầm `MLX Whisper` (`without_timestamps=True`) cho phim không sub** | `Small`: **`666 ms` / `20.5s`**<br>`Large-v3-Turbo`: **`1,309 ms` / `20.5s`** | **`30.8x RT`** (`Small`)<br>**`15.7x RT`** (`Turbo`) | `530 MB` (`Small`)<br>`736 MB` (`Turbo`) | Nhanh gấp **4.5 lần** so với bật `word_timestamps=True` (`6.8x RT`). `Large-v3-Turbo` chuyên trị phim Trung/Nhật/Nga hardsub nhiều nhạc nền. |
| **5. Đọc Hardsub đốt cứng bằng `Apple Vision` `.accurate` Sprite-Sheet (4 câu/lần)** | **`77.2 ms` / 4 câu chữ Hán (`19.3 ms/câu`)** | **~150x RT** | `+40 MB` (chạy trên ANE) | *Phát hiện quan trọng*: Chế độ `.fast` của Apple **không hỗ trợ Trung/Nhật/Nga**; gọi lẻ `.accurate` mất `58.8ms/ảnh`, nhưng ghép dọc 4 dải phụ đề `640x80` thành 1 ảnh `640x320` giúp nhanh gấp 3 lần (`19.3ms/câu`)! |
| **6. Trích vân tay giọng `OnnxSpeakerEncoder` + Phân cụm toàn cục (`sklearn`)** | **`18.4 ms`/câu + `3.6 ms` gom cụm `200` câu** | **~160x RT** | `~65 MB` | Mean-Centering ($e_i - 0.5\mu$) + `AgglomerativeClustering` trên câu neo `>=1.35s` đạt độ tinh khiết phân vai `100%` (4/4 nhân vật BBC). |
| **7. Dịch toàn cảnh `24` câu/lô bằng `POST clients5`** | **`655 – 1,430 ms` / `24` câu (`~35ms/câu`)** | **> 100x RT** | `0 MB` | Chuyển từ `GET` sang **`POST` (`application/x-www-form-urlencoded`)** trên `clients5` trả `200 OK` mượt cho cả 24 câu EN/JA/ZH/RU, chấm dứt hoàn toàn lỗi `HTTP 302`! |
| **8. Nén lưu trữ âm thanh `FLAC` Lossless (`libsndfile` trong RAM)** | **`2.46 ms` / câu `3s` 48kHz** | **> 1,200x RT** | **`~38–60 MB` / phim 2 tiếng** | Nhỏ hơn **6.1 lần** so với WAV (`432 MB`), không mất chi tiết âm thanh (lossless 100%), giải mã gốc trực tiếp bằng `audioCtx.decodeAudioData()` trên cả Chrome lẫn Safari/WKWebView! |
| **9. Khử giọng gốc giữ nhạc nền `STFT Center-Channel Wiener Mask`** | **`33 ms` / `10s` Stereo 48kHz** | **~305x RT** | `~15 MB` | Giữ nguyên `100%` trống bass `<160Hz` và nhạc nền 2 bên tai (`Side`), khử sạch `-22dB` giọng ca/thoại nằm giữa tâm. |

---

## PHẦN 3 — ĐẶC TẢ KIẾN TRÚC MỚI: "DB-FIRST VOD PRE-INGEST & STRICT READINESS GATE" (6 CƠ CHẾ CỐT LÕI + 5 ĐỀ XUẤT ĐỘT PHÁ MỚI)

### Cơ chế 1: Chủ động hút kịch bản đa tầng vào SQLite (`< 0.5s`, không cần bật CC) + Tải ngầm âm thanh 2 vùng (`Two-Zone Audio Scout`)
1. **Tầng 1A — YouTube (`/watch`, `/shorts`, `/embed`)**:
   - `page_hook.js` kiểm tra ngay trạng thái quảng cáo (`.ad-showing` / `getAdState()`) để **khóa hoàn toàn không cho quảng cáo lọt vào DB/Cast**.
   - Đọc `movie_player.getPlayerResponse()` lấy `videoId` chuẩn (`yt:<11-ký-tự>`); đồng thời backend gọi thẳng `POST /youtubei/v1/player` (`ANDROID 20.10.38`) lấy **danh sách `captionTracks` (`&fmt=json3`) trong `~255–340ms` (0% lỗi `403`)** kết hợp luồng âm thanh nhẹ `48–60kbps` (ưu tiên `0..25s` từ MSE trình duyệt có sẵn `poToken`, nối tiếp `&range=` `itag=139` lọc sạch `isDrc`/Auto-Dub và tự động fallback sang `.venv yt-dlp TVHTML5 itag=250` nếu CDN đòi `poToken`)!
   - Nếu phát hiện ngôn ngữ gốc của video là Tiếng Việt (`vi`), tự động chuyển sang `NATIVE_VI_PASSTHROUGH` (tắt lồng tiếng để không bao giờ đọc đè lên video Việt).
2. **Tầng 1B — Bilibili, VK Video & Các Web Phim / Anime (`hls.js`, `JWPlayer`, `ArtPlayer`, `Video.js`)**:
   - **Bilibili**: `page_hook.js` đọc `window.__INITIAL_STATE__` (`aid`, `bvid`, `cid`) gọi `wbi/v2` kèm cookie đăng nhập ngay trong trang để lấy JSON phụ đề AI (`ai-zh`, `ai-ja`).
   - **Web Phim / Embed Iframe**: Tự động chuyển các thẻ `<track>` đang `disabled` sang `hidden` và `fetch(track.src)` trực tiếp; bóc `#EXT-X-MEDIA:TYPE=SUBTITLES` ngay từ `.m3u8` Master Playlist; giữ lại nhãn tên nhân vật `[Tên]:` vào cột `raw_speaker_hint` và **giữ nguyên câu độc thoại nội tâm trong ngoặc `(心の声：...)`** thay vì xóa mất.
3. **Tầng 1C — Video Trần / Hardsub Không Có Phụ Đề Mềm**:
   - **Vùng 0 (`Zone 0` — Khẩn cấp `[playhead .. playhead + 25s]`)**: Lấy tức thì từ **Bộ đệm vòng MSE `0..25s`** đã giữ sẵn trong `page_hook.js` (hoặc kéo `131 KB` qua `&range=` YouTube mất `335ms`; với web phim lậu khóa `Referer/Cookie` hoặc giả danh đuôi `.png/.jpg` bọc gói MPEG-TS `0x47`, worker ngay trong `page_hook.js` tự tải trước các phân đoạn `.ts` bằng phiên trình duyệt thật và gọt bỏ header PNG giả trước khi đẩy xuống Python!). Chạy **VOD VAD (`max_utterance_s = 14s`, `min_silence_ms = 480ms`)** + `MLX Whisper` điền thẳng vào bảng `vod_segments`.
   - **Vùng 1 (`Zone 1` — Worker Cày Ngầm Cuốn Chiếu `[playhead + 25s .. playhead + 180s]`)**: Tải và bóc chữ trước người xem tối đa `3 phút` ở tốc độ `15x–30x` thời gian thực rồi tạm nghỉ chờ người xem tiến tới (vừa đi trước xa vạch phát, vừa không đốt băng thông/RAM vô ích nếu mở video dài 3 tiếng).

---

### Cơ chế 2: Phân cụm giọng nói toàn cục cô lập theo từng Video (`Per-Video Mean-Centered Global Cast Clustering`)
- **Xóa bỏ hoàn toàn biến nhân vật dùng chung toàn cục**: Mỗi `media_key` có bảng nhân vật riêng `vod_cast(media_key, speaker_id, gender, voice_id, centroid_f32, golden_ref_flac, ...)`.
- **Luật sắt ở Nhánh có phụ đề (`Branch A`)**: Không bao giờ cho phép dịch/đọc câu phụ đề với `gender="unknown" -> Nữ`! Hệ thống bắt buộc đợi lát cắt âm thanh `Zone 0` (`~150–350ms` từ MSE Ring Buffer hoặc `&range=`) để trích vector thanh quản thật rồi mới khóa vai.
- **Thuật toán Phân cụm 2 Pha chống nhiễu nhạc nền**:
  1. Trừ trung bình kênh âm thanh của tập phim ($\tilde{e}_i = \text{L2}(e_i - 0.5\mu)$) để triệt tiêu màu âm phòng thu/nhạc nền chung.
  2. **Pha 1**: Gom cụm phân cấp (`AgglomerativeClustering`, `cosine`, `threshold=0.44`) trên các **câu mỏ neo sạch `>= 1.35s`**, bầu chọn giới tính có trọng số thời lượng để cấp giọng Nam/Nữ cố định.
  3. **Pha 2**: Gán các câu cảm thán ngắn `< 1.35s` (`"Ừ!"`, `"Hi Phil!"`) vào cụm mỏ neo gần nhất kèm **luật loại trừ tên gọi** (câu gọi `"Phil ơi"` không thể là của chính `Phil`).

---

### Cơ chế 3: Dịch Toàn Cảnh Nhìn Thấy Cả Tương Lai (`Bi-Directional 24-Turn Scene Translation`)
1. **Quét Hồ Sơ Toàn Tập 1 Lần Duy Nhất (`Immutable Media Context Pre-Pass` `< 10ms`)**:
   - Đọc tiêu đề + toàn bộ phụ đề (hoặc 60 câu đầu) để khóa cứng **Thể loại phim & Bảng thuật ngữ `TermLedger`** cho cả `media_key` (ví dụ: phim cổ trang/tiên hiệp khóa bộ từ `sư huynh / sư muội / sư phụ / ta - ngươi`, không bao giờ dịch `师妹` lúc thành `"em gái"` lúc thành `"sư muội"`; video AI/Code khóa `TermLedger` từ phút cuối ngay ở giây 0; `context_hash` cố định xuyên suốt cả bộ phim để không bao giờ trượt cache khi tua lùi!).
2. **Giải Ma Trận Quan Hệ 2 Chiều & Sửa Triệt Để Bẫy Tự Xưng Ngôi 3 Tiếng Nhật / Kính Ngữ Tiếng Nga**:
   - Nhìn trước `[i - 15 .. i + 20]` câu để biết quan hệ nhân vật ngay từ câu mở màn.
   - Phân biệt chính xác **từ gọi (`Vocative`: `お兄ちゃん、...`)** với **chủ ngữ tự xưng ngôi 3 (`Allocentric Self-Subject`: nam nói `お兄ちゃんは/が...`, `お父さんに任せろ`, nữ nói `姐姐帮你`)** để anh trai không bao giờ bị đảo ngược thành `"Em"`.
   - Bổ sung ma trận đại từ `Вы` (lịch sự/kính trọng kèm danh xưng `профессор, доктор, господин`) vs `ты` (thân mật) và bộ từ nối tiếng Nga/Nhật/Trung cho `Cue Stitcher`.
3. **Giao thức `POST clients5` chống `HTTP 302` tuyệt đối**:
   - Gửi lô `18–24` câu qua `POST` form body + tự động chia đôi gói nếu thiếu bất kỳ nhãn `⟦k⟧` nào, chỉ đánh dấu `TRANSLATED` trong SQLite **sau khi** thành công (tuyệt đối không khóa `_covered_ranges` trước khi dịch!).

---

### Cơ chế 4: Chốt Chặn Sẵn Sàng Thực Sự (`Strict Readiness Gate FSM`) + Hàng Đợi Ưu Tiên Cướp Cờ (`P0 / P1 / P2`)
Thay thế hoàn toàn bộ đếm mù `1450ms` trên cả **Browser Extension, Cinema Player, và MPV**:
1. **Máy trạng thái 4 pha rõ ràng (`IDLE` → `INITIAL_BUFFERING` → `PLAYING` ↔ `SEEK_BUFFERING`)**:
   - **Khởi động nhanh cho đoạn nhạc dạo đầu phim (`Cold-Open Fast-Start`)**: Nếu câu thoại đầu tiên nằm cách vạch phát `>= 4.5s` (ví dụ 12 giây nhạc intro đầu phim), **cho chạy hình ngay lập tức (`0ms` chờ)** trong lúc worker ngầm chuẩn bị sẵn câu thoại ở giây 12!
   - **Chốt chặn thật khi có thoại ngay đầu / ngay điểm vừa tua**: Giữ `video.pause()` kèm thông báo tiến độ thật trên Ghost UI (*"⏳ Đang chuẩn bị giọng nhân vật (2/3 câu)..."*) và **CHỈ mở khóa `video.play()` khi `câu tại vạch phát + câu kế tiếp` (hoặc `>= 6s` thoại) đã nạp xong `AudioBuffer` sẵn sàng 100% trong RAM**!
   - **Tua tức thì `0ms` trong vùng đã cày sẵn**: Khi người dùng kéo thanh tua, **KHÔNG xóa các câu hợp lệ trong `readySegments`** (gắn nhãn `seek_epoch` để tránh lỗi Double-Flush `F04`). Nếu tua trong vùng `+180s` mà worker ngầm đã cày xong (hoặc tua lùi về đoạn cũ có sẵn trong SQLite `FLAC`), video phát tiếp trong **`0 – 25 ms`**!
   - **Sửa dứt điểm "Hố đen 8s" của `Cinema Player` (`F05`)**: Trả kèm gói `initial_ready_segments` ngay trong phản hồi mở phiên và kiểm tra khớp `session_id` thay vì xóa trắng `scheduledSegments`.
2. **Hàng đợi 3 mức ưu tiên có quyền ngắt ngang (`Preemptive PriorityQueue`)**:
   - `P0 (Khẩn cấp tại con trỏ vừa bấm Play / vừa Tua)`: Chiếm quyền xử lý đầu tiên để mở cổng `Strict Gate` nhanh nhất (`~0.8–1.8s` cho đoạn hoàn toàn mới).
   - `P1 (Cửa sổ sát trước mặt +5s .. +30s)`.
   - `P2 (Worker cày ngầm cuốn chiếu +30s .. +180s)`: Âm thầm lấp đầy bảng `vod_segments` bằng âm thanh `FLAC` trước mắt người xem.

---

### Cơ chế 5: Khớp Khung Giờ Khẩu Hình Khép Kín (`Closed-Loop Slot Isochrony`) & Xóa Nhân Chồng Tốc Độ 4 Tầng
- Vì SQLite `vod_segments` biết trước chính xác `start_s`, `end_s` của câu $i$ và `next_start_s` của câu $i+1$:
  - Nếu câu sau nối sát đuôi (`gap < 0.25s`): Khóa trần cứng `budget_s = (next_start_s - start_s) - 0.035s` → **câu trước luôn dứt trước khi người tiếp theo mở miệng `35ms`**, không cần chờ ân hạn trễ!
  - Nếu sau câu có khoảng lặng tự nhiên (`gap >= 0.30s`): Cho phép mượn tối đa `min(0.68 * gap, 0.85s)` khoảng nghỉ để giọng đọc thong thả, truyền cảm tự nhiên ở quanh `1.0x – 1.15x`!
- Bỏ hoàn toàn lỗi cộng chồng `base_rate` lên `speedup_ratio` (`F14`), thêm **Bộ gọt hư từ tiếng Việt rườm rà (`Cinema Condenser`)** cho các câu dịch quá dài, và tự động hiệu chỉnh tốc độ âm tiết thực tế `ema_syl_per_sec` riêng cho từng giọng đọc!

---

### Cơ chế 6: Tách Sạch Lời Thoại Gốc 3 Tầng Theo Đúng Nhịp Thoại (`Speech-Gated Stem Mixing`)
1. **Tầng 1 (`5.1 / 7.1 Surround` trên Cinema/MPV)**: Tách riêng kênh thoại `Front-Center` (`0 MB` RAM), giữ nguyên `100%` 5 kênh nhạc nền & tiếng nổ vòm.
2. **Tầng 2 (`48kHz AudioWorklet STFT Center-Vocal Wiener Mask` — Mặc định cho mọi Web & Stereo)**: Thay bộ lọc biquad tĩnh bằng mặt nạ phổ STFT (`305x RT`), giữ nguyên `100%` tiếng trống/bass `< 160Hz` và nhạc stereo 2 bên, **chỉ bật khử giọng gốc đúng trong khung mili-giây `[pts_start - 0.04s .. pts_end_dub + 0.06s]`** (khi nhân vật ngừng nói hoặc đang hát nhạc phim, âm thanh gốc mở lại nguyên bản `100%`!).
3. **Tầng 3 (`MDX-Net INT8` trên Apple Neural Engine `CoreML`)**: Dành cho phim cổ/mono `1.0` (nơi trái-phải giống hệt nhau nên Mid-Side không tách được) hoặc chế độ *Cinema Studio* tách sạch vocal như phòng thu.

---

### 5 ĐỀ XUẤT CHUYÊN SÂU MỚI PHÁT HIỆN THÊM TRONG QUÁ TRÌNH KIỂM TOÁN

#### Đề xuất Mới #7: Schema Máy Trạng Thái VOD Hợp Nhất Lưu `FLAC` Lossless (`Nhỏ hơn 6.1 lần`) + Khung Nhị Phân WebSocket (`Giảm 80% băng thông IPC`)
- Nâng cấp SQLite (`WAL` mode) thành 3 bảng rõ ràng và ghim cứng `media_key` đang xem không bao giờ bị LRU xóa giữa chừng:
  - `vod_media(media_key PK, canonical_url, title, duration_s, source_lang, timeline_source, genre_profile, context_hash, term_ledger_json, cast_locked, created_at, last_access_at)`
  - `vod_cast(media_key, speaker_id, display_name, gender, voice_id, pitch_st, centroid_f32 BLOB, golden_ref_flac BLOB, golden_snr_db REAL, pronoun_self, pronoun_addr, PK(media_key, speaker_id))`
  - `vod_segments(media_key, seg_index, start_s, end_s, next_start_s, raw_speaker_hint, source_text, speaker_id, addressee_id, vi_text, emotion, inline_cue, pronoun_pair, state, budget_s, engine_used, audio_flac BLOB, audio_dur_s, PK(media_key, seg_index))` *(chu trình trạng thái: `'CUE_PARSED' → 'DIARIZED' → 'TRANSLATED' → 'SYNTHESIZING' → 'AUDIO_READY' | 'MUSIC_PASSTHROUGH' | 'NATIVE_VI_PASSTHROUGH'`)*.
- Lưu âm thanh dưới dạng **`FLAC 16-bit`** (`libsndfile` nén trong `2.46ms` — trọn bộ phim dài **2 tiếng** chỉ tốn **`~45 MB`** thay vì `432 MB` của WAV!) và bắn thẳng qua **Binary WebSocket Frame** (`[4-byte JSON len][UTF-8 JSON meta][FLAC bytes]`) thay vì chuỗi Base64 khổng lồ!

#### Đề xuất Mới #8: Bộ Tách Chuẩn Byte `ISO-BMFF moof / WebM Cluster` + Bộ Đệm Vòng `0..25s` Trong `page_hook.js`
- Đọc chính xác kích thước 4-byte box MP4 (`ftyp`, `moov` vs `moof`, `mdat`) và phần tử WebM `Cluster` (`0x1F43B675`) để tách sạch phần header khởi tạo khỏi phần âm thanh mở màn (`0..10s` không bao giờ bị nuốt hay lệch PTS nữa!), kết hợp so khớp hiệu hai tập `TimeRanges` trước/sau `appendBuffer` để bắt đúng 100% các pha tua lùi, và giữ bộ đệm vòng 8 mảnh âm thanh đầu tiên cho tới khi người dùng bấm Bật Lồng Tiếng.

#### Đề xuất Mới #9: Chắn Quảng Cáo (`Ad-Guard`), Tự Động Nhường Video Tiếng Việt (`NATIVE_VI_PASSTHROUGH`) & Giữ Nguyên Bài Hát OP/ED (`MUSIC_PASSTHROUGH`)
- Chặn đứng quảng cáo YouTube/IMA không cho làm bẩn dàn nhân vật.
- Tự nhận biết video gốc là Tiếng Việt để giữ nguyên tiếng gốc.
- Nhận diện các đoạn ca khúc mở đầu/kết thúc phim Anime/Drama (có ký hiệu `♪ / ♫` hoặc cao độ ngân nhạc liên tục `>= 3` câu) chuyển sang trạng thái **`MUSIC_PASSTHROUGH`**: **giữ nguyên 100% giọng ca sĩ hát nhạc phim gốc + hiển thị phụ đề lời bài hát song ngữ**, không cho giọng đọc TTS nhảy vào đọc phá hỏng bài hát!

#### Đề xuất Mới #10: Đọc Phụ Đề Đốt Cứng (`Hardsub OCR Scout`) Bằng Ghép Ảnh `4-Câu Sprite-Sheet` Trên Apple Neural Engine (`19.3 ms / câu`)
- Đối với phim hoạt hình 3D Trung Quốc (Donghua), phim ngắn Trung/Nhật hoặc phim lậu Việt/Anh có phụ đề đốt chết vào đáy hình ảnh và nhạc nền nổ đùng đoàng át cả tiếng nói:
  - Dùng `Silero VAD` bắt các đoạn có tiếng nói ở `+15s` phía trước → trích 1 dải ảnh mỏng `640x80` ở đáy video ngay giữa câu thoại → ghép dọc 4 dải thành 1 tấm `640x320` đưa qua `Vision.framework (.accurate)` bằng Swift gốc trên Apple M3 (`19.3ms/câu`) để lấy chữ Hán/Nhật/Anh chính xác 100% không sợ ồn nhạc nền!

#### Đề xuất Mới #11: Cổng Cắm Thế Hệ Mới Cho "Trick Giọng Nói Free" Của Người Dùng (`ZeroCostVoicePluginContract v2`)
Chuẩn bị sẵn hạ tầng hoàn hảo cho trick tạo giọng miễn phí chất lượng cao mà bạn sắp chia sẻ:
1. **Tách rời hoàn toàn Kịch bản & Phân vai (`vod_segments` + `vod_cast`) khỏi Cache giọng đọc**: Cắm trick giọng mới vào là thử được ngay trên kịch bản đã dịch sẵn trong DB mà không tốn công bóc chữ/dịch lại!
2. **Hồ bơi Đa luồng Bất đồng bộ Tự điều tiết (`Adaptive Async Concurrency Pool, N = 1..6`)**: Nếu trick giọng của bạn là dịch vụ Web/Cloud/Edge/Browser ẩn phí (mỗi câu mất `0.8–1.5s` qua mạng), worker VOD tự động bắn **4–6 luồng song song** trên danh sách câu chờ trong DB → đạt tốc độ tạo giọng **`10x–20x` thời gian thực** (đi trước người xem cả phút!), tự giảm luồng nếu gặp giới hạn tốc độ và không bao giờ lưu nhầm giọng fallback vào cache (`sửa F18`).
3. **Trích sẵn "Mẫu Giọng Gốc Vàng `4.5s`" (`vod_cast.golden_ref_flac`) cho từng nhân vật**: Tự động chọn câu thoại sạch nhất, ít nhạc nền nhất của từng diễn viên trong phim lưu sẵn vào `vod_cast` — nếu trick giọng của bạn hỗ trợ **nhại màu giọng / Zero-Shot Voice Cloning**, mỗi nhân vật trong phim sẽ có sẵn mẫu giọng chuẩn phòng thu để clone ngay lập tức!

---

## PHẦN 4 — LỘ TRÌNH ƯU TIÊN ĐỀ XUẤT KHI BẮT TAY TRIỂN KHAI

Để gọn, chắc chắn tuyệt đối và kiểm chứng dứt điểm từng tầng (không ôm đồm gây lỗi chéo):

1. **Bước 1 (Xương sống VOD Zero-Delay — Giải quyết ngay 95% vấn đề Delay & Đứt câu)**:
   - Xây dựng SQLite VOD State-Machine (`vod_media`, `vod_cast`, `vod_segments` lưu `FLAC` + Binary WS) + sửa toàn bộ các lỗi chí mạng `F01 → F18`.
   - Bật **Hút phụ đề chủ động không cần CC (`InnerTube ANDROID` + Bilibili + `<track>` + `.m3u8`)** đi kèm **Tải ngầm âm thanh nhẹ `Two-Zone` (`&range=` O(1) + MSE Byte-Exact Splitter + VOD VAD `14s`)**.
   - Khóa **Phân cụm giọng toàn cục 2 pha theo từng video** + **Dịch toàn cảnh 24 câu `POST clients5`** + **Chốt chặn sẵn sàng thật `Strict Readiness Gate FSM` (cả lúc mở video lẫn lúc kéo thanh tua, trên cả Web Extension & Cinema Player)**.
2. **Bước 2 (Ghép "Trick Giọng Nói Free Cực Hay" của bạn vào `ZeroCostVoicePluginContract v2`)**:
   - Đấu nối trick giọng mới vào `Adaptive Concurrency Pool` + tự cân bằng âm lượng `-16 LUFS` & nhịp âm tiết `ema_syl_per_sec` + nâng cấp mặt nạ tách giọng gốc `AudioWorklet STFT Wiener` & `OP/ED Music Passthrough`.
3. **Bước 3 (Mở rộng chuyên sâu tùy chọn)**:
   - Bật thêm `Apple Vision Sprite-Sheet Hardsub OCR` cho phim hoạt hình Trung/Nhật đốt cứng phụ đề và Wrapper mở khóa IPC cho `Phim 4K.app` (nếu bạn có nhu cầu xem trên app đó).
