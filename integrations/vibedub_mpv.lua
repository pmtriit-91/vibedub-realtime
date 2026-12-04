-- integrations/vibedub_mpv.lua — VibeDub v4.0 Zero-Delay Bridge for IINA & mpv
-- Cách cài: Chép file này vào ~/.config/mpv/scripts/vibedub_mpv.lua
-- (hoặc trong IINA -> Settings -> Advanced -> Use config directory ~/.config/mpv)

local mp = require("mp")
local utils = require("mp.utils")

local VIBEDUB_API = "http://127.0.0.1:18765/api/mpv/sync"
local IPC_SOCK = "/tmp/vibedub-mpv.sock"
local enabled = true
local vocal_cut_applied = false
local last_push = 0.0

-- Tự động mở Unix IPC socket nếu người dùng chưa cấu hình sẵn trong mpv.conf
if mp.get_property("input-ipc-server", "") == "" then
    mp.set_property("input-ipc-server", IPC_SOCK)
end

local function apply_mid_side_vocal_cut(on)
    if on and not vocal_cut_applied then
        mp.commandv("af", "remove", "@vibedub")
        mp.commandv("af", "add", "@vibedub:lavfi=[stereotools=mlev=0.28:slev=1.0]")
        vocal_cut_applied = true
    elseif (not on) and vocal_cut_applied then
        mp.commandv("af", "remove", "@vibedub")
        vocal_cut_applied = false
    end
end

local function post_sync(event_name)
    if not enabled then return end
    local path = mp.get_property("path")
    if not path or path == "" then return end
    if not string.match(path, "^https?://") then
        path = utils.join_path(mp.get_property("working-directory", ""), path)
    end

    local payload = utils.format_json({
        event = event_name,
        path = path,
        socket_path = mp.get_property("input-ipc-server", IPC_SOCK),
        time_pos = mp.get_property_number("time-pos", 0.0),
        paused = mp.get_property_bool("pause", false),
        speed = mp.get_property_number("speed", 1.0),
    })

    mp.command_native_async({
        name = "subprocess",
        playback_only = false,
        capture_stdout = false,
        capture_stderr = false,
        args = {
            "curl", "-sS", "--max-time", "0.8",
            "-X", "POST",
            "-H", "Content-Type: application/json",
            "-d", payload,
            VIBEDUB_API,
        },
    }, function() end)
end

mp.register_event("file-loaded", function()
    apply_mid_side_vocal_cut(true)
    mp.osd_message("🟢 VibeDub Zero-Delay (+12s) đã kết nối", 2.5)
    post_sync("file-loaded")
end)

mp.register_event("seek", function()
    post_sync("seek")
end)

mp.observe_property("pause", "bool", function(_, _)
    post_sync("pause")
end)

mp.observe_property("speed", "number", function(_, _)
    post_sync("speed")
end)

mp.observe_property("time-pos", "number", function(_, val)
    if not val then return end
    local now = mp.get_time()
    if (now - last_push) >= 0.45 then
        last_push = now
        post_sync("tick")
    end
end)

-- Giữ nhịp heartbeat nhẹ mỗi 1.2s ngay cả khi đang Pause để không mất bộ đệm đọc trước +12s
mp.add_periodic_timer(1.2, function()
    if enabled and mp.get_property_bool("pause", false) then
        post_sync("tick")
    end
end)

mp.register_event("shutdown", function()
    post_sync("shutdown")
end)

-- Phím tắt Ctrl+d trong IINA / mpv để bật/tắt nhanh lồng tiếng VibeDub
mp.add_key_binding("Ctrl+d", "vibedub-toggle", function()
    enabled = not enabled
    if enabled then
        apply_mid_side_vocal_cut(true)
        mp.osd_message("🟢 VibeDub Zero-Delay: BẬT", 2.0)
        post_sync("file-loaded")
    else
        post_sync("shutdown")
        apply_mid_side_vocal_cut(false)
        mp.osd_message("⚪ VibeDub Zero-Delay: TẮT", 2.0)
    end
end)
