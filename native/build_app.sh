#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$ROOT_DIR/VibeDub.app"
MACOS_DIR="$APP_DIR/Contents/MacOS"
RES_DIR="$APP_DIR/Contents/Resources"

mkdir -p "$MACOS_DIR" "$RES_DIR"
if [ -f "$ROOT_DIR/native/AppIcon.icns" ]; then
  cp "$ROOT_DIR/native/AppIcon.icns" "$RES_DIR/AppIcon.icns"
fi

cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>vi</string>
    <key>CFBundleExecutable</key>
    <string>VibeDub</string>
    <key>CFBundleIdentifier</key>
    <string>com.vibedub.app</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>VibeDub</string>
    <key>CFBundleDisplayName</key>
    <string>VibeDub</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>3.1.0</string>
    <key>CFBundleVersion</key>
    <string>31</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.2</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSAudioCaptureUsageDescription</key>
    <string>VibeDub cần bắt âm thanh phim/video trên máy để dịch và lồng tiếng Việt trực tiếp (100% xử lý trên máy, không gửi đi đâu).</string>
    <key>NSScreenCaptureUsageDescription</key>
    <string>VibeDub cần quyền âm thanh hệ thống để lồng tiếng video từ trình duyệt và trình phát phim.</string>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
    </dict>
</dict>
</plist>
PLIST

echo "Compiling VibeDub native macOS app..."
swiftc \
  -O \
  -target arm64-apple-macosx14.2 \
  -framework AppKit \
  -framework AVFoundation \
  -framework CoreAudio \
  -framework WebKit \
  "$ROOT_DIR/native/VibeDubApp.swift" \
  -o "$MACOS_DIR/VibeDub"

# Ad-hoc codesign so macOS TCC remembers System Audio Recording permission cleanly
codesign --force --deep --sign - "$APP_DIR"

echo "Built successfully: $APP_DIR"
