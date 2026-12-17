#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

echo "Building LiveTranslatorApp (release)..."
swift build -c release --package-path macos

BIN_DIR="$(swift build -c release --package-path macos --show-bin-path)"
BIN_PATH="$BIN_DIR/LiveTranslatorApp"
if [[ ! -x "$BIN_PATH" ]]; then
    echo "Error: compiled binary not found at $BIN_PATH" >&2
    exit 1
fi

APP_BUNDLE="$ROOT_DIR/build/ZhCaption.app"
CONTENTS_DIR="$APP_BUNDLE/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"
ICON_SRC="$ROOT_DIR/macos/Resources/AppIcon.icns"
ICON_PNG_SRC="$ROOT_DIR/macos/Resources/AppIcon.png"

if [[ ! -f "$ICON_SRC" ]]; then
    echo "Error: app icon not found at $ICON_SRC" >&2
    exit 1
fi

rm -rf "$ROOT_DIR/build/LiveTranslator.app" "$APP_BUNDLE"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

cp "$BIN_PATH" "$MACOS_DIR/LiveTranslatorApp"
chmod +x "$MACOS_DIR/LiveTranslatorApp"
cp "$ICON_SRC" "$RESOURCES_DIR/AppIcon.icns"
if [[ -f "$ICON_PNG_SRC" ]]; then
    cp "$ICON_PNG_SRC" "$RESOURCES_DIR/AppIcon.png"
fi

cat > "$CONTENTS_DIR/Info.plist" << 'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>ZhCaption</string>
    <key>CFBundleExecutable</key>
    <string>LiveTranslatorApp</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.jplivetranslator.app</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>ZhCaption</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.2</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSAudioCaptureUsageDescription</key>
    <string>ZhCaption captures system or app audio locally to transcribe and translate speech into live subtitles.</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>ZhCaption captures microphone audio when Microphone or Mix Microphone is enabled.</string>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
    </dict>
</dict>
</plist>
PLIST

SIGN_IDENTITY="${CODESIGN_IDENTITY:-}"
if [[ -z "$SIGN_IDENTITY" ]]; then
    if security find-identity -v -p codesigning 2>/dev/null | grep -Fq '"LiveTranslator Dev"'; then
        SIGN_IDENTITY="LiveTranslator Dev"
    else
        SIGN_IDENTITY="-"
    fi
fi

echo "Code signing $APP_BUNDLE with identity: $SIGN_IDENTITY"
codesign --force --deep --sign "$SIGN_IDENTITY" "$APP_BUNDLE"

echo "Verifying code signature..."
codesign --verify --deep --strict "$APP_BUNDLE"
touch "$APP_BUNDLE"

echo "Successfully built and signed: $APP_BUNDLE"
