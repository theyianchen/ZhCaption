#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

REBUILD=0
TARGET_DIR=""

for arg in "$@"; do
    case "$arg" in
        --rebuild)
            REBUILD=1
            ;;
        -h|--help)
            echo "Usage: $0 [--rebuild] [INSTALL_DIR]"
            echo "  --rebuild     Force rebuild of build/ZhCaption.app before installing"
            echo "  INSTALL_DIR   Destination folder (default: /Applications)"
            exit 0
            ;;
        *)
            if [[ -z "$TARGET_DIR" ]]; then
                TARGET_DIR="$arg"
            else
                echo "Unexpected argument: $arg" >&2
                exit 1
            fi
            ;;
    esac
done

TARGET_DIR="${TARGET_DIR:-/Applications}"
SRC_APP="$ROOT_DIR/build/ZhCaption.app"

if [[ "$REBUILD" -eq 1 || ! -d "$SRC_APP" ]]; then
    "$SCRIPT_DIR/build_app.sh"
fi

APP_SUPPORT_DIR="$HOME/Library/Application Support/LiveTranslator"
mkdir -p "$APP_SUPPORT_DIR"
printf '%s\n' "$ROOT_DIR" > "$APP_SUPPORT_DIR/project_dir"
echo "Saved project directory to $APP_SUPPORT_DIR/project_dir"

mkdir -p "$TARGET_DIR"
DEST_APP="${TARGET_DIR%/}/ZhCaption.app"

rm -rf "$DEST_APP"
ditto "$SRC_APP" "$DEST_APP"

if ! codesign --verify --deep --strict "$DEST_APP" >/dev/null 2>&1; then
    SIGN_IDENTITY="${CODESIGN_IDENTITY:-}"
    if [[ -z "$SIGN_IDENTITY" ]]; then
        if security find-identity -v -p codesigning 2>/dev/null | grep -Fq '"LiveTranslator Dev"'; then
            SIGN_IDENTITY="LiveTranslator Dev"
        else
            SIGN_IDENTITY="-"
        fi
    fi
    echo "Re-signing $DEST_APP with identity: $SIGN_IDENTITY"
    codesign --force --deep --sign "$SIGN_IDENTITY" "$DEST_APP"
fi

codesign --verify --deep --strict "$DEST_APP"
touch "$DEST_APP"
echo "Installed and verified: $DEST_APP"
