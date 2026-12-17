#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PORT="${PORT:-8765}"
OPEN_BROWSER=0

for arg in "$@"; do
  case "$arg" in
    --open)
      OPEN_BROWSER=1
      ;;
    -h|--help)
      echo "Usage: ./start.sh [--open]"
      echo "Environment variables: PORT=8765"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

if [ ! -x ".venv/bin/python" ]; then
  echo "Setting up Python 3.12 virtual environment..."
  if [ ! -x ".tools/uv" ]; then
    mkdir -p .tools
    curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-apple-darwin.tar.gz \
      | tar -xz --strip-components=1 -C .tools
  fi
  ./.tools/uv sync --python 3.12
fi

URL="http://127.0.0.1:${PORT}"
echo "Starting JP -> 繁體中文 Live Translator at ${URL}"

if [ "$OPEN_BROWSER" -eq 1 ]; then
  (
    for _ in $(seq 1 60); do
      if curl -sf "${URL}/health" >/dev/null 2>&1; then
        open "${URL}"
        exit 0
      fi
      sleep 0.5
    done
  ) &
fi

exec .venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port "$PORT"
