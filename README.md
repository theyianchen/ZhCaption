# JP → 繁體中文 Live Transcript（Apple Silicon 即時語音翻譯字幕）

[繁體中文介紹（台灣）](#繁體中文介紹) · [本機建置與安裝](#本機建置與安裝) · [English Overview](#english-overview) · [Models & Licenses](#models--third-party-licenses)

---

<a id="繁體中文介紹"></a>
## 繁體中文介紹

這是一款專為 **Apple Silicon Mac（M 系列晶片）** 打造的**100% 本機離線、免費開源**即時語音辨識與**台灣繁體中文翻譯字幕**工具，特別針對日文直播、YouTube 影片、Vlog、動畫影劇與線上會議調校（也支援英文、韓文、中文等多語辨識與自動偵測）。

所有語音偵測（Silero VAD）、語音轉文字（Cohere Transcribe 2 / Whisper）與翻譯模型（Qwen3 MLX）都在你的 Mac 上透過 Apple Metal 執行，**完全不上傳音訊、不依賴 Google 翻譯、也不必註冊或登入 Hugging Face**。如果你想追求更高的雲端翻譯品質，也可以在設定中選用自己的 **Gemini API Key**（僅保存在記憶體中，不會寫入硬碟）。

### 主要特色

- **純本機運作、零隱私外洩：** 預設完全離線執行，無需任何付費訂閱或外部免費翻譯爬蟲；僅在選擇 Gemini API 並填入自己的金鑰時才會連線至 Google Gemini。
- **兩種使用方式（皆可從原始碼本機建置）：**
  1. **原生 macOS 選單列 App（`ZhCaption.app`）：** 直接透過 CoreAudio Process Tap 擷取指定 App 或系統音訊（免裝虛擬音效卡），並提供無邊框、可穿透點擊（Click-through）的透明浮動字幕視窗，看全螢幕影片也不搶焦點。
  2. **Chrome 網頁版（`http://127.0.0.1:8765`）：** 透過瀏覽器擷取單一 Chrome 分頁音訊或麥克風，並支援原生 macOS 透明浮動字幕視窗或瀏覽器 Picture-in-Picture。
- **台灣用語優先：** 內建專屬翻譯提示詞，自動將常見詞彙轉換為台灣習慣的繁體中文（如「影片」、「直播」、「軟體」、「品質」、「頻道」），並支援即時逐字串流輸出與語意子句合併（Clause Refinement），避免長句被切得零零碎碎。
- **可切換本機模型與情境預設：** 支援 **Cohere Transcribe 2 Nano / 2B** 與 **Whisper Large v3 Turbo** 語音模型，搭配 **Qwen3-4B / Qwen3.5-9B / Qwen3-14B** 翻譯模型，並提供 Casual（直播/YouTube）、Drama（日劇/動畫）與 Meeting（會議/教學）預設參數。

---

<a id="本機建置與安裝"></a>
## 本機建置與安裝

### 系統需求

- **硬體：** Apple Silicon Mac（`arm64`，M1 / M2 / M3 / M4 系列；建議 16 GB 以上統一記憶體，執行 9B/14B 模型建議 24 GB+）。
- **作業系統：**
  - 網頁版：macOS + Google Chrome。
  - 原生 macOS App（`ZhCaption.app`）：**macOS 14.2 Sonoma 或更新版本**，並安裝 Xcode Command Line Tools（若尚未安裝請先執行 `xcode-select --install`）。
- **磁碟空間：** 首次啟動時會自動從 Hugging Face 下載預設模型至 `~/.cache/huggingface`（`cohere-transcribe-2.0-nano-8bit` 約 0.5 GB、`Qwen3-4B-Instruct-2507-4bit` 約 2.3 GB）。

### 1. 取得原始碼並啟動網頁版

```bash
git clone https://github.com/<your-username>/jp-live-translator.git
cd jp-live-translator
./start.sh --open
```

`start.sh` 會自動下載 arm64 版 `uv` 至 `.tools/uv`、建立 Python 3.12 虛擬環境 `.venv`、安裝所有套件並開啟 **http://127.0.0.1:8765**。

#### 網頁版擷取 Chrome 分頁音訊步驟

1. 在 Chrome 打開你想看的日文影片分頁，並在另一個分頁或視窗打開 `http://127.0.0.1:8765`。
2. 等待右上角狀態燈轉為綠色 **Ready**。
3. 點擊 **Capture Chrome Tab Audio**（也可點擊 **Float Subtitles (PiP)** 開啟透明浮動字幕視窗）。
4. 在 Chrome 分享視窗選擇播放影片的 **Chrome Tab**，確認開啟 **「同時分享分頁音訊 / Also share tab audio」** 後按下分享。

### 2. 在本機建置並安裝原生 macOS App（`ZhCaption.app`）

本專案刻意不散布預先編譯的二進位檔，建議使用者直接在本機編譯與簽署：

```bash
# 若尚未建立 Python 虛擬環境，先同步一次相依套件（或先執行過 ./start.sh）
./start.sh -h >/dev/null 2>&1 || true
./.tools/uv sync --python 3.12

# 本機編譯 Release 版 ZhCaption.app（輸出至 build/ZhCaption.app）
./scripts/build_app.sh

# 安裝至 /Applications/ZhCaption.app 並記錄專案目錄給後端啟動器使用
./scripts/install_app.sh
```

> **首次開啟提示：** 由於 App 是在你的 Mac 上本機建置並以 ad-hoc（`-`）或本機憑證簽署，首次擷取系統音訊或麥克風時，macOS 會詢問**系統音訊錄製（System Audio Recording）**與**麥克風**權限，請依提示允許即可。若之後移動了專案資料夾位置，重新執行一次 `./scripts/install_app.sh` 即可更新路徑。

---

<a id="english-overview"></a>
## English Overview

A **100% local, privacy-first**, real-time speech-to-Traditional-Chinese (**繁體中文**) transcription and subtitle translation app built for Apple Silicon Macs and tuned for casual spoken Japanese (YouTube, livestreams, vlogs, anime/drama, and meetings), with multi-language ASR support.

All neural VAD (**Silero VAD**), ASR (**Cohere Transcribe 2 Nano/2B** or **Whisper Large v3 Turbo** via MLX), and translation (**Qwen3-4B / Qwen3.5-9B / Qwen3-14B** via `mlx-lm`) run locally on Apple Silicon Metal with zero external translation dependencies. An optional **Bring-Your-Own-Key (BYOK) Gemini API** engine (`gemini-2.5-flash` / `gemini-2.5-flash-lite`) is available for users who want cloud SSE streaming (keys are kept in memory for the active session only and never written to disk or `localStorage`).

### Quick Start (Web UI)

```bash
git clone https://github.com/<your-username>/jp-live-translator.git
cd jp-live-translator
./start.sh --open
```

Or specify a custom port:

```bash
PORT=8765 ./start.sh --open
```

> **First-run note:** Startup automatically downloads `mlx-community/cohere-transcribe-2.0-nano-8bit` (~0.5 GB) and `mlx-community/Qwen3-4B-Instruct-2507-4bit` (~2.3 GB) into your local `~/.cache/huggingface` cache. ASR becomes ready first while the local LLM warms up asynchronously in the background.

### Building the Native macOS App (`ZhCaption.app`) Locally

Requires **macOS 14.2+** on Apple Silicon and Xcode Command Line Tools (`xcode-select --install`).

```bash
# 1. Ensure the Python 3.12 virtualenv is synced (if you haven't run ./start.sh yet)
./.tools/uv sync --python 3.12

# 2. Build ZhCaption.app from source into build/ZhCaption.app
./scripts/build_app.sh

# 3. Install to /Applications/ZhCaption.app (and register project path for the backend supervisor)
./scripts/install_app.sh
```

`scripts/install_app.sh` writes the repository path to `~/Library/Application Support/LiveTranslator/project_dir` so `ZhCaption.app` can launch `.venv/bin/python -m uvicorn server:app` automatically when opened from `/Applications`.

## Features & Settings

### Multi-Engine Streaming Translation
- **Local MLX LLM (Default, 100% Offline):** Runs `mlx-community/Qwen3-4B-Instruct-2507-4bit` (default, 4 context turns), `mlx-community/Qwen3.5-9B-4bit` (3 context turns), or `mlx-community/Qwen3-14B-4bit` (2 context turns) locally via `mlx-lm` with token-by-token streaming (`final_delta`), system-prompt KV prefix caching, and Taiwanese Traditional Chinese phrasing (`影片`, `直播`, `軟體`, `品質`, `頻道`).
- **Gemini API (Optional BYOK, SSE Streaming):** `gemini-2.5-flash` (default) or `gemini-2.5-flash-lite` via non-blocking SSE streaming (`thinkingConfig.thinkingBudget = 0`) with 6-turn conversation context. Your API key is kept in memory for the active session only and is not persisted to `localStorage` or `UserDefaults`.

### Speech Detection, Refinement & UI
- **Neural Silero VAD & Valley Splitting:** Per-connection `pysilero-vad` voice activity detection (with automatic adaptive RMS fallback) plus speech-probability valley splitting at `max_chunk_sec` (`6.0s` default) to avoid cutting mid-word.
- **Progressive Streaming & Latency Telemetry:** Displays recognized speech immediately (`final_ja`), streams Traditional Chinese deltas in real time (`final_delta`), and tracks live **ASR / MT latency** (`ASR ...ms · MT ...ms`).
- **Clause-Aware Refinement (Default ON):** Detects mid-clause Japanese/multi-language breaks (while exempting complete casual backchannels like `うん` / `なるほど`) and merges & re-translates up to 4 continuations per row (`<= 180` chars) within a `2.0s` audio gap in place (`replaces_id`).
- **Memory & Session Lifecycle:**
  - **Clear (`#btnClear`):** Clears transcript rows and resets the server's active session state (`session_gen` / `client_epoch` gating drops stale in-flight results) and Metal buffer cache while keeping the Local LLM loaded.
  - **Stop (`#btnStop`):** Stops audio capture, resets the connection's VAD/queues, clears Metal cache, and schedules automatic Local LLM unloading after `IDLE_LLM_UNLOAD_SEC` (`300s` default) if no clients are capturing.
  - **Reset (`#btnReset` / `POST /reset`):** Stops capture, clears the transcript, resets session state, and immediately unloads Local MLX LLM weights (`llm_state="unloaded"`) to reclaim unified memory. Starting capture again automatically warms the LLM back up (`warmup_llm`).
  - **Memory Diagnostics (`GET /memory`):** Reports live process RSS (`mach_task_basic_info`), MLX active/peak/cache MB, LLM load state, active connections, and dropped chunks.
- **Borderless Floating Subtitles Overlay & PiP (`#btnPip` & `#btnPipLock`):**
  - **Native macOS Overlay (Web UI mode on macOS):** Compiles `overlay/subtitle_overlay.swift` to `.tools/subtitle-overlay` and renders a non-activating borderless `NSPanel` across all Spaces and fullscreen videos without stealing focus, with `Clear`/`Tint`/`Dark` opacity modes and click-through toggle (`#btnPipLock`).
  - **Native App Overlay (`ZhCaption.app`):** Full SwiftUI/AppKit HUD with customizable font family/size/colors, outline width, screen-share hiding, auto-hide on silence, and global hotkeys.
  - **Browser Document Picture-in-Picture Fallback:** Automatically falls back to a borderless transparent Document PiP window when native overlay is unavailable or disabled (`NATIVE_OVERLAY_ENABLED=0`).
- **Persistent Settings & Transcript Tools:** Web UI settings are saved in browser `localStorage` (`jp_live_translator_settings_v3`), with `A-` / `A+` font sizing, Show/Hide source text toggle, Clear, Reset, Copy All, and **Export `.txt`** / **Export `.srt`**.

### Settings Reference

| Setting | Default | Options / Range | Description |
|---|---|---|---|
| **Source Language** | `Japanese (ja)` | `ja`, `auto`, `en`, `ko`, `zh`, `fr`, `de`, `es`, `it`, `pt`, `nl`, `pl`, `el`, `ar`, `vi` | Source speech language passed to ASR and translation prompts. |
| **Preset** | `Casual / Stream` | `casual`, `drama`, `meeting` | Tunes segmentation thresholds and translation style. |
| **ASR Model (MLX)** | `Cohere Transcribe 2 Nano (Default · Ultra Fast · 0.5 GB)` | `mlx-community/cohere-transcribe-2.0-nano-8bit`, `mlx-community/cohere-transcribe-2.0-8bit`, `mlx-community/whisper-large-v3-turbo` | Selectable MLX ASR model used when `ASR_BACKEND=mlx` (default; configurable via `ASR_MODEL` env var). Hot-swaps cleanly and unloads prior ASR weights before loading. |
| **Translation Engine** | `Local LLM (MLX)` | `local`, `gemini` | Selects Local MLX LLM on Metal or optional BYOK Gemini SSE streaming. |
| **Local MLX Model** | `Qwen3-4B (Default · Ultra Fast · 2.3 GB)` | `mlx-community/Qwen3-4B-Instruct-2507-4bit`, `mlx-community/Qwen3.5-9B-4bit`, `mlx-community/Qwen3-14B-4bit` | Local MLX model used when Translation Engine is `local` (configurable via `LOCAL_MODEL` env var). |
| **Gemini Model** | `gemini-2.5-flash` | `gemini-2.5-flash`, `gemini-2.5-flash-lite` | Model used when Translation Engine is set to `gemini`. |
| **Pause Sensitivity** | `0.50s` | `0.25s – 1.20s` (step `0.05s`) | Silence duration required to finalize a spoken segment. |
| **Max Segment Length** | `6.0s` | `3.0s – 10.0s` (step `0.5s`) | Maximum speech buffer before splitting at the lowest speech-probability valley. |
| **Clause Refinement** | `ON` | `ON` / `OFF` | Merges short or mid-clause fragments with subsequent segments within a 2.0 s audio gap (up to 4 merges, `<= 180` chars) and refines the translation in place. |

## Project Structure

- `server.py` — FastAPI + WebSocket server, `SileroVoiceActivityDetector` + adaptive RMS fallback `AudioSegmenter`, serialized `mlx_executor` for selectable MLX ASR (`cohere-transcribe-2.0-nano-8bit`, `cohere-transcribe-2.0-8bit`, `whisper-large-v3-turbo`) and `mlx-lm` (`Qwen3-4B-Instruct-2507-4bit`, `Qwen3.5-9B-4bit`, `Qwen3-14B-4bit`) streaming translation, pooled `httpx.AsyncClient` for optional Gemini SSE, progressive WS messaging, native overlay WS bridge, clause-aware refinement, and idle/reset memory lifecycle (`/memory`, `/reset`).
- `macos/` — Native SwiftUI / AppKit macOS menu bar app (`LiveTranslatorApp` / `ZhCaption.app`) with CoreAudio process tap capture, backend lifecycle supervisor, floating subtitle HUD, and preferences store.
- `scripts/build_app.sh` & `scripts/install_app.sh` — Local release build, code-signing, and `/Applications` installer scripts for `ZhCaption.app`.
- `overlay_manager.py` & `overlay/subtitle_overlay.swift` — Web UI companion macOS `NSPanel` floating subtitle overlay subprocess/NDJSON IPC manager.
- `static/index.html` — Self-contained dark-mode web frontend with `getDisplayMedia` capture, 16 kHz `AudioContext` + `AudioWorkletProcessor`, runtime ASR & LLM model selectors, latency telemetry pill, Clear/Stop/Reset controls, and Document PiP fallback.
- `tests/` — Unit and end-to-end WebSocket verification suite (`test_unit.py`, `test_e2e_ws.py`, `test_asr_hotswap_race_regression.py`).
- `scripts/eval_sample_video.py` — Standalone WAV + VTT evaluation harness measuring CER, turn coverage, clause-merge counts, ASR/MT latency percentiles, and RSS/MLX memory.
- `start.sh` — Standalone launcher (auto-bootstraps `.tools/uv` and `.venv` if missing).
- `pyproject.toml` & `uv.lock` — Python 3.12+ dependencies (`mlx-audio`, `mlx-whisper`, `mlx-lm`, `pysilero-vad`, `fastapi`, `uvicorn[standard]`, `websockets`, `httpx`, `numpy`).

<a id="models--third-party-licenses"></a>
## Models & Third-Party Licenses

This repository is licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)). No model weights are redistributed in this repository; models are downloaded directly from Hugging Face at runtime by the user.

| Component | Model / Project | License | Upstream |
|---|---|---|---|
| **ASR (Default)** | `mlx-community/cohere-transcribe-2.0-nano-8bit` | Apache 2.0 | `CohereLabs/cohere-transcribe-2.0-nano` |
| **ASR (High Accuracy)** | `mlx-community/cohere-transcribe-2.0-8bit` | Apache 2.0 | `CohereLabs/cohere-transcribe-2.0` |
| **ASR (Whisper)** | `mlx-community/whisper-large-v3-turbo` | MIT | `openai/whisper-large-v3-turbo` |
| **LLM (Default)** | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | Apache 2.0 | `Qwen/Qwen3-4B-Instruct-2507` |
| **LLM (9B / 14B)** | `mlx-community/Qwen3.5-9B-4bit`, `mlx-community/Qwen3-14B-4bit` | Apache 2.0 | `Qwen/Qwen3.5-9B`, `Qwen/Qwen3-14B` |
| **VAD** | `pysilero-vad` / Silero VAD | MIT | `rhasspy/pysilero-vad` / `snakers4/silero-vad` |
| **Apple Silicon ML** | `mlx`, `mlx-lm`, `mlx-whisper`, `mlx-audio` | MIT | `ml-explore`, `Blaizzy/mlx-audio` |

## Ideas for Future Improvements

- Custom vocabulary / character-name glossary hints for anime, games, or technical talks.
- Speaker turn markers or audio-diarization cues.
