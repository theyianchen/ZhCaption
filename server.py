from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import copy
import ctypes
import ctypes.util
from dataclasses import dataclass, field
import gc
import importlib
import inspect
import io
import json
import logging
import os
from pathlib import Path
import re
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from typing import Any
import wave

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import httpx
from huggingface_hub import snapshot_download
import mlx.core as mx
import mlx_audio.stt
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_logits_processors, make_sampler
import mlx_whisper
import numpy as np
from pysilero_vad import SileroVoiceActivityDetector

from overlay_manager import NativeOverlayManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("jp-live-translator")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ASR_MODEL_ID = "mlx-community/cohere-transcribe-2.0-nano-8bit"
WHISPER_MODEL_ID = "mlx-community/whisper-large-v3-turbo"
MODEL_ID = ASR_MODEL_ID  # backward-compatible alias pointing to default MLX ASR model
ASR_MODELS: list[dict[str, Any]] = [
    {
        "id": "mlx-community/cohere-transcribe-2.0-nano-8bit",
        "label": "Cohere Transcribe 2 Nano (Default · Ultra Fast · 0.5 GB)",
        "short_name": "Cohere Nano",
        "engine": "cohere",
        "size_gb": 0.5,
    },
    {
        "id": "mlx-community/cohere-transcribe-2.0-8bit",
        "label": "Cohere Transcribe 2 2B (High Accuracy · 2.4 GB)",
        "short_name": "Cohere 2B",
        "engine": "cohere",
        "size_gb": 2.4,
    },
    {
        "id": "mlx-community/whisper-large-v3-turbo",
        "label": "Whisper Large v3 Turbo (1.5 GB)",
        "short_name": "Whisper v3 Turbo",
        "engine": "whisper",
        "size_gb": 1.5,
    },
]
ALLOWED_ASR_MODELS: set[str] = {m["id"] for m in ASR_MODELS}
_env_asr_model = os.environ.get("ASR_MODEL", "").strip()
ASR_BACKEND_ENV = os.environ.get("ASR_BACKEND", "mlx").strip().lower()
WHISPERKIT_MODEL = os.environ.get("WHISPERKIT_MODEL", "large-v3_turbo").strip() or "large-v3_turbo"
WHISPERKIT_BIN = os.environ.get("WHISPERKIT_BIN", "").strip() or shutil.which("whisperkit-cli")
WHISPERKIT_URL = os.environ.get("WHISPERKIT_URL", "").strip()
WHISPERKIT_USE_PROMPT = os.environ.get("WHISPERKIT_USE_PROMPT", "0").strip().lower() in {"1", "true", "yes"}
DEFAULT_WHISPERKIT_DOWNLOAD_DIR = Path.home() / "Documents" / "huggingface"
WHISPERKIT_DOWNLOAD_DIR = Path(
    os.environ.get("WHISPERKIT_DOWNLOAD_DIR", "").strip() or str(DEFAULT_WHISPERKIT_DOWNLOAD_DIR)
).expanduser()
WHISPERKIT_MODEL_PATH = os.environ.get("WHISPERKIT_MODEL_PATH", "").strip()
LLM_MODEL_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
LOCAL_MODELS: list[dict[str, Any]] = [
    {
        "id": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        "label": "Qwen3-4B (Default · Ultra Fast · 2.3 GB)",
        "short_name": "Qwen3-4B",
        "size_gb": 2.3,
        "context_turns": 4,
    },
    {
        "id": "mlx-community/Qwen3.5-9B-4bit",
        "label": "Qwen3.5-9B (Fast · 6.0 GB)",
        "short_name": "Qwen3.5-9B",
        "size_gb": 6.0,
        "context_turns": 3,
    },
    {
        "id": "mlx-community/Qwen3-14B-4bit",
        "label": "Qwen3-14B (Best Quality · 8.3 GB)",
        "short_name": "Qwen3-14B",
        "size_gb": 8.3,
        "context_turns": 2,
    },
]
ALLOWED_LOCAL_MODELS: set[str] = {m["id"] for m in LOCAL_MODELS}

SOURCE_LANGUAGES: list[dict[str, str]] = [
    {"code": "ja", "label": "Japanese (日本語)", "short": "JA"},
    {"code": "auto", "label": "Auto Detect (自動偵測)", "short": "AUTO"},
    {"code": "en", "label": "English", "short": "EN"},
    {"code": "ko", "label": "Korean (한국어)", "short": "KO"},
    {"code": "zh", "label": "Chinese (中文 → 繁中字幕)", "short": "ZH"},
    {"code": "fr", "label": "French (Français)", "short": "FR"},
    {"code": "de", "label": "German (Deutsch)", "short": "DE"},
    {"code": "es", "label": "Spanish (Español)", "short": "ES"},
    {"code": "it", "label": "Italian (Italiano)", "short": "IT"},
    {"code": "pt", "label": "Portuguese (Português)", "short": "PT"},
    {"code": "nl", "label": "Dutch (Nederlands)", "short": "NL"},
    {"code": "pl", "label": "Polish (Polski)", "short": "PL"},
    {"code": "el", "label": "Greek (Ελληνικά)", "short": "EL"},
    {"code": "ar", "label": "Arabic (العربية)", "short": "AR"},
    {"code": "vi", "label": "Vietnamese (Tiếng Việt)", "short": "VI"},
]
ALLOWED_SOURCE_LANGUAGES: set[str] = {entry["code"] for entry in SOURCE_LANGUAGES}

DOMAIN_PRESETS: list[dict[str, Any]] = [
    {"id": "casual", "label": "Casual / Livestream / Variety", "pause_sec": 0.50, "max_chunk_sec": 6.0},
    {"id": "drama", "label": "Drama / Film", "pause_sec": 0.65, "max_chunk_sec": 7.0},
    {"id": "meeting", "label": "Meeting / Lecture", "pause_sec": 0.60, "max_chunk_sec": 8.5},
]
ALLOWED_DOMAIN_PRESETS: set[str] = {entry["id"] for entry in DOMAIN_PRESETS}


def _domain_preset_meta(preset_id: str) -> dict[str, Any]:
    for entry in DOMAIN_PRESETS:
        if entry["id"] == preset_id:
            return entry
    return {}

MLX_CACHE_LIMIT_BYTES = 512 * 1024 * 1024
MLX_CLEAR_CACHE_THRESHOLD_BYTES = 256 * 1024 * 1024
MLX_WIRED_LIMIT_CAP_BYTES = 14 * 1024 * 1024 * 1024
LOCAL_MT_TIMEOUT_SEC = 10.0
MAX_PENDING_FINALS = 32
LARGE_MODEL_INTERIM_MIN_INTERVAL_SEC = 2.0
INTERIM_POST_FINAL_COOLDOWN_SEC = 0.30
INTERIM_MAX_AUDIO_SEC = 4.0
MERGE_MAX_GAP_SEC = 2.0
MERGE_MAX_CHARS = 180
MAX_PREMERGE_STEPS = 2
MAX_MERGES_PER_ROW = 4
CONTEXT_ENTRY_MAX_CHARS = 90
try:
    IDLE_LLM_UNLOAD_SEC = max(0.0, float(os.environ.get("IDLE_LLM_UNLOAD_SEC", "300")))
except ValueError:
    IDLE_LLM_UNLOAD_SEC = 300.0


def _local_model_meta(model_id: str) -> dict[str, Any]:
    for entry in LOCAL_MODELS:
        if entry["id"] == model_id:
            return entry
    return {}


def _local_model_short_name(model_id: str) -> str:
    meta = _local_model_meta(model_id)
    if meta:
        return str(meta["short_name"])
    return "Local LLM"


def _is_large_local_model(model_id: str) -> bool:
    meta = _local_model_meta(model_id)
    return float(meta.get("size_gb", 0.0)) >= 5.0


def _local_context_turns(model_id: str) -> int:
    meta = _local_model_meta(model_id)
    return int(meta.get("context_turns", 3))


SAMPLE_RATE = 16000

# All MLX Metal operations (MLX Whisper when active, and Qwen3 translation) MUST be serialized on mlx_executor.
# When WhisperKit (CoreML/ANE) is active, ASR runs independently on asr_executor without touching Metal/mlx_executor.
mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
asr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")


def _resolve_initial_asr_backend() -> str:
    if ASR_BACKEND_ENV == "mlx":
        return "mlx"
    if ASR_BACKEND_ENV == "whisperkit":
        return "whisperkit"
    return "whisperkit" if (WHISPERKIT_URL or WHISPERKIT_BIN) else "mlx"


def _asr_model_meta(model_id: str) -> dict[str, Any]:
    for entry in ASR_MODELS:
        if entry["id"] == model_id:
            return entry
    return {}


def _asr_model_short_name(model_id: str) -> str:
    meta = _asr_model_meta(model_id)
    if meta:
        return str(meta["short_name"])
    if model_id.startswith("whisperkit/"):
        return "WhisperKit (ANE)"
    if "whisper" in model_id.lower():
        return "Whisper"
    return "ASR"


def _asr_model_engine(model_id: str) -> str:
    meta = _asr_model_meta(model_id)
    if meta and "engine" in meta:
        return str(meta["engine"])
    if "whisper" in (model_id or "").lower():
        return "whisper"
    return "cohere"


def _default_asr_model_id(backend: str) -> str:
    if backend == "mlx":
        return _env_asr_model if _env_asr_model in ALLOWED_ASR_MODELS else ASR_MODEL_ID
    return f"whisperkit/{WHISPERKIT_MODEL}"


asr_backend: str = _resolve_initial_asr_backend()
active_asr_model_id: str = _default_asr_model_id(asr_backend)
_whisperkit_proc: subprocess.Popen[bytes] | None = None
_whisperkit_base_url: str | None = None
_whisperkit_tmpdir: Path | None = None
_whisperkit_sync_client: httpx.Client | None = None
_whisperkit_call_count: int = 0


def _asr_shares_mlx_executor() -> bool:
    return asr_backend == "mlx"


def _get_asr_executor() -> ThreadPoolExecutor:
    return mlx_executor if _asr_shares_mlx_executor() else asr_executor


asr_model: Any = None
_asr_load_generation: int = 0
_asr_switch_task: asyncio.Task[None] | None = None
model_state: str = "loading"  # "loading" | "ready" | "error"
model_error: str | None = None

llm_state: str = "loading"  # "loading" | "ready" | "error" | "unloaded"
llm_error: str | None = None
llm_model: Any = None
llm_tokenizer: Any = None
llm_system_cache: list[Any] | None = None
llm_system_prefix_tokens: list[int] | None = None
llm_system_prompt_key: tuple[str, str] | None = None
_env_local_model = os.environ.get("LOCAL_MODEL", "").strip()
active_llm_model_id: str = _env_local_model if _env_local_model in ALLOWED_LOCAL_MODELS else LLM_MODEL_ID
_llm_load_generation: int = 0
_llm_switch_task: asyncio.Task[None] | None = None
_idle_unload_task: asyncio.Task[None] | None = None

http_client: httpx.AsyncClient | None = None
connected_clients: set[WebSocket] = set()
capturing_clients: set[WebSocket] = set()
_connection_reset_handlers: dict[WebSocket, Callable[[], Awaitable[None]]] = {}
total_dropped_chunks: int = 0
overlay_manager = NativeOverlayManager()


def _probe_vad_backend() -> str:
    try:
        _ = SileroVoiceActivityDetector()
        return "silero"
    except Exception as exc:
        logger.warning("Silero VAD probe failed, defaulting to RMS fallback: %s", exc)
        return "rms"


vad_backend: str = _probe_vad_backend()

STRICT_HALLUCINATION_PHRASES = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "ご視聴いただきありがとうございました",
    "ご視聴いただきありがとう",
    "チャンネル登録お願いします",
    "チャンネル登録よろしくお願いします",
    "チャンネル登録高評価よろしくお願いします",
    "字幕制作",
    "字幕",
    "おやすみなさい",
    "ではまた",
    "ん",
}

SOFT_HALLUCINATION_PHRASES = {
    "ありがとうございます",
    "ありがとうございました",
    "お疲れ様でした",
    "お疲れさまでした",
}

HALLUCINATION_PHRASES = STRICT_HALLUCINATION_PHRASES | SOFT_HALLUCINATION_PHRASES

MULTILINGUAL_STRICT_HALLUCINATION_PHRASES: set[str] = {
    "thankyouforwatching",
    "thanksforwatching",
    "subtitlesbyamaraorg",
    "subscribe",
    "likeandsubscribe",
    "시청해주셔서감사합니다",
    "구독과좋아요",
    "谢谢观看",
    "感谢观看",
    "謝謝觀看",
    "感謝觀看",
}

_PUNCT_RE = re.compile(r"[\s。、．，,.!！?？「」『』（）()・…~〜\-]+")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WS_RE = re.compile(r"\s+")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>.*$", flags=re.DOTALL)
_JA_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
_META_NOTE_RE = re.compile(
    r"[（(]\s*(?:指代|語意不明|無法辨識|註[:：]?|補充[:：]?|說明[:：]?|這個國家|這個文化|感覺|大概是|這份)[^）)]*[）)]"
)
_META_NOTE_TEXT_RE = re.compile(r"(?:指代|語意不明|無法辨識)")
_STRAY_SAN_RE = re.compile(r"([\u4e00-\u9fff])さん")
_MULTI_SPACE_RE = re.compile(r" {2,}")

TRANSLATION_SYSTEM_PROMPT = (
    "You are a real-time Japanese-to-Taiwanese Traditional Chinese (繁體中文) subtitle translator "
    "for casual 2–3 person spoken Japanese dialogue from YouTube videos, podcasts, interviews, and vlogs. "
    "Translate the user's current Japanese spoken line into natural, fluent, idiomatic Taiwanese Traditional Chinese "
    "(一律使用台灣繁體中文，嚴禁簡體字；使用台灣用語如 影片、直播、軟體、品質、頻道、打工度假、傳訊息而非發消息、為什麼而非為啥、程度或水準而非水平). "
    "Strictly forbid outputting ANY Japanese hiragana or katakana characters (ぁ-ん, ァ-ン) or Japanese honorific suffixes (さん, ちゃん, くん): "
    "always transliterate Japanese names consistently into Traditional Chinese characters (e.g., イーノ/いいの/いいな -> 伊諾 or 飯野, keeping one consistent name across turns) "
    "and NEVER invent female titles such as 女士 or 小姐 unless clearly female (keep genuine English words like italki, Sure). "
    "Keep speaker perspective and quantities accurate: 1st-person 僕/私 -> 我, honorific 〜てらっしゃる -> 您 (never 我), "
    "〜弱 -> 不到… (never 超過 or 多), and translate literally without guessing unstated outcomes (e.g., 面接を受けた = 參加面試, never 錄取). "
    "Use recent conversation context to resolve omitted subjects naturally without fabricating pronouns, and repair minor Whisper phonetic typos. "
    "Output ONLY the Traditional Chinese translation: strictly NO Japanese kana, NO explanations, and NEVER output ANY parenthetical translator notes, clarifications, or glosses inside （） or () "
    "(e.g., never write （指代…）, （這個…）, （感覺…）, （語意不明）, （無法辨識）, or inline English/romanized glosses)."
)

_SOURCE_LANGUAGE_NAMES: dict[str, str] = {
    "ja": "Japanese",
    "auto": "spoken dialogue in any language",
    "en": "English",
    "ko": "Korean",
    "zh": "Mandarin Chinese",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "pl": "Polish",
    "el": "Greek",
    "ar": "Arabic",
    "vi": "Vietnamese",
}

_DOMAIN_GUIDANCE: dict[str, str] = {
    "casual": "Use natural, lively, colloquial phrasing suited to livestreams, variety shows, YouTube videos, and casual conversation.",
    "drama": "Use natural, emotionally expressive, cinematic dialogue phrasing suited to dramas, films, and scripted storytelling.",
    "meeting": "Use accurate, clear, concise professional and technical phrasing suited to meetings, lectures, and presentations.",
}


def get_translation_system_prompt(source_lang: str = "ja", domain_preset: str = "casual") -> str:
    """Return the Taiwanese Traditional Chinese system prompt for the active source language and domain preset."""
    lang = source_lang if source_lang in ALLOWED_SOURCE_LANGUAGES else "ja"
    preset = domain_preset if domain_preset in ALLOWED_DOMAIN_PRESETS else "casual"
    if lang == "ja" and preset == "casual":
        return TRANSLATION_SYSTEM_PROMPT

    guidance = _DOMAIN_GUIDANCE[preset]
    if lang == "zh":
        return (
            "You are a real-time spoken Mandarin-to-Taiwanese Traditional Chinese (繁體中文) subtitle editor and normalizer. "
            "Convert the user's current spoken Chinese line into natural, fluent, idiomatic Taiwanese Traditional Chinese "
            "(一律使用台灣繁體中文，嚴禁簡體字；將中國用語改寫為台灣習慣用語，如 影片、直播、軟體、品質、資訊、網路、伺服器、沒問題). "
            f"{guidance} "
            "Use recent conversation context to repair minor speech-to-text phonetic typos and preserve proper nouns or technical terms cleanly. "
            "Output ONLY the Taiwanese Traditional Chinese subtitle line: strictly NO Simplified Chinese characters, NO explanations, "
            "and NEVER output ANY parenthetical translator notes, clarifications, or glosses inside （） or ()."
        )

    if lang == "ja":
        return (
            "You are a real-time Japanese-to-Taiwanese Traditional Chinese (繁體中文) subtitle translator. "
            "Translate the user's current Japanese spoken line into natural, fluent, idiomatic Taiwanese Traditional Chinese "
            "(一律使用台灣繁體中文，嚴禁簡體字；使用台灣用語如 影片、直播、軟體、品質、頻道、資訊、網路). "
            f"{guidance} "
            "Strictly forbid outputting ANY Japanese hiragana or katakana characters (ぁ-ん, ァ-ン) or Japanese honorific suffixes (さん, ちゃん, くん): "
            "always transliterate Japanese names consistently into Traditional Chinese characters and NEVER invent female titles such as 女士 or 小姐 unless clearly female. "
            "Keep speaker perspective and quantities accurate, translate faithfully without guessing unstated outcomes, use recent conversation context to resolve omitted subjects naturally, and repair minor ASR phonetic typos. "
            "Output ONLY the Traditional Chinese translation: strictly NO Japanese kana, NO explanations, and NEVER output ANY parenthetical translator notes, clarifications, or glosses inside （） or ()."
        )

    lang_name = _SOURCE_LANGUAGE_NAMES.get(lang, "spoken dialogue")
    return (
        f"You are a real-time {lang_name}-to-Taiwanese Traditional Chinese (繁體中文) subtitle translator. "
        f"Translate the user's current {lang_name} spoken line into natural, fluent, idiomatic Taiwanese Traditional Chinese "
        "(一律使用台灣繁體中文，嚴禁簡體字；使用台灣用語如 影片、直播、軟體、品質、資訊、網路、簡報、伺服器). "
        f"{guidance} "
        "Preserve genuine proper nouns, brand names, and established technical terms cleanly without awkward literalism, "
        "use recent conversation context to resolve pronouns and omitted subjects naturally, and repair minor ASR phonetic typos. "
        "Output ONLY the Traditional Chinese translation: strictly NO Simplified Chinese characters, NO explanations, "
        "and NEVER output ANY parenthetical translator notes, clarifications, or glosses inside （） or ()."
    )

_TERMINAL_PUNCT = ("。", "？", "！", "?", "!")
_CLOSING_BRACKETS = "」』”）)\"'】》"
_PREMATURE_PERIOD_STEMS = (
    "ないと",
    "っていう",
    "という",
    "みたいな",
    "ような",
    "そういう",
    "こういう",
    "どういう",
    "つつ",
    "とか",
    "ので",
    "のに",
    "けど",
    "けれど",
    "ながら",
    "たら",
    "たり",
    "だり",
)
_MID_CLAUSE_ENDINGS = (
    "っていうか",
    "というか",
    "っていう",
    "みたいな",
    "けれど",
    "ながら",
    "という",
    "ような",
    "たら",
    "たり",
    "だり",
    "なら",
    "つつ",
    "けど",
    "から",
    "ので",
    "のに",
    "って",
    "とか",
    "...",
    "…",
    "〜",
    "、",
    ",",
    "て",
    "で",
    "が",
    "し",
    "ば",
    "は",
    "を",
    "に",
    "と",
    "の",
    "も",
)
_HESITATION_FILLERS = {
    "えっと",
    "あの",
    "その",
    "なんか",
    "つまり",
    "それで",
    "だから",
    "でも",
    "じゃあ",
}
_COMPLETE_BACKCHANNELS = {
    "うん",
    "はい",
    "いいえ",
    "そう",
    "そうそう",
    "なるほど",
    "たしかに",
    "ほんと",
    "ほんとに",
    "本当",
    "そうだね",
    "そうなんだ",
    "いいよ",
    "大丈夫",
    "わかった",
    "わかりました",
}
_POLITE_FINAL_ENDINGS = (
    "ました",
    "でした",
    "ません",
    "です",
    "ます",
    "か",
    "よ",
    "ね",
)


def _normalize_ja(text: str) -> str:
    return _PUNCT_RE.sub("", text).strip()


def _strip_think_tags(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _THINK_OPEN_RE.sub("", cleaned)
    cleaned = cleaned.replace("</think>", "")
    return cleaned


def _sanitize_zh_output(text: str) -> str:
    cleaned = _META_NOTE_RE.sub("", text or "")
    cleaned = _STRAY_SAN_RE.sub(r"\1先生", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def _build_initial_prompt(recent_ja: Sequence[str]) -> str | None:
    cleaned_lines: list[str] = []
    for line in list(recent_ja)[-2:]:
        s = _CTRL_RE.sub(" ", line or "")
        s = _WS_RE.sub(" ", s).strip()
        if s:
            cleaned_lines.append(s)
    if not cleaned_lines:
        return None

    if len(cleaned_lines) == 2:
        joined = f"{cleaned_lines[0]} {cleaned_lines[1]}"
        if len(joined) <= 100:
            return joined
    latest = cleaned_lines[-1]
    if len(latest) > 100:
        latest = latest[-100:].lstrip()
    return latest or None


_TRAILING_COMMA_KATAKANA_PERIOD_RE = re.compile(r"、[\u30a0-\u30ffー]{2,}。$")


def _is_incomplete_ja_clause(ja: str) -> bool:
    stripped = (ja or "").strip()
    if not stripped:
        return False

    check_terminal = stripped.rstrip(_CLOSING_BRACKETS).strip()
    if check_terminal.endswith("。"):
        stem = check_terminal[:-1].rstrip()
        if stem.endswith(_PREMATURE_PERIOD_STEMS):
            return True
        if _TRAILING_COMMA_KATAKANA_PERIOD_RE.search(check_terminal):
            return True
    if check_terminal.endswith(_TERMINAL_PUNCT):
        return False

    norm = _normalize_ja(stripped)
    if not stripped.endswith(("、", ",", "...", "…", "〜")) and norm in _COMPLETE_BACKCHANNELS:
        return False

    if norm in _HESITATION_FILLERS:
        return True

    if stripped.endswith(_MID_CLAUSE_ENDINGS):
        return True

    if len(stripped) <= 6 and not stripped.endswith(_POLITE_FINAL_ENDINGS):
        return True

    return False


def _join_ja_clauses(prev_ja: str, curr_ja: str) -> str:
    p = (prev_ja or "").strip()
    c = (curr_ja or "").strip()
    if not p:
        return c
    if not c:
        return p
    if p[-1].isascii() and p[-1].isalnum() and c[0].isascii() and c[0].isalnum():
        return f"{p} {c}"
    return f"{p}{c}"


_KO_CONNECTIVE_ENDINGS = (
    "는데",
    "은데",
    "운데",
    "지만",
    "니까",
    "해서",
    "그래서",
    "근데",
    "그리고",
    "고",
    "면",
)
_KO_POLITE_ENDINGS = ("요", "다", "죠", "네", "까")
_ZH_CONNECTIVE_TAILS = ("但是", "因為", "所以", "如果", "而且", "然後", "就是", "那個", "因为", "然后")
_LATIN_INCOMPLETE_TAILS = {
    "and",
    "but",
    "or",
    "so",
    "because",
    "that",
    "which",
    "if",
    "when",
    "while",
    "to",
    "of",
    "with",
    "for",
    "in",
}


def _is_cjk_ideograph_or_kana(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3040 <= code <= 0x309F
        or 0x30A0 <= code <= 0x30FF
        or code == 0x30FC
    )


def _is_incomplete_clause(text: str, source_lang: str = "ja") -> bool:
    """Detect mid-clause breaks across supported source languages for provisional subtitle merging."""
    if source_lang == "ja":
        return _is_incomplete_ja_clause(text)

    stripped = (text or "").strip()
    if not stripped:
        return False

    check_terminal = stripped.rstrip(_CLOSING_BRACKETS).strip()
    if check_terminal.endswith(("...", "…")):
        return True
    if check_terminal.endswith((".", "?", "!", "。", "？", "！")):
        return False

    if source_lang == "ko":
        if stripped.endswith((",", "、", "...", "…")):
            return True
        if stripped.endswith(_KO_CONNECTIVE_ENDINGS):
            return True
        if len(stripped) <= 4 and not stripped.endswith(_KO_POLITE_ENDINGS):
            return True
        return False

    if source_lang == "zh":
        if stripped.endswith(("、", "，", ",", "...", "…")):
            return True
        if stripped.endswith(_ZH_CONNECTIVE_TAILS):
            return True
        return False

    if stripped.endswith((",", ";", ":", "...", "…")):
        return True
    last_word = stripped.split()[-1].lower()
    return last_word in _LATIN_INCOMPLETE_TAILS


def _join_clauses(prev_text: str, curr_text: str, source_lang: str = "ja") -> str:
    """Join two clauses according to source-language spacing conventions."""
    if source_lang in {"ja", "zh"}:
        return _join_ja_clauses(prev_text, curr_text)
    p = (prev_text or "").strip()
    c = (curr_text or "").strip()
    if not p:
        return c
    if not c:
        return p
    if _is_cjk_ideograph_or_kana(p[-1]) and _is_cjk_ideograph_or_kana(c[0]):
        return f"{p}{c}"
    return f"{p} {c}"


def _build_chat_messages(
    text: str,
    recent_context: Sequence[tuple[str, str]],
    max_turns: int = 6,
    max_entry_chars: int = CONTEXT_ENTRY_MAX_CHARS,
    system_prompt: str = TRANSLATION_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    turns = max(0, max_turns)
    if turns > 0:
        for ctx_ja, ctx_zh in list(recent_context)[-turns:]:
            ja_s = (ctx_ja or "").strip()[:max_entry_chars]
            zh_s = (ctx_zh or "").strip()[:max_entry_chars]
            if ja_s and zh_s:
                messages.append({"role": "user", "content": ja_s})
                messages.append({"role": "assistant", "content": zh_s})
    messages.append({"role": "user", "content": text})
    return messages


def _is_sane_context_pair(ja: str, zh: str) -> bool:
    ja_s = (ja or "").strip()
    zh_s = (zh or "").strip()
    if not ja_s or not zh_s:
        return False
    if _JA_KANA_RE.search(zh_s) or _META_NOTE_TEXT_RE.search(zh_s):
        return False
    return len(zh_s) <= max(120, len(ja_s) * 4)


def _apply_qwen_chat_template(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _configure_mlx_memory_sync() -> None:
    """Bound MLX Metal buffer cache and keep large model weights wired across turns."""
    try:
        mx.set_cache_limit(MLX_CACHE_LIMIT_BYTES)
    except Exception as exc:
        logger.debug("Failed to set MLX cache limit: %s", exc)
    try:
        info = mx.device_info()
        max_rec = info.get("max_recommended_working_set_size")
        if isinstance(max_rec, int) and max_rec > 0:
            mx.set_wired_limit(min(max_rec, MLX_WIRED_LIMIT_CAP_BYTES))
    except Exception as exc:
        logger.debug("Failed to set MLX wired limit: %s", exc)


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _sweep_whisperkit_tmpdir(max_age_sec: float = 60.0) -> None:
    """Remove stale temporary WAV files created by whisperkit-cli serve in its isolated TMPDIR."""
    tmpdir = _whisperkit_tmpdir
    if tmpdir is None or not tmpdir.exists():
        return
    cutoff = time.time() - max_age_sec
    try:
        for entry in tmpdir.iterdir():
            if entry.is_file() and entry.suffix.lower() in {".wav", ".tmp"}:
                try:
                    if entry.stat().st_mtime < cutoff:
                        entry.unlink(missing_ok=True)
                except OSError:
                    pass
    except OSError:
        pass


def _stop_whisperkit_server_sync() -> None:
    """Stop managed whisperkit-cli subprocess, close HTTP client, and remove isolated TMPDIR."""
    global _whisperkit_proc, _whisperkit_base_url, _whisperkit_tmpdir, _whisperkit_sync_client
    client = _whisperkit_sync_client
    _whisperkit_sync_client = None
    if client is not None:
        try:
            client.close()
        except Exception:
            pass
    proc = _whisperkit_proc
    _whisperkit_proc = None
    _whisperkit_base_url = None
    if proc is not None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
        except Exception as exc:
            logger.debug("Error stopping whisperkit-cli subprocess: %s", exc)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except Exception:
                pass
    tmpdir = _whisperkit_tmpdir
    _whisperkit_tmpdir = None
    if tmpdir is not None:
        shutil.rmtree(tmpdir, ignore_errors=True)


_WHISPERKIT_REQUIRED_BUNDLES = (
    "AudioEncoder.mlmodelc",
    "MelSpectrogram.mlmodelc",
    "TextDecoder.mlmodelc",
)


def _is_valid_whisperkit_model_dir(path: Path) -> bool:
    return path.is_dir() and all((path / bundle).is_dir() for bundle in _WHISPERKIT_REQUIRED_BUNDLES)


def _resolve_whisperkit_local_model_path(
    model_name: str | None = None,
    download_dir: Path | None = None,
    explicit_model_path: str | None = None,
) -> Path | None:
    """Return a complete local WhisperKit CoreML model folder under local Documents/huggingface, if present."""
    explicit = (WHISPERKIT_MODEL_PATH if explicit_model_path is None else explicit_model_path).strip()
    if explicit:
        return Path(explicit).expanduser()

    base = Path(WHISPERKIT_DOWNLOAD_DIR if download_dir is None else download_dir).expanduser()
    repo_dir = base / "models" / "argmaxinc" / "whisperkit-coreml"
    if not repo_dir.is_dir():
        return None

    target = (WHISPERKIT_MODEL if model_name is None else model_name).strip()
    if not target:
        return None

    candidates = [repo_dir / target]
    if not target.startswith(("openai_whisper-", "distil-whisper_")):
        candidates.append(repo_dir / f"openai_whisper-{target}")
    for candidate in candidates:
        if _is_valid_whisperkit_model_dir(candidate):
            return candidate
    return None


def _start_whisperkit_server_sync() -> str:
    """Ensure whisperkit-cli serve is running on ANE and ready for /v1/audio/transcriptions."""
    global _whisperkit_proc, _whisperkit_base_url, _whisperkit_tmpdir, _whisperkit_sync_client

    if WHISPERKIT_URL:
        base_url = WHISPERKIT_URL.rstrip("/")
        resp = httpx.get(f"{base_url}/health", timeout=5.0)
        resp.raise_for_status()
        _whisperkit_base_url = base_url
        _whisperkit_sync_client = httpx.Client(base_url=base_url, timeout=httpx.Timeout(30.0, connect=5.0))
        return base_url

    if not WHISPERKIT_BIN:
        raise RuntimeError("whisperkit-cli binary not found on PATH")

    _stop_whisperkit_server_sync()
    port = _pick_free_port()
    tmpdir = Path(tempfile.mkdtemp(prefix="whisperkit_tmp_"))
    _whisperkit_tmpdir = tmpdir
    env = os.environ.copy()
    env["TMPDIR"] = str(tmpdir)

    download_dir = Path(WHISPERKIT_DOWNLOAD_DIR).expanduser()
    download_dir.mkdir(parents=True, exist_ok=True)
    local_model_path = _resolve_whisperkit_local_model_path(download_dir=download_dir)

    cmd = [
        WHISPERKIT_BIN,
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--download-model-path",
        str(download_dir),
        "--download-tokenizer-path",
        str(download_dir),
        *(["--model-path", str(local_model_path)] if local_model_path is not None else ["--model", WHISPERKIT_MODEL]),
        "--audio-encoder-compute-units",
        "cpuAndNeuralEngine",
        "--text-decoder-compute-units",
        "cpuAndNeuralEngine",
        "--chunking-strategy",
        "none",
        "--temperature-fallback-count",
        "0",
        "--best-of",
        "1",
        "--use-prefill-prompt",
        "--language",
        "ja",
        "--task",
        "transcribe",
    ]
    logger.info(
        "Starting whisperkit-cli serve on 127.0.0.1:%d (%s, cache=%s)",
        port,
        f"model_path={local_model_path}" if local_model_path is not None else f"model={WHISPERKIT_MODEL}",
        download_dir,
    )
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    _whisperkit_proc = proc
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 180.0
    try:
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                stderr_tail = ""
                if proc.stderr is not None:
                    try:
                        stderr_tail = proc.stderr.read().decode("utf-8", errors="replace")[-800:]
                    except Exception:
                        pass
                raise RuntimeError(f"whisperkit-cli exited early (rc={rc}): {stderr_tail}")
            try:
                resp = httpx.get(f"{base_url}/health", timeout=2.0)
                if resp.status_code == 200:
                    _whisperkit_base_url = base_url
                    _whisperkit_sync_client = httpx.Client(
                        base_url=base_url,
                        timeout=httpx.Timeout(30.0, connect=5.0),
                    )
                    return base_url
            except httpx.HTTPError:
                pass
            time.sleep(0.4)
        raise TimeoutError("Timed out waiting for whisperkit-cli serve /health")
    except Exception:
        _stop_whisperkit_server_sync()
        raise


def _unload_asr_sync() -> None:
    """Release active MLX ASR weights (Cohere or Whisper ModelHolder) and clear Metal cache on mlx_executor."""
    global asr_model
    asr_model = None
    try:
        mod = sys.modules.get("mlx_whisper.transcribe") or importlib.import_module("mlx_whisper.transcribe")
        holder = getattr(mod, "ModelHolder", None)
        if holder is not None:
            holder.model = None
            holder.model_path = None
    except Exception:
        pass
    gc.collect()
    mx.clear_cache()


def _warmup_asr_model_sync(model_id: str) -> Any:
    """Load and run a short warmup pass for the target MLX ASR model on mlx_executor."""
    dummy = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
    if _asr_model_engine(model_id) == "whisper":
        mlx_whisper.transcribe(
            dummy,
            path_or_hf_repo=model_id,
            language="ja",
            condition_on_previous_text=False,
            temperature=0.0,
        )
        return None
    loaded = mlx_audio.stt.load(model_id)
    loaded.generate(
        dummy,
        language="ja",
        transcript_mode="clean",
        word_timestamps=False,
    )
    try:
        if mx.get_cache_memory() > MLX_CLEAR_CACHE_THRESHOLD_BYTES:
            mx.clear_cache()
    except Exception:
        pass
    return loaded


_ORIGINAL_WARMUP_ASR_MODEL_SYNC = _warmup_asr_model_sync


def _prefetch_asr_model_sync(model_id: str) -> None:
    """Pre-download HuggingFace ASR weights outside mlx_executor so active inference stays responsive."""
    if _warmup_asr_model_sync is not _ORIGINAL_WARMUP_ASR_MODEL_SYNC:
        return
    snapshot_download(model_id)


def _resolve_callable_signature(fn: Any) -> inspect.Signature | None:
    import unittest.mock as _um

    target = fn
    if isinstance(fn, _um.NonCallableMock):
        side_eff = getattr(fn, "side_effect", None)
        if (
            callable(side_eff)
            and not isinstance(side_eff, _um.NonCallableMock)
            and not (isinstance(side_eff, type) and issubclass(side_eff, BaseException))
        ):
            target = side_eff
        else:
            return None
    try:
        return inspect.signature(target)
    except (TypeError, ValueError):
        return None


def _warmup_model_sync(
    expected_asr_gen: int | None = None,
    target_model_id: str | None = None,
) -> Any:
    """Warm up the active ASR backend (WhisperKit CoreML/ANE or MLX Cohere/Whisper)."""
    backend = asr_backend
    model_id = target_model_id or active_asr_model_id
    if expected_asr_gen is not None and expected_asr_gen != _asr_load_generation:
        return None
    if backend == "whisperkit":
        dummy = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        _start_whisperkit_server_sync()
        _transcribe_ja_whisperkit(dummy, initial_prompt=None)
        return None
    return _warmup_asr_model_sync(model_id)


_ORIGINAL_WARMUP_MODEL_SYNC = _warmup_model_sync


def _run_warmup_model_for_gen(expected_gen: int, target_model_id: str) -> Any:
    if expected_gen != _asr_load_generation:
        return None
    if _warmup_model_sync is _ORIGINAL_WARMUP_MODEL_SYNC:
        return _warmup_model_sync(expected_gen, target_model_id)
    sig = _resolve_callable_signature(_warmup_model_sync)
    use_new = False
    if sig is not None:
        params = list(sig.parameters.values())
        use_new = len(params) >= 2 or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if use_new:
        return _warmup_model_sync(expected_gen, target_model_id)
    return _warmup_model_sync()


def _warmup_llm_sync(model_id: str = LLM_MODEL_ID) -> tuple[Any, Any]:
    """Download/load Local MLX LLM weights and run a 1-token compile pass."""
    model, tokenizer = mlx_lm.load(model_id)
    prompt = _apply_qwen_chat_template(
        tokenizer,
        [
            {"role": "system", "content": TRANSLATION_SYSTEM_PROMPT},
            {"role": "user", "content": "こんにちは"},
        ],
    )
    sampler = make_sampler(temp=0.15)
    for _ in mlx_lm.stream_generate(model, tokenizer, prompt=prompt, max_tokens=1, sampler=sampler):
        break
    return model, tokenizer


_ORIGINAL_WARMUP_LLM_SYNC = _warmup_llm_sync


def _build_system_prompt_cache(
    model: Any,
    tokenizer: Any,
    system_prompt: str | None = None,
) -> tuple[list[Any] | None, list[int] | None]:
    """Prefill the static system prompt once and trim KVCache tensors so clones never mutate it."""
    effective_prompt = TRANSLATION_SYSTEM_PROMPT if system_prompt is None else system_prompt
    try:
        probe_msgs = [
            {"role": "system", "content": effective_prompt},
            {"role": "user", "content": "こんにちは"},
        ]
        probe_prompt = _apply_qwen_chat_template(tokenizer, probe_msgs)
        marker = "<|im_end|>\n"
        idx = probe_prompt.find(marker)
        if idx == -1:
            return None, None
        sys_prefix = probe_prompt[: idx + len(marker)]
        bos = getattr(tokenizer, "bos_token", None)
        add_sp = bos is None or not probe_prompt.startswith(bos)
        sys_tokens = list(tokenizer.encode(sys_prefix, add_special_tokens=add_sp))
        probe_tokens = list(tokenizer.encode(probe_prompt, add_special_tokens=add_sp))
        if not sys_tokens or probe_tokens[: len(sys_tokens)] != sys_tokens:
            return None, None

        base_cache = make_prompt_cache(model)
        model(mx.array(sys_tokens)[None], cache=base_cache)
        for layer_cache in base_cache:
            if (
                hasattr(layer_cache, "keys")
                and hasattr(layer_cache, "values")
                and hasattr(layer_cache, "offset")
                and layer_cache.keys is not None
                and layer_cache.values is not None
                and layer_cache.offset > 0
            ):
                off = int(layer_cache.offset)
                layer_cache.keys = layer_cache.keys[..., :off, :]
                layer_cache.values = layer_cache.values[..., :off, :]
        mx.eval([c.state for c in base_cache])
        return base_cache, sys_tokens
    except Exception as exc:
        logger.debug("Skipping system prompt KV cache build: %s", exc)
        return None, None


def _clone_prompt_cache(base_cache: Sequence[Any]) -> list[Any]:
    """Cheaply clone a trimmed system prompt cache (KVCache and/or ArraysCache) for single-turn use."""
    cloned: list[Any] = []
    for layer_cache in base_cache:
        nc = copy.copy(layer_cache)
        if hasattr(layer_cache, "cache") and isinstance(layer_cache.cache, list):
            nc.cache = [mx.array(x) if isinstance(x, mx.array) else x for x in layer_cache.cache]
        if hasattr(layer_cache, "left_padding") and isinstance(layer_cache.left_padding, mx.array):
            nc.left_padding = mx.array(layer_cache.left_padding)
        if hasattr(layer_cache, "lengths") and isinstance(layer_cache.lengths, mx.array):
            nc.lengths = mx.array(layer_cache.lengths)
        if hasattr(layer_cache, "keys") and isinstance(layer_cache.keys, mx.array):
            nc.keys = mx.array(layer_cache.keys)
        if hasattr(layer_cache, "values") and isinstance(layer_cache.values, mx.array):
            nc.values = mx.array(layer_cache.values)
        cloned.append(nc)
    return cloned


def _prefetch_local_model_sync(model_id: str) -> None:
    """Pre-download HuggingFace weights outside mlx_executor so Whisper ASR stays responsive."""
    if _warmup_llm_sync is not _ORIGINAL_WARMUP_LLM_SYNC:
        return
    snapshot_download(model_id)


def _unload_llm_sync() -> None:
    """Release active MLX LLM weights, reset wired limit, and clear Metal cache on mlx_executor."""
    global llm_model, llm_tokenizer, llm_system_cache, llm_system_prefix_tokens, llm_system_prompt_key
    llm_model = None
    llm_tokenizer = None
    llm_system_cache = None
    llm_system_prefix_tokens = None
    llm_system_prompt_key = None
    try:
        mx.set_wired_limit(0)
    except Exception as exc:
        logger.debug("Failed to reset MLX wired limit: %s", exc)
    gc.collect()
    mx.clear_cache()


def _clear_mlx_cache_sync(run_gc: bool = True) -> None:
    """Collect garbage (optionally) and clear Metal cache without disturbing newer active weights."""
    if run_gc:
        gc.collect()
    mx.clear_cache()


def _switch_llm_sync(model_id: str, target_gen: int) -> tuple[Any, Any, list[Any] | None, list[int] | None] | None:
    """Unload current LLM before loading target model so 24 GB unified memory never holds two LLMs."""
    global llm_system_prompt_key
    _unload_llm_sync()
    if target_gen != _llm_load_generation:
        return None
    _configure_mlx_memory_sync()
    model, tokenizer = _warmup_llm_sync(model_id)
    sys_cache, sys_prefix = _build_system_prompt_cache(model, tokenizer, system_prompt=TRANSLATION_SYSTEM_PROMPT)
    llm_system_prompt_key = ("ja", "casual")
    return model, tokenizer, sys_cache, sys_prefix


def _switch_asr_sync(model_id: str, target_gen: int) -> tuple[bool, Any]:
    """Unload current ASR model before loading target ASR model on mlx_executor."""
    _unload_asr_sync()
    if target_gen != _asr_load_generation:
        return False, None
    loaded = _warmup_asr_model_sync(model_id)
    return True, loaded


def _status_payload() -> dict[str, Any]:
    short = _local_model_short_name(active_llm_model_id)
    asr_short = _asr_model_short_name(active_asr_model_id)
    if model_state == "loading":
        msg = (
            "Loading WhisperKit (ANE) model..."
            if asr_backend == "whisperkit"
            else f"Loading {asr_short} ASR model..."
        )
    elif model_state == "error":
        msg = f"Model error: {model_error or 'unknown error'}"
    elif llm_state == "loading":
        msg = f"Ready (Loading {short}...)"
    elif llm_state == "unloaded":
        msg = "Ready (LLM unloaded)"
    elif llm_state == "error":
        msg = f"Ready ({short} error)"
    else:
        msg = f"Ready ({short})"
    return {
        "type": "status",
        "state": model_state,
        "asr_backend": asr_backend,
        "asr_state": model_state,
        "asr_model": active_asr_model_id,
        "asr_models": ASR_MODELS,
        "llm_state": llm_state,
        "llm_model": active_llm_model_id,
        "local_models": LOCAL_MODELS,
        "vad_backend": vad_backend,
        "source_languages": SOURCE_LANGUAGES,
        "domain_presets": DOMAIN_PRESETS,
        "native_overlay_available": overlay_manager.is_available(),
        "overlay_open": overlay_manager.is_open,
        "overlay_click_through": overlay_manager.click_through,
        "message": msg,
    }


async def _broadcast_json(payload: dict[str, Any]) -> None:
    """Broadcast a JSON payload to all connected WebSocket clients, discarding dead sockets."""
    dead: list[WebSocket] = []
    for ws in list(connected_clients):
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        connected_clients.discard(ws)


async def _broadcast_status() -> None:
    await _broadcast_json(_status_payload())


async def _load_local_model_bg(target_model_id: str, my_gen: int) -> None:
    global llm_state, llm_error, llm_model, llm_tokenizer, llm_system_cache, llm_system_prefix_tokens, llm_system_prompt_key
    loop = asyncio.get_running_loop()
    try:
        logger.info("Starting MLX LLM warmup for %s (gen=%d)", target_model_id, my_gen)
        try:
            await asyncio.to_thread(_prefetch_local_model_sync, target_model_id)
        except Exception as exc:
            logger.warning("Pre-fetch for %s failed (falling back to mlx_lm.load): %s", target_model_id, exc)
        if my_gen != _llm_load_generation:
            return
        result = await loop.run_in_executor(mlx_executor, _switch_llm_sync, target_model_id, my_gen)
        if my_gen != _llm_load_generation or result is None:
            del result
            await loop.run_in_executor(mlx_executor, _clear_mlx_cache_sync)
            return
        llm_model, llm_tokenizer, llm_system_cache, llm_system_prefix_tokens = result
        llm_system_prompt_key = ("ja", "casual")
        llm_state = "ready"
        llm_error = None
        logger.info(
            "MLX LLM model ready: %s (sys_kv_cache=%s)",
            target_model_id,
            len(llm_system_prefix_tokens) if llm_system_prefix_tokens else 0,
        )
        await _broadcast_status()
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if my_gen == _llm_load_generation:
            llm_state = "error"
            llm_error = str(exc)
            logger.exception("Failed to warm up MLX LLM model %s", target_model_id)
            await _broadcast_status()


async def _broadcast_and_switch(target_model_id: str, my_gen: int) -> None:
    await _broadcast_status()
    await _load_local_model_bg(target_model_id, my_gen)


def _cancel_idle_unload_task() -> None:
    global _idle_unload_task
    try:
        cur = asyncio.current_task()
    except RuntimeError:
        cur = None
    if _idle_unload_task is not None and _idle_unload_task is not cur and not _idle_unload_task.done():
        _idle_unload_task.cancel()
    _idle_unload_task = None


async def unload_local_llm_async() -> None:
    """Safely unload Local MLX LLM weights on mlx_executor unless superseded by a newer load."""
    global _llm_load_generation, llm_state, llm_error, _llm_switch_task
    _cancel_idle_unload_task()
    _llm_load_generation += 1
    my_gen = _llm_load_generation
    if _llm_switch_task is not None and not _llm_switch_task.done():
        _llm_switch_task.cancel()
        try:
            await _llm_switch_task
        except BaseException:
            pass
        _llm_switch_task = None

    loop = asyncio.get_running_loop()

    def _unload_if_current() -> bool:
        if my_gen != _llm_load_generation:
            return False
        _unload_llm_sync()
        return True

    did_unload = await loop.run_in_executor(mlx_executor, _unload_if_current)
    if did_unload and my_gen == _llm_load_generation:
        llm_state = "unloaded"
        llm_error = None
        await _broadcast_status()


async def _idle_unload_worker(delay_sec: float) -> None:
    try:
        await asyncio.sleep(delay_sec)
        if capturing_clients:
            return
        await unload_local_llm_async()
    except asyncio.CancelledError:
        raise


def _schedule_idle_unload() -> None:
    global _idle_unload_task
    _cancel_idle_unload_task()
    if IDLE_LLM_UNLOAD_SEC <= 0 or capturing_clients:
        return
    if llm_state == "unloaded" and llm_model is None:
        return
    _idle_unload_task = asyncio.create_task(_idle_unload_worker(IDLE_LLM_UNLOAD_SEC))


def request_local_model_switch(target_model_id: str) -> bool:
    """Validate and schedule a background hot-swap of the local MLX LLM."""
    global active_llm_model_id, _llm_load_generation, llm_state, llm_error, _llm_switch_task
    if target_model_id not in ALLOWED_LOCAL_MODELS:
        return False
    _cancel_idle_unload_task()
    if target_model_id == active_llm_model_id and llm_state in {"loading", "ready"}:
        return False

    _llm_load_generation += 1
    my_gen = _llm_load_generation
    active_llm_model_id = target_model_id
    llm_state = "loading"
    llm_error = None
    _llm_switch_task = asyncio.create_task(_broadcast_and_switch(target_model_id, my_gen))
    return True


async def _load_asr_model_bg(target_model_id: str, my_gen: int) -> None:
    global asr_model, model_state, model_error
    loop = asyncio.get_running_loop()
    try:
        logger.info("Starting MLX ASR switch/warmup for %s (gen=%d)", target_model_id, my_gen)
        try:
            await asyncio.to_thread(_prefetch_asr_model_sync, target_model_id)
        except Exception as exc:
            logger.warning("ASR pre-fetch for %s failed (falling back to loader): %s", target_model_id, exc)
        if my_gen != _asr_load_generation:
            return
        ok, loaded = await loop.run_in_executor(mlx_executor, _switch_asr_sync, target_model_id, my_gen)
        if my_gen != _asr_load_generation or not ok:
            del loaded
            await loop.run_in_executor(mlx_executor, _clear_mlx_cache_sync)
            return
        asr_model = loaded
        model_state = "ready"
        model_error = None
        logger.info("MLX ASR model ready: %s", target_model_id)
        await _broadcast_status()
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if my_gen == _asr_load_generation:
            asr_model = None
            model_state = "error"
            model_error = str(exc)
            logger.exception("Failed to warm up MLX ASR model %s", target_model_id)
            await _broadcast_status()


async def _broadcast_and_switch_asr(target_model_id: str, my_gen: int) -> None:
    await _broadcast_status()
    await _load_asr_model_bg(target_model_id, my_gen)


def request_asr_model_switch(target_model_id: str) -> bool:
    """Validate and schedule a background hot-swap of the local MLX ASR model."""
    global active_asr_model_id, _asr_load_generation, model_state, model_error, _asr_switch_task
    if asr_backend != "mlx":
        return False
    if target_model_id not in ALLOWED_ASR_MODELS:
        return False
    if target_model_id == active_asr_model_id and model_state in {"loading", "ready"}:
        return False

    _asr_load_generation += 1
    my_gen = _asr_load_generation
    active_asr_model_id = target_model_id
    model_state = "loading"
    model_error = None
    _asr_switch_task = asyncio.create_task(_broadcast_and_switch_asr(target_model_id, my_gen))
    return True


async def _warmup_asr_bg() -> None:
    global model_state, model_error, asr_backend, active_asr_model_id, asr_model
    my_gen = _asr_load_generation
    target_model_id = active_asr_model_id
    loop = asyncio.get_running_loop()
    try:
        if my_gen != _asr_load_generation:
            return
        logger.info("Starting %s ASR warmup for %s (gen=%d)", asr_backend, target_model_id, my_gen)
        loaded = await loop.run_in_executor(
            _get_asr_executor(),
            _run_warmup_model_for_gen,
            my_gen,
            target_model_id,
        )
        if my_gen != _asr_load_generation:
            del loaded
            if _asr_shares_mlx_executor():
                await loop.run_in_executor(mlx_executor, _clear_mlx_cache_sync)
            return
        asr_model = loaded if asr_backend == "mlx" else None
        model_state = "ready"
        model_error = None
        logger.info("ASR model ready (%s): %s", asr_backend, target_model_id)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if my_gen != _asr_load_generation:
            return
        if asr_backend == "whisperkit" and ASR_BACKEND_ENV == "auto":
            logger.warning("WhisperKit ANE startup failed (%s); falling back to MLX ASR", exc)
            await loop.run_in_executor(asr_executor, _stop_whisperkit_server_sync)
            if my_gen != _asr_load_generation:
                return
            asr_backend = "mlx"
            fallback_model_id = _default_asr_model_id("mlx")
            active_asr_model_id = fallback_model_id
            await _broadcast_status()
            if my_gen != _asr_load_generation:
                return
            try:
                loaded = await loop.run_in_executor(
                    mlx_executor,
                    _run_warmup_model_for_gen,
                    my_gen,
                    fallback_model_id,
                )
                if my_gen != _asr_load_generation:
                    del loaded
                    await loop.run_in_executor(mlx_executor, _clear_mlx_cache_sync)
                    return
                asr_model = loaded
                model_state = "ready"
                model_error = None
                logger.info("Fallback MLX ASR model ready: %s", fallback_model_id)
            except asyncio.CancelledError:
                raise
            except Exception as mlx_exc:
                if my_gen != _asr_load_generation:
                    return
                asr_model = None
                model_state = "error"
                model_error = str(mlx_exc)
                logger.exception("Failed to warm up fallback MLX ASR model")
        else:
            if asr_backend == "whisperkit":
                await loop.run_in_executor(asr_executor, _stop_whisperkit_server_sync)
            if my_gen != _asr_load_generation:
                return
            asr_model = None
            model_state = "error"
            model_error = str(exc)
            logger.exception("Failed to warm up %s ASR model", asr_backend)
    if my_gen == _asr_load_generation:
        await _broadcast_status()


async def _startup_warmup() -> None:
    loop = asyncio.get_running_loop()

    if asr_backend == "whisperkit":
        # Overlap CoreML/ANE ASR warmup with Metal MLX LLM warmup on separate executors.
        async def _llm_phase() -> None:
            await loop.run_in_executor(mlx_executor, _configure_mlx_memory_sync)
            if _llm_load_generation == 0:
                await _load_local_model_bg(active_llm_model_id, 0)

        await asyncio.gather(_warmup_asr_bg(), _llm_phase())
        return

    # Shared-executor MLX mode: warm up MLX ASR first so ASR is ready immediately, then LLM.
    await loop.run_in_executor(mlx_executor, _configure_mlx_memory_sync)
    await _warmup_asr_bg()
    if _llm_load_generation == 0:
        await _load_local_model_bg(active_llm_model_id, 0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global http_client, _asr_load_generation
    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(15.0, connect=5.0),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )
    warmup_task = asyncio.create_task(_startup_warmup())
    try:
        yield
    finally:
        warmup_task.cancel()
        _cancel_idle_unload_task()
        _asr_load_generation += 1
        if _asr_switch_task is not None and not _asr_switch_task.done():
            _asr_switch_task.cancel()
        if _llm_switch_task is not None and not _llm_switch_task.done():
            _llm_switch_task.cancel()
        try:
            await overlay_manager.close()
        except Exception as exc:
            logger.debug("Overlay close during shutdown failed: %s", exc)
        try:
            await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(mlx_executor, _unload_llm_sync),
                timeout=3.0,
            )
        except Exception:
            _unload_llm_sync()
        try:
            await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(mlx_executor, _unload_asr_sync),
                timeout=3.0,
            )
        except Exception:
            _unload_asr_sync()
        try:
            await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(asr_executor, _stop_whisperkit_server_sync),
                timeout=5.0,
            )
        except Exception:
            _stop_whisperkit_server_sync()
        if http_client is not None:
            await http_client.aclose()
            http_client = None
        asr_executor.shutdown(wait=False)
        mlx_executor.shutdown(wait=False)


class _TimeValueT(ctypes.Structure):
    _fields_ = [("seconds", ctypes.c_int32), ("microseconds", ctypes.c_int32)]


class _MachTaskBasicInfo(ctypes.Structure):
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_max", ctypes.c_uint64),
        ("user_time", _TimeValueT),
        ("system_time", _TimeValueT),
        ("policy", ctypes.c_int32),
        ("suspend_count", ctypes.c_int32),
    ]


_MACH_TASK_BASIC_INFO = 20
_MACH_TASK_BASIC_INFO_COUNT = ctypes.sizeof(_MachTaskBasicInfo) // ctypes.sizeof(ctypes.c_int32)


def get_process_rss_mb() -> float:
    """Return live process resident set size (MB) via macOS mach_task_basic_info, with rusage fallback."""
    if sys.platform == "darwin":
        try:
            libc_path = ctypes.util.find_library("c")
            libc = ctypes.CDLL(libc_path) if libc_path else ctypes.CDLL(None)
            libc.mach_task_self.restype = ctypes.c_uint32
            libc.task_info.argtypes = [
                ctypes.c_uint32,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            libc.task_info.restype = ctypes.c_int32
            task = libc.mach_task_self()
            info = _MachTaskBasicInfo()
            count = ctypes.c_uint32(_MACH_TASK_BASIC_INFO_COUNT)
            kr = libc.task_info(task, _MACH_TASK_BASIC_INFO, ctypes.byref(info), ctypes.byref(count))
            if kr == 0 and info.resident_size > 0:
                return round(info.resident_size / (1024 * 1024), 2)
        except Exception as exc:
            logger.debug("mach_task_basic_info failed, falling back to getrusage: %s", exc)

    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
    return round(raw_rss / divisor, 2)


def _safe_mlx_mb(fn: Callable[[], int]) -> float:
    try:
        return round(float(fn()) / (1024 * 1024), 2)
    except Exception:
        return 0.0


app = FastAPI(title="JP → 繁體中文 Live Translator", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(http://(127\.0\.0\.1|localhost)(:\d+)?|chrome-extension://.*)$",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "model_state": model_state,
            "model_loaded": model_state == "ready",
            "model": active_asr_model_id,
            "asr_backend": asr_backend,
            "asr_state": model_state,
            "asr_model": active_asr_model_id,
            "asr_models": ASR_MODELS,
            "error": model_error,
            "llm_state": llm_state,
            "llm_model": active_llm_model_id,
            "local_models": LOCAL_MODELS,
            "llm_error": llm_error,
            "vad_backend": vad_backend,
            "source_languages": SOURCE_LANGUAGES,
            "domain_presets": DOMAIN_PRESETS,
        }
    )


@app.get("/memory")
async def memory_status() -> JSONResponse:
    return JSONResponse(
        {
            "process_rss_mb": get_process_rss_mb(),
            "mlx_active_mb": _safe_mlx_mb(mx.get_active_memory),
            "mlx_peak_mb": _safe_mlx_mb(mx.get_peak_memory),
            "mlx_cache_mb": _safe_mlx_mb(mx.get_cache_memory),
            "llm_loaded": llm_model is not None and llm_state == "ready",
            "llm_state": llm_state,
            "llm_model": active_llm_model_id,
            "active_connections": len(connected_clients),
            "dropped_chunks": total_dropped_chunks,
        }
    )


@app.post("/reset")
async def reset_all_sessions() -> JSONResponse:
    reset_count = 0
    for ws_conn, reset_fn in list(_connection_reset_handlers.items()):
        capturing_clients.discard(ws_conn)
        try:
            await reset_fn()
            reset_count += 1
        except Exception as exc:
            logger.debug("Session reset failed for client: %s", exc)
    await unload_local_llm_async()
    return JSONResponse(
        {
            "status": "ok",
            "llm_state": llm_state,
            "reset_connections": reset_count,
        }
    )


@dataclass
class SegmentOutput:
    audio: np.ndarray
    elapsed_sec: float
    generation: int
    duration_sec: float = 0.0
    session_gen: int = 1


@dataclass
class AudioSegmenter:
    """Silero neural VAD (with adaptive RMS fallback) and valley-splitting chunker for 16kHz mono float32."""

    pause_sec: float = 0.50
    max_chunk_sec: float = 6.0
    frame_samples: int = 512  # 32 ms at 16kHz (Silero v5/v6 fixed window)
    preroll_samples: int = 5120  # 10 frames (~320 ms)
    min_speech_sec: float = 0.45
    interim_min_sec: float = 0.85
    interim_interval_sec: float = 0.90
    valley_search_sec: float | None = None
    vad_nonspeech_reset_frames: int = 64  # ~2.05s at 32ms/frame; prevents Silero LSTM drift

    noise_floor: float = 0.005
    in_speech: bool = False
    silence_samples: int = 0
    total_samples: int = 0
    generation: int = 0
    last_interim_at: float = 0.0
    vad_backend: str = field(init=False, default="silero")

    _vad: SileroVoiceActivityDetector | None = field(init=False, default=None, repr=False)
    _pending: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    _preroll: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=10))
    _preroll_probs: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    _speech_buf: list[np.ndarray] = field(default_factory=list)
    _speech_probs: list[float] = field(default_factory=list)
    _speech_samples: int = 0
    _speech_streak: int = 0
    _nonspeech_frames: int = 0

    def __post_init__(self) -> None:
        try:
            self._vad = SileroVoiceActivityDetector()
            self.vad_backend = "silero"
        except Exception as exc:
            logger.warning("SileroVoiceActivityDetector init failed, falling back to RMS: %s", exc)
            self._vad = None
            self.vad_backend = "rms"

    def update_config(self, pause_sec: float | None = None, max_chunk_sec: float | None = None) -> None:
        if pause_sec is not None:
            try:
                self.pause_sec = float(np.clip(float(pause_sec), 0.25, 1.20))
            except (TypeError, ValueError):
                pass
        if max_chunk_sec is not None:
            try:
                self.max_chunk_sec = float(np.clip(float(max_chunk_sec), 3.0, 10.0))
            except (TypeError, ValueError):
                pass

    def add_pcm(self, pcm_bytes: bytes) -> tuple[list[SegmentOutput], SegmentOutput | None]:
        """Consume Int16 LE 16kHz mono bytes; return (final_chunks, optional_interim)."""
        if not pcm_bytes:
            return [], None

        usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable_len == 0:
            return [], None

        samples = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
        if self._pending.size > 0:
            self._pending = np.concatenate([self._pending, samples])
        else:
            self._pending = samples

        finals: list[SegmentOutput] = []
        while self._pending.size >= self.frame_samples:
            frame = self._pending[: self.frame_samples]
            self._pending = self._pending[self.frame_samples :]
            self.total_samples += self.frame_samples
            chunk = self._process_frame(frame)
            if chunk is not None:
                finals.append(chunk)

        interim: SegmentOutput | None = None
        if not finals and self.in_speech and self._speech_buf:
            now = time.monotonic()
            if (
                self._speech_samples >= int(self.interim_min_sec * SAMPLE_RATE)
                and (
                    self.last_interim_at == 0.0
                    or (now - self.last_interim_at) >= self.interim_interval_sec
                )
            ):
                self.last_interim_at = now
                audio = np.concatenate(self._speech_buf)
                interim = SegmentOutput(
                    audio=audio,
                    elapsed_sec=self.total_samples / SAMPLE_RATE,
                    generation=self.generation,
                    duration_sec=round(len(audio) / SAMPLE_RATE, 4),
                )

        return finals, interim

    def _process_frame(self, frame: np.ndarray) -> SegmentOutput | None:
        rms = float(np.sqrt(np.mean(frame * frame)))
        prob = float(self._vad.process_samples(frame)) if self._vad is not None else 0.0

        if not self.in_speech:
            if self._vad is not None:
                if prob >= 0.50:
                    self._nonspeech_frames = 0
                    self._speech_streak += 1
                    if self._speech_streak >= 2:
                        self.in_speech = True
                        self.silence_samples = 0
                        preroll_frames = list(self._preroll)
                        preroll_probs = list(self._preroll_probs)
                        self._preroll.clear()
                        self._preroll_probs.clear()
                        self._speech_buf = preroll_frames + [frame]
                        self._speech_probs = preroll_probs + [prob]
                        self._speech_samples = sum(len(x) for x in self._speech_buf)
                        self.last_interim_at = 0.0
                    else:
                        self._preroll.append(frame)
                        self._preroll_probs.append(prob)
                else:
                    self._speech_streak = 0
                    self._preroll.append(frame)
                    self._preroll_probs.append(prob)
                    self._nonspeech_frames += 1
                    if (
                        self.vad_nonspeech_reset_frames > 0
                        and self._nonspeech_frames >= self.vad_nonspeech_reset_frames
                    ):
                        self._reset_vad_state()
            else:
                # RMS fallback mode
                self.noise_floor = float(np.clip(self.noise_floor * 0.96 + rms * 0.04, 0.002, 0.025))
                speech_thresh = max(0.008, self.noise_floor * 2.2)
                if rms >= speech_thresh:
                    self.in_speech = True
                    self.silence_samples = 0
                    self._speech_streak = 1
                    preroll_frames = list(self._preroll)
                    preroll_probs = list(self._preroll_probs)
                    self._preroll.clear()
                    self._preroll_probs.clear()
                    self._speech_buf = preroll_frames + [frame]
                    self._speech_probs = preroll_probs + [0.0]
                    self._speech_samples = sum(len(x) for x in self._speech_buf)
                    self.last_interim_at = 0.0
                else:
                    self._speech_streak = 0
                    self._preroll.append(frame)
                    self._preroll_probs.append(0.0)
            return None

        # Currently in speech
        self._speech_buf.append(frame)
        self._speech_probs.append(prob)
        self._speech_samples += len(frame)

        if self._vad is not None:
            if prob < 0.35:
                self.silence_samples += len(frame)
            else:
                self.silence_samples = 0
        else:
            speech_thresh = max(0.008, self.noise_floor * 2.2)
            if rms < speech_thresh:
                self.silence_samples += len(frame)
                self.noise_floor = float(np.clip(self.noise_floor * 0.99 + rms * 0.01, 0.002, 0.025))
            else:
                self.silence_samples = 0

        pause_samples = int(self.pause_sec * SAMPLE_RATE)
        min_samples = int(self.min_speech_sec * SAMPLE_RATE)
        max_samples = int(self.max_chunk_sec * SAMPLE_RATE)

        if self.silence_samples >= pause_samples and self._speech_samples >= min_samples:
            audio = np.concatenate(self._speech_buf)
            keep_tail = int(0.25 * SAMPLE_RATE)
            trim = max(0, self.silence_samples - keep_tail)
            if trim > 0 and len(audio) - trim >= int(0.35 * SAMPLE_RATE):
                audio = audio[:-trim]
            self._reset_speech()
            self._reset_vad_state()
            self.generation += 1
            return SegmentOutput(
                audio=audio,
                elapsed_sec=self.total_samples / SAMPLE_RATE,
                generation=self.generation,
                duration_sec=round(len(audio) / SAMPLE_RATE, 4),
            )

        if self._speech_samples >= max_samples:
            split_frame = self._find_valley_split_frame()
            emit_audio = np.concatenate(self._speech_buf[:split_frame])
            rem_frames = self._speech_buf[split_frame:]
            rem_probs = self._speech_probs[split_frame:]
            self._speech_buf = rem_frames
            self._speech_probs = rem_probs
            self._reset_vad_state()
            if self._vad is not None and rem_frames:
                for rem_frame in rem_frames[-4:]:
                    if len(rem_frame) == self.frame_samples:
                        self._vad.process_samples(rem_frame)
            rem_samples = sum(len(x) for x in rem_frames)
            self._speech_samples = rem_samples
            self.silence_samples = 0
            self.last_interim_at = 0.0
            self.generation += 1
            return SegmentOutput(
                audio=emit_audio,
                elapsed_sec=(self.total_samples - rem_samples) / SAMPLE_RATE,
                generation=self.generation,
                duration_sec=round(len(emit_audio) / SAMPLE_RATE, 4),
            )

        return None

    def _find_valley_split_frame(self) -> int:
        """Find frame boundary in the search window (after >= 2.0s) with lowest speech_prob, tie-broken by RMS."""
        num_frames = len(self._speech_buf)
        if num_frames <= 1:
            return num_frames

        effective_valley_sec = (
            self.valley_search_sec
            if self.valley_search_sec is not None
            else (1.6 if self.max_chunk_sec >= 5.5 else 1.2)
        )
        min_skip_frames = max(1, int(2.0 * SAMPLE_RATE) // self.frame_samples)
        search_frames = max(1, int(effective_valley_sec * SAMPLE_RATE) // self.frame_samples)
        start_frame = max(min_skip_frames, num_frames - search_frames)
        if start_frame >= num_frames:
            return num_frames

        best_idx = num_frames - 1
        best_key = (float("inf"), float("inf"))
        for i in range(start_frame, num_frames):
            frame = self._speech_buf[i]
            prob = self._speech_probs[i] if i < len(self._speech_probs) else 0.0
            rms = float(np.sqrt(np.mean(frame * frame)))
            key = (prob, rms)
            if key < best_key:
                best_key = key
                best_idx = i

        return best_idx + 1

    def _reset_vad_state(self) -> None:
        self._nonspeech_frames = 0
        if self._vad is not None:
            try:
                self._vad.reset()
            except Exception as exc:
                logger.debug("Silero VAD reset failed: %s", exc)

    def _reset_speech(self) -> None:
        self.in_speech = False
        self.silence_samples = 0
        self._speech_buf = []
        self._speech_probs = []
        self._speech_samples = 0
        self._speech_streak = 0
        self.last_interim_at = 0.0

    def reset(self, reset_clock: bool = True) -> None:
        """Reset all pending buffers, VAD RNN state, noise floor, and optionally audio sample clock."""
        self._pending = np.empty(0, dtype=np.float32)
        self._preroll.clear()
        self._preroll_probs.clear()
        self._reset_speech()
        self.noise_floor = 0.005
        self._reset_vad_state()
        self.generation += 1
        if reset_clock:
            self.total_samples = 0

    def flush(self) -> SegmentOutput | None:
        """Emit any remaining buffered speech >= 0.35s."""
        if self._pending.size > 0:
            self.total_samples += self._pending.size
            if self.in_speech:
                self._speech_buf.append(self._pending)
                self._speech_probs.append(0.0)
                self._speech_samples += self._pending.size
            self._pending = np.empty(0, dtype=np.float32)

        if self._speech_samples >= int(0.35 * SAMPLE_RATE) and self._speech_buf:
            audio = np.concatenate(self._speech_buf)
            self._reset_speech()
            self._reset_vad_state()
            self.generation += 1
            return SegmentOutput(
                audio=audio,
                elapsed_sec=self.total_samples / SAMPLE_RATE,
                generation=self.generation,
                duration_sec=round(len(audio) / SAMPLE_RATE, 4),
            )

        self._reset_speech()
        self._reset_vad_state()
        self._preroll.clear()
        self._preroll_probs.clear()
        return None


def _pcm_float32_to_wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode 16kHz mono float32 audio into an in-memory 16-bit PCM WAV byte buffer."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _supports_kwarg(fn: Any, orig_fn: Any, kwarg: str) -> bool:
    """Return True if fn is the unpatched original or accepts kwarg / **kwargs."""
    if fn is orig_fn:
        return True
    sig = _resolve_callable_signature(fn)
    if sig is None:
        return False
    params = sig.parameters
    return kwarg in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


_REPEAT_MOTIF_RE = re.compile(r"(.{1,3})\1{5,}")


def _compute_asr_max_tokens(audio_samples: int) -> int:
    """Bound Cohere ASR greedy decode tokens proportionally to chunk duration to prevent mlx_executor stalls."""
    dur_sec = max(0.0, float(audio_samples) / float(SAMPLE_RATE))
    return min(256, max(64, int(round(dur_sec * 24.0))))


def _is_repetitive_vocalization(text: str) -> bool:
    """Detect runaway moan/scream token repetition loops while preserving short Japanese backchannels."""
    norm = _normalize_ja(text)
    if len(norm) < 8:
        return False
    counts: dict[str, int] = {}
    for ch in norm:
        counts[ch] = counts.get(ch, 0) + 1
    if max(counts.values()) >= 0.85 * len(norm):
        return True
    if len(norm) >= 12:
        matched_len = sum(len(m.group(0)) for m in _REPEAT_MOTIF_RE.finditer(norm))
        if matched_len >= 0.85 * len(norm):
            return True
    return False


def _is_strict_hallucination(norm: str, source_lang: str) -> bool:
    if not norm:
        return False
    if source_lang == "ja":
        return norm in STRICT_HALLUCINATION_PHRASES
    lowered = norm.lower()
    return lowered in STRICT_HALLUCINATION_PHRASES or lowered in MULTILINGUAL_STRICT_HALLUCINATION_PHRASES


def _filter_whisper_segments(result: dict[str, Any], chunk_rms: float, source_lang: str = "ja") -> str:
    """Apply shared hallucination and confidence filtering to Whisper verbose_json/MLX result."""
    segments = result.get("segments") or []
    kept_texts: list[str] = []

    if segments:
        for seg in segments:
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            no_speech_prob = float(seg.get("no_speech_prob", 0.0))
            avg_logprob = float(seg.get("avg_logprob", 0.0))
            compression_ratio = float(seg.get("compression_ratio", 1.0))

            if no_speech_prob > 0.65 or avg_logprob < -1.25 or compression_ratio > 2.4:
                continue

            norm = _normalize_ja(text)
            if not norm:
                continue
            if _is_strict_hallucination(norm, source_lang) and (no_speech_prob > 0.3 or chunk_rms < 0.015):
                continue
            if norm in SOFT_HALLUCINATION_PHRASES and (no_speech_prob > 0.45 and chunk_rms < 0.012):
                continue
            kept_texts.append(text)
    else:
        raw_text = (result.get("text") or "").strip()
        norm = _normalize_ja(raw_text)
        if raw_text and norm and not (_is_strict_hallucination(norm, source_lang) and chunk_rms < 0.015):
            kept_texts.append(raw_text)

    joined = "".join(kept_texts).strip()
    if _is_repetitive_vocalization(joined):
        return ""
    return joined


def _transcribe_ja_whisperkit(
    audio: np.ndarray,
    initial_prompt: str | None = None,
    source_lang: str = "ja",
) -> dict[str, Any]:
    """Run Whisper transcription on ANE via managed whisperkit-cli serve /v1/audio/transcriptions."""
    global _whisperkit_call_count
    client = _whisperkit_sync_client
    if client is None:
        raise RuntimeError("WhisperKit server is not running")

    wav_bytes = _pcm_float32_to_wav_bytes(audio, sample_rate=SAMPLE_RATE)
    form_data: dict[str, str] = {
        "model": WHISPERKIT_MODEL,
        "temperature": "0",
        "response_format": "verbose_json",
    }
    if source_lang != "auto":
        form_data["language"] = source_lang
    if WHISPERKIT_USE_PROMPT and initial_prompt:
        form_data["prompt"] = initial_prompt

    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("chunk.wav", wav_bytes, "audio/wav")},
        data=form_data,
    )
    resp.raise_for_status()
    _whisperkit_call_count += 1
    if _whisperkit_call_count % 20 == 0:
        _sweep_whisperkit_tmpdir()
    payload = resp.json()
    return payload if isinstance(payload, dict) else {}


_ORIGINAL_TRANSCRIBE_JA_WHISPERKIT = _transcribe_ja_whisperkit


def _transcribe_ja_cohere(audio: np.ndarray, chunk_rms: float, source_lang: str = "ja") -> str:
    """Run multilingual ASR via loaded Cohere Transcribe 2 MLX model on mlx_executor."""
    model = asr_model
    if model is None:
        raise RuntimeError("Cohere ASR model is not loaded")

    result = model.generate(
        audio,
        language=source_lang,
        transcript_mode="clean",
        word_timestamps=False,
        max_tokens=_compute_asr_max_tokens(audio.size),
    )
    try:
        if mx.get_cache_memory() > MLX_CLEAR_CACHE_THRESHOLD_BYTES:
            mx.clear_cache()
    except Exception:
        pass

    text = (getattr(result, "text", None) or (result if isinstance(result, str) else "") or "").strip()
    norm = _normalize_ja(text)
    if not norm:
        return ""
    if _is_repetitive_vocalization(text):
        return ""
    if _is_strict_hallucination(norm, source_lang) and chunk_rms < 0.015:
        return ""
    return text


_ORIGINAL_TRANSCRIBE_JA_COHERE = _transcribe_ja_cohere


def transcribe_ja(
    audio: np.ndarray,
    initial_prompt: str | None = None,
    expected_asr_gen: int | None = None,
    source_lang: str = "ja",
) -> str:
    """Run ASR (WhisperKit ANE or MLX Cohere/Whisper) on 16kHz mono float32 with hallucination filtering."""
    backend = asr_backend
    model_id = active_asr_model_id
    if expected_asr_gen is not None and expected_asr_gen != _asr_load_generation:
        return ""
    if audio.size < 4800:
        return ""

    chunk_rms = float(np.sqrt(np.mean(audio * audio)))
    if chunk_rms < 0.002:
        return ""

    if backend == "whisperkit":
        if _supports_kwarg(_transcribe_ja_whisperkit, _ORIGINAL_TRANSCRIBE_JA_WHISPERKIT, "source_lang"):
            result = _transcribe_ja_whisperkit(audio, initial_prompt=initial_prompt, source_lang=source_lang)
        else:
            result = _transcribe_ja_whisperkit(audio, initial_prompt=initial_prompt)
        return _filter_whisper_segments(result, chunk_rms, source_lang=source_lang)

    if _asr_model_engine(model_id) == "whisper":
        kwargs: dict[str, Any] = {
            "path_or_hf_repo": model_id,
            "condition_on_previous_text": False,
            "temperature": 0.0,
        }
        if source_lang != "auto":
            kwargs["language"] = source_lang
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        result = mlx_whisper.transcribe(audio, **kwargs)
        return _filter_whisper_segments(result, chunk_rms, source_lang=source_lang)

    if _supports_kwarg(_transcribe_ja_cohere, _ORIGINAL_TRANSCRIBE_JA_COHERE, "source_lang"):
        return _transcribe_ja_cohere(audio, chunk_rms, source_lang=source_lang)
    return _transcribe_ja_cohere(audio, chunk_rms)


_ORIGINAL_TRANSCRIBE_JA = transcribe_ja


def _transcribe_ja_for_gen(
    audio: np.ndarray,
    initial_prompt: str | None,
    expected_asr_gen: int,
    source_lang: str = "ja",
) -> str:
    if expected_asr_gen != _asr_load_generation:
        return ""
    if transcribe_ja is _ORIGINAL_TRANSCRIBE_JA:
        return transcribe_ja(audio, initial_prompt, expected_asr_gen=expected_asr_gen, source_lang=source_lang)
    kwargs: dict[str, Any] = {}
    if _supports_kwarg(transcribe_ja, _ORIGINAL_TRANSCRIBE_JA, "expected_asr_gen"):
        kwargs["expected_asr_gen"] = expected_asr_gen
    if _supports_kwarg(transcribe_ja, _ORIGINAL_TRANSCRIBE_JA, "source_lang"):
        kwargs["source_lang"] = source_lang
    return transcribe_ja(audio, initial_prompt, **kwargs)


def _compute_local_max_tokens(text: str) -> int:
    cap = max(160, MERGE_MAX_CHARS + 40)
    return min(cap, max(48, len((text or "").strip()) * 3))


async def _translate_local_streaming(
    text: str,
    recent_context: Sequence[tuple[str, str]],
    on_delta: Callable[[str], Awaitable[None]] | None = None,
    cancel_event: threading.Event | None = None,
    max_turns: int | None = None,
    timeout_sec: float | None = None,
    source_lang: str = "ja",
    domain_preset: str = "casual",
) -> str:
    """Stream translation via Local MLX LLM on the single-worker mlx_executor."""
    model = llm_model
    tokenizer = llm_tokenizer
    model_id = active_llm_model_id

    if model is None or tokenizer is None:
        raise RuntimeError("Local MLX LLM is not loaded")

    effective_timeout = LOCAL_MT_TIMEOUT_SEC if timeout_sec is None else float(timeout_sec)
    prompt_key = (source_lang, domain_preset)
    sys_prompt = get_translation_system_prompt(source_lang, domain_preset)

    loop = asyncio.get_running_loop()
    delta_queue: asyncio.Queue[str | None] = asyncio.Queue()
    turns = _local_context_turns(model_id) if max_turns is None else max(0, max_turns)
    messages = _build_chat_messages(text, recent_context, max_turns=turns, system_prompt=sys_prompt)
    prompt_text = _apply_qwen_chat_template(tokenizer, messages)
    sampler = make_sampler(temp=0.15)
    logits_processors = make_logits_processors(repetition_penalty=1.08, repetition_context_size=40)
    max_tokens = _compute_local_max_tokens(text)

    def _run_sync() -> str:
        global llm_system_cache, llm_system_prefix_tokens, llm_system_prompt_key
        raw_acc = ""
        last_emit_at = 0.0
        last_emitted = ""
        cancelled = False
        timed_out = False
        gen_prompt: Any = prompt_text
        gen_cache: list[Any] | None = None

        local_sys_cache = llm_system_cache
        local_sys_prefix = llm_system_prefix_tokens
        if local_sys_cache is not None and llm_system_prompt_key is None and prompt_key == ("ja", "casual"):
            pass  # Preserve unit-test-injected cache
        elif llm_system_prompt_key != prompt_key or local_sys_cache is None:
            rebuilt_cache, rebuilt_prefix = _build_system_prompt_cache(model, tokenizer, system_prompt=sys_prompt)
            local_sys_cache = rebuilt_cache
            local_sys_prefix = rebuilt_prefix
            if llm_model is model:
                llm_system_cache = rebuilt_cache
                llm_system_prefix_tokens = rebuilt_prefix
                llm_system_prompt_key = prompt_key

        if local_sys_cache is not None and local_sys_prefix:
            try:
                bos = getattr(tokenizer, "bos_token", None)
                add_sp = bos is None or not prompt_text.startswith(bos)
                full_tokens = list(tokenizer.encode(prompt_text, add_special_tokens=add_sp))
                if len(full_tokens) > len(local_sys_prefix) and full_tokens[: len(local_sys_prefix)] == local_sys_prefix:
                    gen_prompt = full_tokens[len(local_sys_prefix) :]
                    gen_cache = _clone_prompt_cache(local_sys_cache)
            except Exception as exc:
                logger.debug("Prefix KV cache match skipped: %s", exc)
                gen_prompt = prompt_text
                gen_cache = None

        gen_kwargs: dict[str, Any] = {
            "prompt": gen_prompt,
            "max_tokens": max_tokens,
            "sampler": sampler,
            "logits_processors": logits_processors,
        }
        if gen_cache is not None:
            gen_kwargs["prompt_cache"] = gen_cache

        t_start = time.monotonic()
        try:
            for resp in mlx_lm.stream_generate(model, tokenizer, **gen_kwargs):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                raw_acc += resp.text
                clean = _sanitize_zh_output(_strip_think_tags(raw_acc))
                if on_delta is not None and clean and clean != last_emitted:
                    now = time.monotonic()
                    if (now - last_emit_at) >= 0.04:
                        last_emit_at = now
                        last_emitted = clean
                        loop.call_soon_threadsafe(delta_queue.put_nowait, clean)
                if effective_timeout > 0 and (time.monotonic() - t_start) >= effective_timeout:
                    timed_out = True
                    break
        finally:
            gen_cache = None
            try:
                if mx.get_cache_memory() > MLX_CLEAR_CACHE_THRESHOLD_BYTES:
                    mx.clear_cache()
            except Exception:
                pass
            loop.call_soon_threadsafe(delta_queue.put_nowait, None)

        if cancelled or (cancel_event is not None and cancel_event.is_set()):
            return ""
        final_clean = _sanitize_zh_output(_strip_think_tags(raw_acc))
        if timed_out:
            if len(final_clean) >= 2:
                logger.warning("Local MLX LLM hit %.1fs deadline; returning partial output", effective_timeout)
                return final_clean
            raise TimeoutError(f"Local MLX LLM exceeded {effective_timeout:.1f}s deadline")
        return final_clean

    async def _consume_deltas() -> None:
        while True:
            delta_text = await delta_queue.get()
            if delta_text is None:
                break
            if cancel_event is not None and cancel_event.is_set():
                continue
            if on_delta is not None:
                await on_delta(delta_text)

    consumer_task = asyncio.create_task(_consume_deltas())
    try:
        final_text = await loop.run_in_executor(mlx_executor, _run_sync)
    except asyncio.CancelledError:
        if cancel_event is not None:
            cancel_event.set()
        consumer_task.cancel()
        raise
    finally:
        if not consumer_task.done():
            try:
                await consumer_task
            except asyncio.CancelledError:
                pass
    return final_text


_ORIGINAL_TRANSLATE_LOCAL_STREAMING = _translate_local_streaming


async def _translate_gemini_sse(
    text: str,
    gemini_model: str,
    gemini_api_key: str,
    recent_context: Sequence[tuple[str, str]],
    on_delta: Callable[[str], Awaitable[None]] | None = None,
    source_lang: str = "ja",
    domain_preset: str = "casual",
) -> str:
    """Stream translation from Gemini SSE endpoint over shared http_client without blocking mlx_executor."""
    model_name = gemini_model if gemini_model in {"gemini-2.5-flash", "gemini-2.5-flash-lite"} else "gemini-2.5-flash"
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:streamGenerateContent?alt=sse&key={gemini_api_key}"
    )
    sys_prompt = get_translation_system_prompt(source_lang, domain_preset)

    contents: list[dict[str, Any]] = []
    for ctx_ja, ctx_zh in list(recent_context)[-6:]:
        if ctx_ja and ctx_zh:
            contents.append({"role": "user", "parts": [{"text": ctx_ja}]})
            contents.append({"role": "model", "parts": [{"text": ctx_zh}]})
    contents.append({"role": "user", "parts": [{"text": text}]})

    payload = {
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.15,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }

    async def _stream_with_client(client: httpx.AsyncClient) -> str:
        acc = ""
        last_emit_at = 0.0
        last_emitted = ""
        async with client.stream("POST", url, json=payload, timeout=15.0) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                candidates = event.get("candidates") or []
                if not candidates:
                    continue
                content = candidates[0].get("content") or {}
                parts = content.get("parts") or []
                chunk = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
                if not chunk:
                    continue
                acc += chunk
                clean = _sanitize_zh_output(_strip_think_tags(acc))
                if on_delta is not None and clean and clean != last_emitted:
                    now = time.monotonic()
                    if (now - last_emit_at) >= 0.04:
                        last_emit_at = now
                        last_emitted = clean
                        await on_delta(clean)

        final_zh = _sanitize_zh_output(_strip_think_tags(acc))
        if not final_zh:
            raise ValueError("Empty response from Gemini SSE stream")
        return final_zh

    if http_client is not None:
        return await _stream_with_client(http_client)
    async with httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=5.0)) as temp_client:
        return await _stream_with_client(temp_client)


_ORIGINAL_TRANSLATE_GEMINI_SSE = _translate_gemini_sse


async def translate_ja_to_zh_tw(
    text: str,
    engine: str,
    gemini_api_key: str,
    recent_context: Sequence[tuple[str, str]],
    gemini_model: str = "gemini-2.5-flash",
    on_delta: Callable[[str], Awaitable[None]] | None = None,
    cancel_event: threading.Event | None = None,
    max_context_turns: int | None = None,
    source_lang: str = "ja",
    domain_preset: str = "casual",
) -> tuple[str, str | None]:
    """Translate source-language text to Taiwanese Traditional Chinese. Returns (zh_text, warning_message)."""
    if not text:
        return "", None

    if engine == "gemini":
        if not gemini_api_key:
            return "", "Gemini API key is missing."
        try:
            gemini_kwargs: dict[str, Any] = {
                "gemini_model": gemini_model,
                "gemini_api_key": gemini_api_key,
                "recent_context": recent_context,
                "on_delta": on_delta,
            }
            if _supports_kwarg(_translate_gemini_sse, _ORIGINAL_TRANSLATE_GEMINI_SSE, "source_lang"):
                gemini_kwargs["source_lang"] = source_lang
            if _supports_kwarg(_translate_gemini_sse, _ORIGINAL_TRANSLATE_GEMINI_SSE, "domain_preset"):
                gemini_kwargs["domain_preset"] = domain_preset
            zh = await _translate_gemini_sse(text, **gemini_kwargs)
            return zh, None
        except Exception as exc:
            logger.warning("Gemini translation failed: %s", exc)
            return "", f"Gemini API error ({exc})."

    # Default / pure-local MLX LLM engine (also handles any unrecognized legacy engine name).
    if llm_state == "ready" and llm_model is not None and llm_tokenizer is not None:
        try:
            local_kwargs: dict[str, Any] = {
                "on_delta": on_delta,
                "cancel_event": cancel_event,
            }
            if max_context_turns is not None:
                local_kwargs["max_turns"] = max_context_turns
            if _supports_kwarg(_translate_local_streaming, _ORIGINAL_TRANSLATE_LOCAL_STREAMING, "source_lang"):
                local_kwargs["source_lang"] = source_lang
            if _supports_kwarg(_translate_local_streaming, _ORIGINAL_TRANSLATE_LOCAL_STREAMING, "domain_preset"):
                local_kwargs["domain_preset"] = domain_preset
            zh = await _translate_local_streaming(text, recent_context, **local_kwargs)
            if cancel_event is not None and cancel_event.is_set():
                return "", None
            if zh:
                return zh, None
            raise ValueError("Empty response from Local MLX LLM")
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                return "", None
            logger.warning("Local LLM translation failed: %s", exc)
            return "", f"Local LLM error ({exc})."
    return "", None


_ORIGINAL_TRANSLATE_JA_TO_ZH_TW = translate_ja_to_zh_tw


@dataclass
class FinalAsrItem:
    ja: str
    elapsed_sec: float
    asr_ms: int
    finalized_at: float
    duration_sec: float = 0.0
    session_gen: int = 1
    end_elapsed_sec: float | None = None
    source_lang: str = "ja"


@dataclass
class PendingMerge:
    id: int
    ja: str
    zh: str
    elapsed_sec: float
    created_at: float
    end_elapsed_sec: float = 0.0
    merge_count: int = 0
    asr_ms: int = 0
    source_lang: str = "ja"


def _is_within_merge_gap(prev_end_elapsed: float, prev_finalized_at: float, next_item: FinalAsrItem) -> bool:
    if next_item.duration_sec > 0.0:
        part2_start_sec = max(0.0, next_item.elapsed_sec - next_item.duration_sec)
        return (part2_start_sec - prev_end_elapsed) <= MERGE_MAX_GAP_SEC
    return (next_item.finalized_at - prev_finalized_at) <= MERGE_MAX_GAP_SEC


def _extract_overlay_state(data: dict[str, Any]) -> dict[str, Any]:
    """Extract validated native overlay state fields from an incoming WebSocket message."""
    state: dict[str, Any] = {}
    lines = data.get("lines")
    if isinstance(lines, list):
        safe_lines: list[dict[str, Any]] = []
        for item in lines:
            if isinstance(item, dict):
                safe_item = {
                    k: v
                    for k, v in item.items()
                    if isinstance(k, str) and isinstance(v, (str, int, float, bool))
                }
                if "ja" in safe_item:
                    safe_item["ja"] = str(safe_item["ja"])
                if "zh" in safe_item:
                    safe_item["zh"] = str(safe_item["zh"])
                safe_lines.append(safe_item)
        state["lines"] = safe_lines
    font_size = data.get("font_size")
    if isinstance(font_size, (int, float)) and not isinstance(font_size, bool):
        state["font_size"] = max(10, min(72, int(font_size)))
    show_ja = data.get("show_ja")
    if isinstance(show_ja, bool):
        state["show_ja"] = show_ja
    opacity_mode = data.get("opacity_mode")
    if isinstance(opacity_mode, str) and opacity_mode.strip():
        state["opacity_mode"] = opacity_mode.strip()
    click_through = data.get("click_through")
    if isinstance(click_through, bool):
        state["click_through"] = click_through
    return state


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    global total_dropped_chunks, active_llm_model_id
    await ws.accept()
    connected_clients.add(ws)
    await ws.send_json(_status_payload())

    loop = asyncio.get_running_loop()
    segmenter = AudioSegmenter()
    config: dict[str, Any] = {
        "engine": "local",
        "gemini_model": "gemini-2.5-flash",
        "gemini_api_key": "",
        "clause_refinement": True,
        "source_lang": "ja",
        "domain_preset": "casual",
    }
    recent_context: list[tuple[str, str]] = []
    recent_ja_asr: list[str] = []
    session_gen = 1
    final_id = 0
    pending_finals = 0
    mt_in_flight_gen: int | None = None
    latest_interim: SegmentOutput | None = None
    pending_merge: PendingMerge | None = None
    pending_merge_gen = 1
    peeked_item: FinalAsrItem | None = None
    active_interim_cancel: threading.Event | None = None
    active_mt_cancel: threading.Event | None = None
    asr_stop_requested = False
    disconnect_event = threading.Event()
    last_interim_asr_at = 0.0
    last_final_asr_at = 0.0

    final_queue: asyncio.Queue[SegmentOutput] = asyncio.Queue()
    mt_queue: asyncio.Queue[FinalAsrItem | None] = asyncio.Queue()
    asr_wake_event = asyncio.Event()
    session_reset_event = asyncio.Event()

    def _effective_pending_mt() -> int:
        peek_count = 1 if (peeked_item is not None and peeked_item.session_gen == session_gen) else 0
        in_flight = 1 if mt_in_flight_gen == session_gen else 0
        return mt_queue.qsize() + in_flight + peek_count

    def _interim_asr_blocked_by_mt() -> bool:
        return config["engine"] == "local" and _asr_shares_mlx_executor() and _effective_pending_mt() > 0

    def _enqueue_final(seg: SegmentOutput) -> None:
        nonlocal pending_finals, latest_interim
        global total_dropped_chunks
        seg.session_gen = session_gen
        while final_queue.qsize() >= MAX_PENDING_FINALS:
            try:
                final_queue.get_nowait()
                pending_finals = max(0, pending_finals - 1)
                total_dropped_chunks += 1
                logger.warning("ASR queue saturated (%d); dropped oldest pending audio chunk", MAX_PENDING_FINALS)
            except asyncio.QueueEmpty:
                break
        pending_finals += 1
        latest_interim = None
        if active_interim_cancel is not None:
            active_interim_cancel.set()
        final_queue.put_nowait(seg)

    async def send_safe(payload: dict[str, Any]) -> None:
        try:
            await ws.send_json(payload)
        except Exception:
            pass

    async def _reset_connection_session(reset_final_id: bool) -> None:
        nonlocal session_gen, final_id, pending_finals, latest_interim, pending_merge, pending_merge_gen, peeked_item
        session_gen += 1
        if active_interim_cancel is not None:
            active_interim_cancel.set()
        if active_mt_cancel is not None:
            active_mt_cancel.set()
        latest_interim = None
        pending_merge = None
        pending_merge_gen = session_gen
        peeked_item = None
        recent_context.clear()
        recent_ja_asr.clear()
        while not final_queue.empty():
            try:
                final_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        pending_finals = 0
        while not mt_queue.empty():
            try:
                mt_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        segmenter.reset(reset_clock=True)
        if reset_final_id:
            final_id = 0
        session_reset_event.set()

    async def _reset_for_http() -> None:
        await _reset_connection_session(reset_final_id=True)

    _connection_reset_handlers[ws] = _reset_for_http

    async def _translate_with_guarantee(
        ja_text: str,
        seg_id: int,
        ctx_snapshot: Sequence[tuple[str, str]],
        fallback_zh: str = "",
        max_context_turns: int | None = None,
        cancel_event: threading.Event | None = None,
        seg_session_gen: int | None = None,
        emit_deltas: bool = True,
        source_lang: str = "ja",
        domain_preset: str = "casual",
    ) -> tuple[str, int]:
        if cancel_event is not None and cancel_event.is_set():
            return "", 0
        if seg_session_gen is not None and seg_session_gen != session_gen:
            return "", 0
        t0 = time.monotonic()
        effective_engine = config["engine"]

        async def _emit_delta(partial_zh: str) -> None:
            if cancel_event is not None and cancel_event.is_set():
                return
            if seg_session_gen is not None and seg_session_gen != session_gen:
                return
            payload: dict[str, Any] = {"type": "final_delta", "id": seg_id, "zh": partial_zh}
            if seg_session_gen is not None:
                payload["session_gen"] = seg_session_gen
            await send_safe(payload)

        zh = ""
        warn: str | None = None
        try:
            translate_kwargs: dict[str, Any] = {
                "gemini_model": config["gemini_model"],
                "on_delta": _emit_delta if emit_deltas else None,
                "cancel_event": cancel_event,
                "max_context_turns": max_context_turns,
            }
            if _supports_kwarg(translate_ja_to_zh_tw, _ORIGINAL_TRANSLATE_JA_TO_ZH_TW, "source_lang"):
                translate_kwargs["source_lang"] = source_lang
            if _supports_kwarg(translate_ja_to_zh_tw, _ORIGINAL_TRANSLATE_JA_TO_ZH_TW, "domain_preset"):
                translate_kwargs["domain_preset"] = domain_preset
            zh, warn = await translate_ja_to_zh_tw(
                ja_text,
                effective_engine,
                config["gemini_api_key"],
                ctx_snapshot,
                **translate_kwargs,
            )
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                return "", 0
            if seg_session_gen is not None and seg_session_gen != session_gen:
                return "", 0
            logger.warning("Translation failed (%s)", exc)
            warn = f"Translation error ({exc})."
            zh = ""

        if cancel_event is not None and cancel_event.is_set():
            return "", 0
        if seg_session_gen is not None and seg_session_gen != session_gen:
            return "", 0

        zh = _sanitize_zh_output(zh)
        if warn:
            await send_safe({"type": "error", "message": warn})

        if not zh:
            zh = fallback_zh

        if not zh and fallback_zh:
            zh = _sanitize_zh_output(fallback_zh) or fallback_zh

        mt_ms = int(round((time.monotonic() - t0) * 1000))
        return zh, mt_ms

    def _append_context(ja_text: str, zh_text: str) -> None:
        if _is_sane_context_pair(ja_text, zh_text):
            recent_context.append((ja_text.strip(), zh_text.strip()))
            if len(recent_context) > 6:
                recent_context.pop(0)

    async def mt_worker() -> None:
        nonlocal final_id, mt_in_flight_gen, pending_merge, pending_merge_gen, peeked_item, active_mt_cancel

        while True:
            if disconnect_event.is_set():
                break
            if peeked_item is not None:
                item: FinalAsrItem | None = peeked_item
                peeked_item = None
            else:
                item = await mt_queue.get()

            if item is None or disconnect_event.is_set():
                break
            if item.session_gen != session_gen:
                continue

            item_gen = item.session_gen
            cancel_ev = threading.Event()
            active_mt_cancel = cancel_ev
            mt_in_flight_gen = item_gen

            try:
                use_refinement = bool(config["clause_refinement"])
                is_local_active = config["engine"] == "local"
                item_lang = item.source_lang
                item_preset = config["domain_preset"]

                can_merge = False
                combined_ja = ""
                if (
                    use_refinement
                    and pending_merge is not None
                    and pending_merge_gen == item_gen
                    and pending_merge.source_lang == item_lang
                ):
                    combined_ja = _join_clauses(pending_merge.ja, item.ja, source_lang=item_lang)
                    if (
                        _is_within_merge_gap(pending_merge.end_elapsed_sec, pending_merge.created_at, item)
                        and len(combined_ja) <= MERGE_MAX_CHARS
                    ):
                        can_merge = True

                if pending_merge is not None and not can_merge:
                    pending_merge = None

                # Multi-step pre-merge lookahead when no pending_merge is active.
                if use_refinement and pending_merge is None and _is_incomplete_clause(item.ja, source_lang=item_lang):
                    premerge_steps = 0
                    while (
                        premerge_steps < MAX_PREMERGE_STEPS
                        and _is_incomplete_clause(item.ja, source_lang=item_lang)
                        and not mt_queue.empty()
                    ):
                        try:
                            cand = mt_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if cand is None:
                            await mt_queue.put(None)
                            break
                        if cand.session_gen != item_gen:
                            continue
                        if cand.source_lang != item_lang:
                            peeked_item = cand
                            break
                        cur_end = item.end_elapsed_sec if item.end_elapsed_sec is not None else item.elapsed_sec
                        cand_combined = _join_clauses(item.ja, cand.ja, source_lang=item_lang)
                        if (
                            _is_within_merge_gap(cur_end, item.finalized_at, cand)
                            and len(cand_combined) <= MERGE_MAX_CHARS
                        ):
                            cand_end = cand.end_elapsed_sec if cand.end_elapsed_sec is not None else cand.elapsed_sec
                            item = FinalAsrItem(
                                ja=cand_combined,
                                elapsed_sec=item.elapsed_sec,
                                asr_ms=cand.asr_ms,
                                finalized_at=cand.finalized_at,
                                duration_sec=round(item.duration_sec + cand.duration_sec, 4),
                                session_gen=item_gen,
                                end_elapsed_sec=cand_end,
                                source_lang=item_lang,
                            )
                            premerge_steps += 1
                        else:
                            peeked_item = cand
                            break

                queued_behind = mt_queue.qsize() + (
                    1 if (peeked_item is not None and peeked_item.session_gen == item_gen) else 0
                )
                if is_local_active:
                    if queued_behind >= 3:
                        ctx_turns = 0
                    elif queued_behind >= 2:
                        ctx_turns = 1
                    else:
                        ctx_turns = _local_context_turns(active_llm_model_id)
                else:
                    ctx_turns = 6

                if can_merge and pending_merge is not None:
                    pm = pending_merge
                    pending_merge = None
                    next_merge_count = pm.merge_count + 1
                    if recent_context and recent_context[-1] == (pm.ja.strip(), pm.zh.strip()):
                        recent_context.pop()

                    final_id += 1
                    seg_id = final_id
                    replaces_id = pm.id
                    row_elapsed = pm.elapsed_sec
                    item_end = item.end_elapsed_sec if item.end_elapsed_sec is not None else item.elapsed_sec

                    await send_safe(
                        {
                            "type": "final_ja",
                            "id": seg_id,
                            "replaces_id": replaces_id,
                            "elapsed_sec": round(row_elapsed, 2),
                            "ja": combined_ja,
                            "source_lang": item_lang,
                            "asr_ms": item.asr_ms,
                            "session_gen": item_gen,
                        }
                    )

                    zh, mt_ms = await _translate_with_guarantee(
                        combined_ja,
                        seg_id,
                        list(recent_context),
                        fallback_zh=pm.zh,
                        max_context_turns=ctx_turns,
                        cancel_event=cancel_ev,
                        seg_session_gen=item_gen,
                        source_lang=item_lang,
                        domain_preset=item_preset,
                    )
                    if disconnect_event.is_set():
                        break
                    if cancel_ev.is_set() or item_gen != session_gen:
                        continue

                    _append_context(combined_ja, zh)

                    will_rearm = bool(
                        use_refinement
                        and next_merge_count < MAX_MERGES_PER_ROW
                        and _is_incomplete_clause(combined_ja, source_lang=item_lang)
                    )

                    final_payload: dict[str, Any] = {
                        "type": "final",
                        "id": seg_id,
                        "replaces_id": replaces_id,
                        "elapsed_sec": round(row_elapsed, 2),
                        "ja": combined_ja,
                        "zh": zh,
                        "source_lang": item_lang,
                        "provisional": will_rearm,
                        "asr_ms": item.asr_ms,
                        "mt_ms": mt_ms,
                        "session_gen": item_gen,
                    }
                    await send_safe(final_payload)

                    if will_rearm:
                        pending_merge = PendingMerge(
                            id=seg_id,
                            ja=combined_ja,
                            zh=zh,
                            elapsed_sec=row_elapsed,
                            created_at=item.finalized_at,
                            end_elapsed_sec=item_end,
                            merge_count=next_merge_count,
                            asr_ms=item.asr_ms,
                            source_lang=item_lang,
                        )
                        pending_merge_gen = item_gen
                else:
                    pending_merge = None
                    final_id += 1
                    seg_id = final_id
                    is_provisional = bool(
                        use_refinement
                        and _is_incomplete_clause(item.ja, source_lang=item_lang)
                    )
                    item_end = item.end_elapsed_sec if item.end_elapsed_sec is not None else item.elapsed_sec

                    await send_safe(
                        {
                            "type": "final_ja",
                            "id": seg_id,
                            "replaces_id": None,
                            "elapsed_sec": round(item.elapsed_sec, 2),
                            "ja": item.ja,
                            "source_lang": item_lang,
                            "asr_ms": item.asr_ms,
                            "session_gen": item_gen,
                        }
                    )

                    zh, mt_ms = await _translate_with_guarantee(
                        item.ja,
                        seg_id,
                        list(recent_context),
                        max_context_turns=ctx_turns,
                        cancel_event=cancel_ev,
                        seg_session_gen=item_gen,
                        source_lang=item_lang,
                        domain_preset=item_preset,
                    )
                    if disconnect_event.is_set():
                        break
                    if cancel_ev.is_set() or item_gen != session_gen:
                        continue

                    _append_context(item.ja, zh)

                    final_payload = {
                        "type": "final",
                        "id": seg_id,
                        "replaces_id": None,
                        "elapsed_sec": round(item.elapsed_sec, 2),
                        "ja": item.ja,
                        "zh": zh,
                        "source_lang": item_lang,
                        "provisional": is_provisional,
                        "asr_ms": item.asr_ms,
                        "mt_ms": mt_ms,
                        "session_gen": item_gen,
                    }
                    await send_safe(final_payload)

                    if is_provisional:
                        pending_merge = PendingMerge(
                            id=seg_id,
                            ja=item.ja,
                            zh=zh,
                            elapsed_sec=item.elapsed_sec,
                            created_at=item.finalized_at,
                            end_elapsed_sec=item_end,
                            merge_count=0,
                            asr_ms=item.asr_ms,
                            source_lang=item_lang,
                        )
                        pending_merge_gen = item_gen
            except Exception as exc:
                logger.exception("Error in mt_worker")
                await send_safe({"type": "error", "message": f"Translation worker error: {exc}"})
            finally:
                if active_mt_cancel is cancel_ev:
                    active_mt_cancel = None
                mt_in_flight_gen = None
                if _effective_pending_mt() == 0 and latest_interim is not None and not disconnect_event.is_set():
                    asr_wake_event.set()

    async def asr_worker() -> None:
        nonlocal pending_finals, latest_interim, active_interim_cancel, last_interim_asr_at, last_final_asr_at

        while True:
            if asr_stop_requested or disconnect_event.is_set():
                break

            # Always prioritize finalized chunks over interim previews.
            if not final_queue.empty():
                item = final_queue.get_nowait()
                pending_finals = max(0, pending_finals - 1)
                if item.session_gen != session_gen:
                    continue
                if model_state != "ready":
                    continue
                my_asr_gen = _asr_load_generation
                seg_lang = config["source_lang"]
                try:
                    t0 = time.monotonic()
                    prompt = _build_initial_prompt(recent_ja_asr)
                    ja = await loop.run_in_executor(
                        _get_asr_executor(),
                        _transcribe_ja_for_gen,
                        item.audio,
                        prompt,
                        my_asr_gen,
                        seg_lang,
                    )
                    last_final_asr_at = time.monotonic()
                    if disconnect_event.is_set():
                        break
                    if item.session_gen != session_gen or my_asr_gen != _asr_load_generation:
                        continue
                    asr_ms = int(round((last_final_asr_at - t0) * 1000))
                    if not ja:
                        continue
                    if not _is_repetitive_vocalization(ja):
                        recent_ja_asr.append(ja)
                        if len(recent_ja_asr) > 2:
                            recent_ja_asr.pop(0)

                    await mt_queue.put(
                        FinalAsrItem(
                            ja=ja,
                            elapsed_sec=item.elapsed_sec,
                            asr_ms=asr_ms,
                            finalized_at=time.monotonic(),
                            duration_sec=item.duration_sec,
                            session_gen=item.session_gen,
                            source_lang=seg_lang,
                        )
                    )
                except Exception as exc:
                    if my_asr_gen != _asr_load_generation or model_state != "ready":
                        logger.debug("Ignoring final ASR error during model switch: %s", exc)
                        continue
                    logger.exception("Error processing final ASR segment")
                    await send_safe({"type": "error", "message": f"Processing error: {exc}"})
                continue

            if (
                latest_interim is not None
                and pending_finals == 0
                and not _interim_asr_blocked_by_mt()
            ):
                now_mono = time.monotonic()
                if _asr_shares_mlx_executor():
                    if (now_mono - last_final_asr_at) < INTERIM_POST_FINAL_COOLDOWN_SEC:
                        latest_interim = None
                        continue
                    if config["engine"] == "local" and _is_large_local_model(active_llm_model_id):
                        if (now_mono - last_interim_asr_at) < LARGE_MODEL_INTERIM_MIN_INTERVAL_SEC:
                            latest_interim = None
                            continue
                interim_item = latest_interim
                latest_interim = None
                if interim_item.session_gen != session_gen or model_state != "ready":
                    continue
                my_asr_gen = _asr_load_generation
                interim_lang = config["source_lang"]
                interim_preset = config["domain_preset"]
                try:
                    last_interim_asr_at = time.monotonic()
                    prompt = _build_initial_prompt(recent_ja_asr)
                    max_interim_samples = int(INTERIM_MAX_AUDIO_SEC * SAMPLE_RATE)
                    interim_audio = (
                        interim_item.audio[-max_interim_samples:]
                        if interim_item.audio.size > max_interim_samples
                        else interim_item.audio
                    )
                    ja = await loop.run_in_executor(
                        _get_asr_executor(),
                        _transcribe_ja_for_gen,
                        interim_audio,
                        prompt,
                        my_asr_gen,
                        interim_lang,
                    )
                    if (
                        disconnect_event.is_set()
                        or not ja
                        or interim_item.session_gen != session_gen
                        or interim_item.generation != segmenter.generation
                        or my_asr_gen != _asr_load_generation
                        or interim_lang != config["source_lang"]
                        or pending_finals > 0
                        or _interim_asr_blocked_by_mt()
                    ):
                        continue

                    cancel_ev = threading.Event()
                    active_interim_cancel = cancel_ev
                    if (
                        pending_finals > 0
                        or _interim_asr_blocked_by_mt()
                        or interim_item.session_gen != session_gen
                        or interim_item.generation != segmenter.generation
                    ):
                        if active_interim_cancel is cancel_ev:
                            active_interim_cancel = None
                        continue

                    zh = ""
                    skip_interim_emit = False
                    try:
                        interim_lang_kwargs: dict[str, Any] = {}
                        if _supports_kwarg(translate_ja_to_zh_tw, _ORIGINAL_TRANSLATE_JA_TO_ZH_TW, "source_lang"):
                            interim_lang_kwargs["source_lang"] = interim_lang
                        if _supports_kwarg(translate_ja_to_zh_tw, _ORIGINAL_TRANSLATE_JA_TO_ZH_TW, "domain_preset"):
                            interim_lang_kwargs["domain_preset"] = interim_preset

                        if config["engine"] == "local":
                            if llm_state == "ready" and _effective_pending_mt() == 0:
                                zh, _ = await translate_ja_to_zh_tw(
                                    ja,
                                    "local",
                                    config["gemini_api_key"],
                                    list(recent_context),
                                    gemini_model=config["gemini_model"],
                                    cancel_event=cancel_ev,
                                    **interim_lang_kwargs,
                                )
                            elif _asr_shares_mlx_executor():
                                skip_interim_emit = True
                        elif config["gemini_api_key"]:
                            zh, _ = await translate_ja_to_zh_tw(
                                ja,
                                "gemini",
                                config["gemini_api_key"],
                                list(recent_context),
                                gemini_model=config["gemini_model"],
                                cancel_event=cancel_ev,
                                **interim_lang_kwargs,
                            )
                    finally:
                        if active_interim_cancel is cancel_ev:
                            active_interim_cancel = None

                    if (
                        skip_interim_emit
                        or disconnect_event.is_set()
                        or cancel_ev.is_set()
                        or interim_item.session_gen != session_gen
                        or interim_item.generation != segmenter.generation
                        or interim_lang != config["source_lang"]
                        or pending_finals > 0
                        or _interim_asr_blocked_by_mt()
                        or (not zh and _asr_shares_mlx_executor())
                    ):
                        continue
                    await send_safe(
                        {
                            "type": "interim",
                            "ja": ja,
                            "zh": zh,
                            "source_lang": interim_lang,
                            "session_gen": interim_item.session_gen,
                        }
                    )
                except Exception as exc:
                    logger.debug("Interim processing error: %s", exc)
                continue

            asr_wake_event.clear()
            if (
                not final_queue.empty()
                or asr_stop_requested
                or disconnect_event.is_set()
                or (
                    latest_interim is not None
                    and pending_finals == 0
                    and not _interim_asr_blocked_by_mt()
                )
            ):
                continue
            await asr_wake_event.wait()

    asr_task = asyncio.create_task(asr_worker())
    mt_task = asyncio.create_task(mt_worker())

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("bytes") is not None:
                capturing_clients.add(ws)
                _cancel_idle_unload_task()
                if config["engine"] == "local" and llm_state == "unloaded":
                    request_local_model_switch(active_llm_model_id)
                finals, interim = segmenter.add_pcm(msg["bytes"])
                if finals:
                    for f in finals:
                        _enqueue_final(f)
                    asr_wake_event.set()
                elif interim is not None and pending_finals == 0:
                    interim.session_gen = session_gen
                    latest_interim = interim
                    if not _interim_asr_blocked_by_mt():
                        asr_wake_event.set()
            elif msg.get("text") is not None:
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue
                msg_type = data.get("type")
                if msg_type == "config":
                    engine = data.get("engine")
                    if engine in {"local", "gemini"}:
                        config["engine"] = engine
                        if latest_interim is not None and not _interim_asr_blocked_by_mt():
                            asr_wake_event.set()
                    elif engine == "free":
                        config["engine"] = "local"
                        if latest_interim is not None and not _interim_asr_blocked_by_mt():
                            asr_wake_event.set()
                    gemini_model = data.get("gemini_model")
                    if gemini_model in {"gemini-2.5-flash", "gemini-2.5-flash-lite"}:
                        config["gemini_model"] = gemini_model
                    if "gemini_api_key" in data and isinstance(data["gemini_api_key"], str):
                        config["gemini_api_key"] = data["gemini_api_key"].strip()
                    if "clause_refinement" in data and isinstance(data["clause_refinement"], bool):
                        config["clause_refinement"] = data["clause_refinement"]
                    source_lang = data.get("source_lang")
                    if isinstance(source_lang, str) and source_lang in ALLOWED_SOURCE_LANGUAGES:
                        if source_lang != config["source_lang"]:
                            config["source_lang"] = source_lang
                            recent_ja_asr.clear()
                            recent_context.clear()
                    pause_override = data.get("pause_sec")
                    max_chunk_override = data.get("max_chunk_sec")
                    domain_preset = data.get("domain_preset")
                    if isinstance(domain_preset, str) and domain_preset in ALLOWED_DOMAIN_PRESETS:
                        if domain_preset != config["domain_preset"]:
                            config["domain_preset"] = domain_preset
                            preset_meta = _domain_preset_meta(domain_preset)
                            if pause_override is None and preset_meta:
                                pause_override = preset_meta["pause_sec"]
                            if max_chunk_override is None and preset_meta:
                                max_chunk_override = preset_meta["max_chunk_sec"]
                    if "asr_model" in data and isinstance(data["asr_model"], str):
                        request_asr_model_switch(data["asr_model"])
                    if "local_model" in data and isinstance(data["local_model"], str):
                        target_model = data["local_model"]
                        if llm_state == "unloaded" and (
                            target_model == active_llm_model_id
                            or config["engine"] != "local"
                            or ws not in capturing_clients
                        ):
                            if target_model in ALLOWED_LOCAL_MODELS and target_model != active_llm_model_id:
                                active_llm_model_id = target_model
                                await _broadcast_status()
                        else:
                            request_local_model_switch(target_model)
                    segmenter.update_config(
                        pause_sec=pause_override,
                        max_chunk_sec=max_chunk_override,
                    )
                elif msg_type == "warmup_llm":
                    _cancel_idle_unload_task()
                    if llm_state == "unloaded":
                        request_local_model_switch(active_llm_model_id)
                elif msg_type == "flush":
                    flushed = segmenter.flush()
                    if flushed is not None:
                        _enqueue_final(flushed)
                        asr_wake_event.set()
                elif msg_type == "clear":
                    await _reset_connection_session(reset_final_id=True)
                    await loop.run_in_executor(mlx_executor, _clear_mlx_cache_sync)
                    ack: dict[str, Any] = {"type": "cleared", "session_gen": session_gen}
                    if "client_epoch" in data:
                        ack["client_epoch"] = data["client_epoch"]
                    await send_safe(ack)
                elif msg_type == "stop":
                    capturing_clients.discard(ws)
                    await _reset_connection_session(reset_final_id=False)
                    await loop.run_in_executor(mlx_executor, _clear_mlx_cache_sync)
                    if data.get("unload") is True and not capturing_clients:
                        await unload_local_llm_async()
                    elif not capturing_clients:
                        _schedule_idle_unload()
                    ack = {"type": "stopped", "session_gen": session_gen}
                    if "client_epoch" in data:
                        ack["client_epoch"] = data["client_epoch"]
                    await send_safe(ack)
                elif msg_type == "reset":
                    capturing_clients.discard(ws)
                    await _reset_connection_session(reset_final_id=True)
                    await unload_local_llm_async()
                    ack = {"type": "reset", "session_gen": session_gen}
                    if "client_epoch" in data:
                        ack["client_epoch"] = data["client_epoch"]
                    await send_safe(ack)
                elif msg_type == "overlay_open":
                    state = _extract_overlay_state(data)

                    async def _on_overlay_event(ev: dict[str, Any]) -> None:
                        ev_type = ev.get("type")
                        if ev_type == "closed":
                            await _broadcast_json(
                                {
                                    "type": "overlay_status",
                                    "open": False,
                                    "mode": "native",
                                    "click_through": False,
                                }
                            )
                        elif ev_type == "prefs":
                            await _broadcast_json(
                                {
                                    "type": "overlay_prefs",
                                    "font_size": ev.get("font_size"),
                                    "show_ja": ev.get("show_ja"),
                                    "opacity_mode": ev.get("opacity_mode"),
                                }
                            )

                    ok, err = await overlay_manager.open(initial_state=state, on_event=_on_overlay_event)
                    if ok:
                        await _broadcast_json(
                            {
                                "type": "overlay_status",
                                "open": True,
                                "mode": "native",
                                "click_through": overlay_manager.click_through,
                            }
                        )
                    else:
                        await send_safe(
                            {
                                "type": "overlay_status",
                                "open": False,
                                "mode": "native",
                                "click_through": False,
                                "error": err or "Native overlay unavailable",
                            }
                        )
                elif msg_type == "overlay_update":
                    await overlay_manager.update(_extract_overlay_state(data))
                elif msg_type == "overlay_close":
                    await overlay_manager.close()
                    await _broadcast_json(
                        {
                            "type": "overlay_status",
                            "open": False,
                            "mode": "native",
                            "click_through": False,
                        }
                    )
    except WebSocketDisconnect:
        pass
    finally:
        connected_clients.discard(ws)
        if not connected_clients and overlay_manager.is_open:
            try:
                await overlay_manager.close()
            except Exception as exc:
                logger.debug("Overlay close on last disconnect failed: %s", exc)
        capturing_clients.discard(ws)
        _connection_reset_handlers.pop(ws, None)
        disconnect_event.set()
        latest_interim = None
        pending_merge = None
        if active_interim_cancel is not None:
            active_interim_cancel.set()
        if active_mt_cancel is not None:
            active_mt_cancel.set()
        asr_stop_requested = True
        session_reset_event.set()
        while not final_queue.empty():
            try:
                final_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        pending_finals = 0
        while not mt_queue.empty():
            try:
                mt_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        mt_in_flight_gen = None
        asr_wake_event.set()
        try:
            await asr_task
        except Exception:
            pass
        await mt_queue.put(None)
        try:
            await mt_task
        except Exception:
            pass
        if not capturing_clients:
            _schedule_idle_unload()
        try:
            loop.run_in_executor(mlx_executor, _clear_mlx_cache_sync, False)
        except Exception:
            pass
