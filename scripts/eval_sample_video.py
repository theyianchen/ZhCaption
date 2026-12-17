#!/usr/bin/env python3
"""Standalone evaluation harness for jp-live-translator using sample video WAV + VTT."""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import html
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import unicodedata
import wave

import httpx
import numpy as np
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WAV = Path("sample_16k.wav")
DEFAULT_VTT = Path("sample.ja.vtt")
DEFAULT_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
DEFAULT_ASR_MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit"
SAMPLE_RATE = 16000
CHUNK_BYTES = 2048  # 1024 Int16 samples = 64 ms at 16 kHz

_PUNCT_RE = re.compile(r"[\s。、．，,.!！?？「」『』（）()・…~〜\-]+")
_VTT_TS_RE = re.compile(
    r"(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_VTT_TAG_RE = re.compile(r"<[^>]+>")
_ROLLING_VTT_MARKER_RE = re.compile(r"<\d+:\d+:\d+[.,]\d+><c>|<c(?:\.[^>]*)?>", re.IGNORECASE)
_NON_SPEECH_INNER_RE = re.compile(
    r"^(?:"
    r"音楽|拍手|笑い?|歓声|効果音|無音|沈黙|咳|ため息|鼻歌|拍手と歓声|"
    r"BGM|SE|music|applause|laughter|laugh|silence|sound|cheering|sigh|"
    r"[♪♫♬\s]+"
    r")$",
    flags=re.IGNORECASE,
)
_BRACKET_ANNOT_RE = re.compile(
    r"([\[［【\(（])([^\]］】\)）]+)([\]］】\)）])"
)
_MUSIC_SYMBOLS_RE = re.compile(r"[♪♫♬]+")


@dataclass
class VttCue:
    index: int
    start_sec: float
    end_sec: float
    raw_text: str
    clean_text: str
    is_speech: bool
    filter_reason: str | None = None
    rel_start_sec: float = 0.0
    rel_end_sec: float = 0.0


def normalize_ja_for_eval(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", text or "")
    return _PUNCT_RE.sub("", nfkc).strip()


def _parse_vtt_ts(hours: str | None, minutes: str, seconds: str, millis: str) -> float:
    h = int(hours) if hours is not None else 0
    return h * 3600.0 + int(minutes) * 60.0 + int(seconds) + int(millis) / 1000.0


def _strip_vtt_inline_tags(text: str) -> str:
    no_tags = _VTT_TAG_RE.sub("", text)
    unescaped = html.unescape(no_tags)
    return re.sub(r"\s+", " ", unescaped).strip()


def _strip_non_speech_markers(text: str) -> tuple[str, bool]:
    """Strip non-speech bracketed markers and music notes. Returns (remaining_text, had_marker)."""
    had_marker = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal had_marker
        inner = match.group(2).strip()
        if _NON_SPEECH_INNER_RE.match(inner):
            had_marker = True
            return ""
        return match.group(0)

    cleaned = _BRACKET_ANNOT_RE.sub(_repl, text)
    if _MUSIC_SYMBOLS_RE.search(cleaned):
        had_marker = True
        cleaned = _MUSIC_SYMBOLS_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, had_marker


def parse_vtt(vtt_path: Path) -> list[VttCue]:
    """Parse WebVTT file into spoken and filtered non-speech cues."""
    content = vtt_path.read_text(encoding="utf-8-sig")
    is_rolling_vtt = bool(_ROLLING_VTT_MARKER_RE.search(content))
    lines = content.splitlines()
    cues: list[VttCue] = []
    last_spoken_cue: VttCue | None = None
    prev_rolling_last_line = ""

    i = 0
    cue_idx = 0
    while i < len(lines):
        line = lines[i].strip()
        m = _VTT_TS_RE.search(line)
        if not m:
            i += 1
            continue

        start_sec = _parse_vtt_ts(m.group(1), m.group(2), m.group(3), m.group(4))
        end_sec = _parse_vtt_ts(m.group(5), m.group(6), m.group(7), m.group(8))
        i += 1
        text_lines: list[str] = []
        if is_rolling_vtt:
            # YouTube rolling VTTs separate cue blocks with truly blank lines ("") and may
            # use single-space lines (" ") as blank slots inside a 2-line rolling cue.
            while i < len(lines) and lines[i] != "" and not _VTT_TS_RE.search(lines[i].strip()):
                text_lines.append(lines[i].strip())
                i += 1
        else:
            while i < len(lines) and lines[i].strip() != "":
                text_lines.append(lines[i].strip())
                i += 1

        if is_rolling_vtt:
            raw_text = " ".join(l for l in text_lines if l).strip()
            clean_lines = [
                cleaned
                for cleaned in (_strip_vtt_inline_tags(l) for l in text_lines)
                if cleaned
            ]
            cue_idx += 1

            if not clean_lines:
                prev_rolling_last_line = ""
                cues.append(
                    VttCue(
                        index=cue_idx,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        raw_text=raw_text,
                        clean_text="",
                        is_speech=False,
                        filter_reason="empty",
                        rel_start_sec=start_sec,
                        rel_end_sec=end_sec,
                    )
                )
                continue

            cue_dur = end_sec - start_sec
            joined_clean = " ".join(clean_lines)
            if (
                cue_dur <= 0.025
                and prev_rolling_last_line
                and normalize_ja_for_eval(joined_clean) == normalize_ja_for_eval(prev_rolling_last_line)
            ):
                cues.append(
                    VttCue(
                        index=cue_idx,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        raw_text=raw_text,
                        clean_text=joined_clean,
                        is_speech=False,
                        filter_reason="rolling_transition",
                        rel_start_sec=start_sec,
                        rel_end_sec=end_sec,
                    )
                )
                continue

            if (
                len(clean_lines) >= 2
                and prev_rolling_last_line
                and normalize_ja_for_eval(clean_lines[0]) == normalize_ja_for_eval(prev_rolling_last_line)
            ):
                kept_lines = clean_lines[1:]
            else:
                kept_lines = clean_lines

            prev_rolling_last_line = clean_lines[-1]
            clean_text = " ".join(kept_lines).strip()
        else:
            raw_text = " ".join(text_lines).strip()
            clean_text = _strip_vtt_inline_tags(raw_text)
            cue_idx += 1

        if not clean_text:
            cues.append(
                VttCue(
                    index=cue_idx,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    raw_text=raw_text,
                    clean_text="",
                    is_speech=False,
                    filter_reason="empty",
                    rel_start_sec=start_sec,
                    rel_end_sec=end_sec,
                )
            )
            continue

        stripped_text, had_marker = _strip_non_speech_markers(clean_text)
        norm = normalize_ja_for_eval(stripped_text)

        if not norm:
            reason = "non_speech_marker" if had_marker else "punctuation_only"
            cues.append(
                VttCue(
                    index=cue_idx,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    raw_text=raw_text,
                    clean_text=clean_text,
                    is_speech=False,
                    filter_reason=reason,
                    rel_start_sec=start_sec,
                    rel_end_sec=end_sec,
                )
            )
            continue

        # Deduplicate truly overlapping duplicate caption lines (e.g. rolling auto-subs),
        # while preserving distinct adjacent turn-taking lines where start >= prev.end - 0.05.
        if (
            last_spoken_cue is not None
            and start_sec < (last_spoken_cue.end_sec - 0.05)
            and normalize_ja_for_eval(last_spoken_cue.clean_text) == norm
        ):
            last_spoken_cue.end_sec = max(last_spoken_cue.end_sec, end_sec)
            last_spoken_cue.rel_end_sec = last_spoken_cue.end_sec
            cues.append(
                VttCue(
                    index=cue_idx,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    raw_text=raw_text,
                    clean_text=stripped_text,
                    is_speech=False,
                    filter_reason="overlapping_duplicate",
                    rel_start_sec=start_sec,
                    rel_end_sec=end_sec,
                )
            )
            continue

        cue = VttCue(
            index=cue_idx,
            start_sec=start_sec,
            end_sec=end_sec,
            raw_text=raw_text,
            clean_text=stripped_text,
            is_speech=True,
            filter_reason=None,
            rel_start_sec=start_sec,
            rel_end_sec=end_sec,
        )
        cues.append(cue)
        last_spoken_cue = cue

    return cues


def inspect_wav(wav_path: Path) -> dict[str, Any]:
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        comptype = wf.getcomptype()
    if channels != 1 or sampwidth != 2 or framerate != SAMPLE_RATE:
        raise ValueError(
            f"WAV must be 16kHz mono Int16 LE; got channels={channels}, sampwidth={sampwidth}, rate={framerate}"
        )
    duration_sec = nframes / float(framerate)
    return {
        "path": str(wav_path),
        "size_bytes": wav_path.stat().st_size,
        "channels": channels,
        "sampwidth": sampwidth,
        "framerate": framerate,
        "nframes": nframes,
        "comptype": comptype,
        "duration_sec": round(duration_sec, 4),
    }


def load_wav_pcm_slice(wav_path: Path, window: tuple[float, float] | None) -> tuple[bytes, float, float]:
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        if channels != 1 or sampwidth != 2 or framerate != SAMPLE_RATE:
            raise ValueError(
                f"WAV must be 16kHz mono Int16 LE; got channels={channels}, sampwidth={sampwidth}, rate={framerate}"
            )
        total_sec = nframes / float(framerate)
        if window is None:
            start_sec = 0.0
            end_sec = total_sec
            start_frame = 0
            end_frame = nframes
        else:
            start_sec = max(0.0, float(window[0]))
            end_sec = min(total_sec, float(window[1]))
            if end_sec <= start_sec:
                raise ValueError(f"Invalid --window {window[0]} {window[1]} for duration {total_sec:.2f}s")
            start_frame = int(round(start_sec * framerate))
            end_frame = int(round(end_sec * framerate))
        wf.setpos(start_frame)
        pcm_bytes = wf.readframes(max(0, end_frame - start_frame))
    return pcm_bytes, start_sec, end_sec


def filter_cues_for_window(cues: list[VttCue], start_sec: float, end_sec: float) -> list[VttCue]:
    selected: list[VttCue] = []
    for cue in cues:
        overlap = min(cue.end_sec, end_sec) - max(cue.start_sec, start_sec)
        cue_dur = max(0.01, cue.end_sec - cue.start_sec)
        if overlap <= 0.0 or (overlap / cue_dur) < 0.5:
            continue
        c_copy = VttCue(**asdict(cue))
        c_copy.rel_start_sec = max(0.0, cue.start_sec - start_sec)
        c_copy.rel_end_sec = min(end_sec - start_sec, cue.end_sec - start_sec)
        selected.append(c_copy)
    return selected


def levenshtein_distance(a: str, b: str) -> int:
    """Exact bit-parallel Myers Levenshtein distance (fast even on 20k+ char strings)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a

    m = len(a)
    peq: dict[str, int] = {}
    for idx, ch in enumerate(a):
        peq[ch] = peq.get(ch, 0) | (1 << idx)

    mask = (1 << m) - 1
    vp = mask
    vn = 0
    score = m
    high_bit = 1 << (m - 1)

    for ch in b:
        eq = peq.get(ch, 0)
        xv = eq | vn
        xh = (((eq & vp) + vp) ^ vp) | eq
        ph = vn | (~(xh | vp) & mask)
        mh = vp & xh

        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1

        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        vp = mh | (~(xv | ph) & mask)
        vn = ph & xv

    return score


def _bigrams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    arr = sorted(values)
    idx = min(len(arr) - 1, max(0, int(round((pct / 100.0) * (len(arr) - 1)))))
    return round(float(arr[idx]), 2)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _is_incomplete_ja_clause_fallback(ja: str) -> bool:
    """Import server._is_incomplete_ja_clause lazily so --dry-run-vtt avoids importing MLX."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    import server  # noqa: E402

    return bool(server._is_incomplete_ja_clause(ja))


def _estimate_row_spans(terminal_rows: list[dict[str, Any]]) -> list[tuple[float, float, dict[str, Any]]]:
    """Estimate [start_sec, end_sec] for each terminal row, extending merged/pre-merged rows forward."""
    spans: list[tuple[float, float, dict[str, Any]]] = []
    n = len(terminal_rows)
    prev_end = 0.0
    for idx, r in enumerate(terminal_rows):
        el = float(r.get("elapsed_sec", 0.0))
        norm_len = len(normalize_ja_for_eval(r.get("ja", "")))
        est_dur = max(1.0, norm_len / 5.5)
        is_merged = r.get("replaces_id") is not None
        next_el = float(terminal_rows[idx + 1].get("elapsed_sec", 0.0)) if idx + 1 < n else (el + 15.0)
        if is_merged:
            start_est = min(el, max(prev_end - 0.5, el - 4.5))
            end_est = max(el, min(next_el, el + max(3.0, est_dur - 2.0)))
        else:
            start_est = min(el, max(prev_end - 0.5, el - est_dur))
            # Pre-merged rows also preserve Part 1's elapsed_sec, so allow forward span up to est_dur + 2.0s.
            end_est = max(el, min(next_el - 0.5, start_est + est_dur + 2.0))
        spans.append((start_est, end_est, r))
        prev_end = max(prev_end, end_est)
    return spans


def compute_metrics(
    spoken_cues: list[VttCue],
    terminal_rows: list[dict[str, Any]],
    all_finals: list[dict[str, Any]],
    window_start_sec: float,
    memory_info: dict[str, Any] | None,
    asr_diagnostics: list[dict[str, Any]],
    final_ja_events: list[dict[str, Any]] | None = None,
    interim_count: int = 0,
    process_memory: dict[str, Any] | None = None,
    health_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ref_concat = "".join(normalize_ja_for_eval(c.clean_text) for c in spoken_cues)
    hyp_concat = "".join(normalize_ja_for_eval(r.get("ja", "")) for r in terminal_rows)
    edit_dist = levenshtein_distance(ref_concat, hyp_concat)
    cer = round(edit_dist / max(1, len(ref_concat)), 4)

    row_spans = _estimate_row_spans(terminal_rows)

    covered_turns = 0
    skipped_turns: list[dict[str, Any]] = []
    turn_details: list[dict[str, Any]] = []
    for cue in spoken_cues:
        cue_norm = normalize_ja_for_eval(cue.clean_text)
        if not cue_norm:
            continue
        win_lo = cue.rel_start_sec - 2.0
        win_hi = cue.rel_end_sec + 4.5
        nearby_rows = [
            r
            for (r_start, r_end, r) in row_spans
            if r_end >= win_lo and r_start <= win_hi
        ]
        # Also include any raw final events inside the exact SPEC window
        nearby_raw = [
            f
            for f in all_finals
            if (cue.rel_start_sec - 2.0) <= float(f.get("elapsed_sec", 0.0)) <= (cue.rel_end_sec + 4.5)
        ]
        cand_texts = [r.get("ja", "") for r in nearby_rows] + [f.get("ja", "") for f in nearby_raw]
        cand_norm = "".join(normalize_ja_for_eval(t) for t in cand_texts)

        if len(cue_norm) <= 2:
            matched_chars = len(cue_norm) if cue_norm in cand_norm else 0
            char_recall = matched_chars / len(cue_norm)
            bigram_recall = char_recall
            covered = char_recall >= 0.5
        else:
            sm = SequenceMatcher(None, cue_norm, cand_norm, autojunk=False)
            matched_chars = sum(block.size for block in sm.get_matching_blocks())
            char_recall = matched_chars / len(cue_norm)
            cue_bg = _bigrams(cue_norm)
            cand_bg = _bigrams(cand_norm)
            bigram_recall = (len(cue_bg & cand_bg) / len(cue_bg)) if cue_bg else char_recall
            covered = char_recall >= 0.45 or bigram_recall >= 0.35

        if covered:
            covered_turns += 1
        else:
            skipped_turns.append(
                {
                    "index": cue.index,
                    "video_start_sec": round(cue.start_sec, 2),
                    "video_end_sec": round(cue.end_sec, 2),
                    "rel_start_sec": round(cue.rel_start_sec, 2),
                    "rel_end_sec": round(cue.rel_end_sec, 2),
                    "text": cue.clean_text,
                    "char_recall": round(char_recall, 3),
                    "bigram_recall": round(bigram_recall, 3),
                    "nearby_hyp_ja": " | ".join(r.get("ja", "") for r in nearby_rows),
                }
            )
        turn_details.append(
            {
                "index": cue.index,
                "covered": covered,
                "char_recall": round(char_recall, 3),
                "bigram_recall": round(bigram_recall, 3),
            }
        )

    spoken_count = len(turn_details)
    skip_rate = round(len(skipped_turns) / max(1, spoken_count), 4)

    # Unresolved mid-sentence split rate on terminal (non-replaced) rows
    unresolved_rows: list[dict[str, Any]] = []
    for r in terminal_rows:
        ja = str(r.get("ja", ""))
        if _is_incomplete_ja_clause_fallback(ja):
            unresolved_rows.append(
                {
                    "id": r.get("id"),
                    "elapsed_sec": r.get("elapsed_sec"),
                    "video_sec": round(window_start_sec + float(r.get("elapsed_sec", 0.0)), 2),
                    "ja": ja,
                    "zh": r.get("zh", ""),
                }
            )

    finals_by_id = {f["id"]: f for f in all_finals if f.get("id") is not None}
    asr_values: list[float] = []
    for f in all_finals:
        if f.get("asr_ms") is None:
            continue
        replaces_id = f.get("replaces_id")
        if replaces_id is not None:
            prev = finals_by_id.get(replaces_id)
            if prev is not None and prev.get("ja") == f.get("ja"):
                continue
        asr_values.append(float(f["asr_ms"]))
    mt_values = [float(f["mt_ms"]) for f in all_finals if f.get("mt_ms") is not None]
    lag_values = [float(f["wall_lag_sec"]) for f in all_finals if f.get("wall_lag_sec") is not None]
    unmerged_lag_values = [
        float(f["wall_lag_sec"])
        for f in all_finals
        if f.get("wall_lag_sec") is not None and f.get("replaces_id") is None
    ]

    ja_events = final_ja_events or []
    ja_lag_values = [
        float(e["ja_wall_lag_sec"]) for e in ja_events if e.get("ja_wall_lag_sec") is not None
    ]
    unmerged_ja_lag_values = [
        float(e["ja_wall_lag_sec"])
        for e in ja_events
        if e.get("ja_wall_lag_sec") is not None and e.get("replaces_id") is None
    ]

    provisional_count = sum(1 for f in all_finals if f.get("provisional") is True)
    refined_count = sum(1 for f in all_finals if f.get("replaces_id") is not None)

    dropped_asr_segments = [
        d for d in asr_diagnostics if d.get("dropped_segments") or d.get("chunk_drop_reason")
    ]

    return {
        "cer": cer,
        "edit_distance": edit_dist,
        "ref_chars": len(ref_concat),
        "hyp_chars": len(hyp_concat),
        "spoken_turns": spoken_count,
        "covered_turns": covered_turns,
        "skipped_turns_count": len(skipped_turns),
        "skip_rate": skip_rate,
        "skipped_turns": skipped_turns,
        "terminal_rows": len(terminal_rows),
        "total_final_events": len(all_finals),
        "interim_count": int(interim_count),
        "unresolved_split_count": len(unresolved_rows),
        "unresolved_split_rate": round(len(unresolved_rows) / max(1, len(terminal_rows)), 4),
        "unresolved_rows": unresolved_rows,
        "provisional_count": provisional_count,
        "refined_count": refined_count,
        "asr_ms": {
            "p50": _percentile(asr_values, 50),
            "p95": _percentile(asr_values, 95),
            "max": round(max(asr_values), 2) if asr_values else None,
        },
        "mt_ms": {
            "p50": _percentile(mt_values, 50),
            "p95": _percentile(mt_values, 95),
            "max": round(max(mt_values), 2) if mt_values else None,
        },
        "ja_wall_lag_sec": {
            "p50": _percentile(ja_lag_values, 50),
            "p95": _percentile(ja_lag_values, 95),
            "max": round(max(ja_lag_values), 2) if ja_lag_values else None,
        },
        "unmerged_ja_wall_lag_sec": {
            "p50": _percentile(unmerged_ja_lag_values, 50),
            "p95": _percentile(unmerged_ja_lag_values, 95),
            "max": round(max(unmerged_ja_lag_values), 2) if unmerged_ja_lag_values else None,
        },
        "wall_lag_sec": {
            "p50": _percentile(lag_values, 50),
            "p95": _percentile(lag_values, 95),
            "max": round(max(lag_values), 2) if lag_values else None,
        },
        "unmerged_wall_lag_sec": {
            "p50": _percentile(unmerged_lag_values, 50),
            "p95": _percentile(unmerged_lag_values, 95),
            "max": round(max(unmerged_lag_values), 2) if unmerged_lag_values else None,
        },
        "dropped_chunks": (memory_info or {}).get("dropped_chunks", 0),
        "memory": memory_info or {},
        "process_memory": process_memory or {},
        "asr_backend": (health_info or {}).get("asr_backend"),
        "asr_model": (health_info or {}).get("asr_model") or (health_info or {}).get("model"),
        "asr_diagnostics_calls": len(asr_diagnostics),
        "asr_diagnostics_dropped_events": len(dropped_asr_segments),
        "asr_diagnostics_samples": dropped_asr_segments[:50],
    }


def align_rows_to_vtt(
    terminal_rows: list[dict[str, Any]],
    spoken_cues: list[VttCue],
    window_start_sec: float,
) -> list[dict[str, Any]]:
    aligned: list[dict[str, Any]] = []
    for r_start, r_end, row in _estimate_row_spans(terminal_rows):
        el = float(row.get("elapsed_sec", 0.0))

        matching_cues = [
            c.clean_text
            for c in spoken_cues
            if c.rel_end_sec >= (r_start - 1.5) and c.rel_start_sec <= (r_end + 1.5)
        ]
        aligned.append(
            {
                "id": row.get("id"),
                "elapsed_sec": round(el, 2),
                "video_sec": round(window_start_sec + el, 2),
                "ref_ja": " / ".join(matching_cues),
                "asr_ja": row.get("ja", ""),
                "zh_tw": row.get("zh", ""),
                "provisional": bool(row.get("provisional", False)),
                "replaces_id": row.get("replaces_id"),
                "asr_ms": row.get("asr_ms"),
                "mt_ms": row.get("mt_ms"),
                "wall_lag_sec": row.get("wall_lag_sec"),
            }
        )
    return aligned


def _md_cell(val: Any) -> str:
    s = "" if val is None else str(val)
    return s.replace("|", "\\|").replace("\n", " ").strip()


def write_markdown_report(
    out_md: Path,
    metadata: dict[str, Any],
    metrics: dict[str, Any],
    aligned_rows: list[dict[str, Any]],
) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    ja_lag = metrics.get("ja_wall_lag_sec") or {}
    proc_mem = metrics.get("process_memory") or {}
    lines = [
        "# jp-live-translator Sample Video Evaluation",
        "",
        "## Run Metadata",
        f"- **Model:** `{metadata.get('model')}`",
        f"- **ASR Backend:** `{metrics.get('asr_backend') or metadata.get('asr_backend')}` (asr_model=`{metrics.get('asr_model') or metadata.get('asr_model')}`)",
        f"- **Window:** `{metadata.get('window_start_sec')}s` .. `{metadata.get('window_end_sec')}s`",
        f"- **Speed:** `{metadata.get('speed')}x`",
        f"- **Overrides:** `{json.dumps(metadata.get('overrides', {}), ensure_ascii=False)}`",
        "",
        "## Summary Metrics",
        f"- **Normalized Japanese CER:** `{metrics['cer']:.4f}` (edit={metrics['edit_distance']} / ref_chars={metrics['ref_chars']})",
        f"- **Spoken Turn Coverage:** `{metrics['covered_turns']} / {metrics['spoken_turns']}` (skipped={metrics['skipped_turns_count']}, skip_rate={metrics['skip_rate']:.4f})",
        f"- **Unresolved Mid-Sentence Split Rate:** `{metrics['unresolved_split_count']} / {metrics['terminal_rows']}` ({metrics['unresolved_split_rate']:.4f})",
        f"- **ASR ms (p50 / p95 / max):** `{metrics['asr_ms']['p50']} / {metrics['asr_ms']['p95']} / {metrics['asr_ms']['max']}`",
        f"- **MT ms (p50 / p95 / max):** `{metrics['mt_ms']['p50']} / {metrics['mt_ms']['p95']} / {metrics['mt_ms']['max']}`",
        f"- **JA Wall Lag sec (p50 / p95 / max):** `{ja_lag.get('p50')} / {ja_lag.get('p95')} / {ja_lag.get('max')}`",
        f"- **ZH Wall Lag sec (p50 / p95 / max):** `{metrics['wall_lag_sec']['p50']} / {metrics['wall_lag_sec']['p95']} / {metrics['wall_lag_sec']['max']}`",
        f"- **Interim Count:** `{metrics.get('interim_count', 0)}`",
        f"- **Provisional / Refined / Dropped:** `{metrics['provisional_count']} / {metrics['refined_count']} / {metrics['dropped_chunks']}`",
        f"- **Memory (RSS / MLX Active / Peak / Cache MB):** `{metrics['memory'].get('process_rss_mb')} / {metrics['memory'].get('mlx_active_mb')} / {metrics['memory'].get('mlx_peak_mb')} / {metrics['memory'].get('mlx_cache_mb')}`",
        f"- **Peak Combined RSS (Python / Child / Total MB):** `{proc_mem.get('peak_python_rss_mb')} / {proc_mem.get('peak_child_rss_mb')} / {proc_mem.get('peak_combined_rss_mb')}` (samples={proc_mem.get('samples', 0)})",
        "",
    ]
    if metrics["skipped_turns"]:
        lines.append("## Skipped Spoken Turns")
        for st in metrics["skipped_turns"]:
            lines.append(
                f"- Cue #{st['index']} [{st['video_start_sec']}s–{st['video_end_sec']}s] "
                f"(char_recall={st['char_recall']}, bigram_recall={st['bigram_recall']}): "
                f"`{st['text']}` (nearby: `{st['nearby_hyp_ja']}`)"
            )
        lines.append("")

    lines.extend(
        [
            "## Aligned Transcript",
            "| id | elapsed_sec | ref_ja | asr_ja | zh_tw | provisional | replaces_id | asr_ms | mt_ms |",
            "|---:|---:|---|---|---|:---:|---:|---:|---:|",
        ]
    )
    for row in aligned_rows:
        lines.append(
            f"| {_md_cell(row['id'])} "
            f"| {_md_cell(row['elapsed_sec'])} "
            f"| {_md_cell(row['ref_ja'])} "
            f"| {_md_cell(row['asr_ja'])} "
            f"| {_md_cell(row['zh_tw'])} "
            f"| {_md_cell(row['provisional'])} "
            f"| {_md_cell(row['replaces_id'])} "
            f"| {_md_cell(row['asr_ms'])} "
            f"| {_md_cell(row['mt_ms'])} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_internal_serve(config_path: Path) -> None:
    """Launch uvicorn with patched server.py constants for isolated parameter sweeps."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("model"):
        os.environ["LOCAL_MODEL"] = str(cfg["model"])
    if cfg.get("asr_backend"):
        os.environ["ASR_BACKEND"] = str(cfg["asr_backend"])
    if cfg.get("asr_model"):
        os.environ["ASR_MODEL"] = str(cfg["asr_model"])
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import server  # noqa: E402
    import uvicorn  # noqa: E402

    overrides = cfg.get("overrides", {})
    if cfg.get("unbounded_eval_queue"):
        server.MAX_PENDING_FINALS = 10000
    if overrides.get("merge_gap_sec") is not None:
        server.MERGE_MAX_GAP_SEC = float(overrides["merge_gap_sec"])
    if overrides.get("merge_max_chars") is not None:
        server.MERGE_MAX_CHARS = int(overrides["merge_max_chars"])
    if overrides.get("max_merges") is not None:
        server.MAX_MERGES_PER_ROW = int(overrides["max_merges"])
    if overrides.get("interim_interval") is not None:
        server.LARGE_MODEL_INTERIM_MIN_INTERVAL_SEC = float(overrides["interim_interval"])

    seg_overrides: dict[str, Any] = {}
    for key in ("pause_sec", "max_chunk_sec", "min_speech_sec", "valley_search_sec"):
        if overrides.get(key) is not None:
            seg_overrides[key] = float(overrides[key])
    if overrides.get("interim_interval") is not None:
        seg_overrides["interim_interval_sec"] = float(overrides["interim_interval"])

    if seg_overrides:
        orig_seg_init = server.AudioSegmenter.__init__

        def _patched_seg_init(self: Any, *args: Any, **kwargs: Any) -> None:
            for k, v in seg_overrides.items():
                kwargs.setdefault(k, v)
            orig_seg_init(self, *args, **kwargs)

        server.AudioSegmenter.__init__ = _patched_seg_init  # type: ignore[method-assign]

    diag_path_str = cfg.get("asr_diagnostics_path")
    if diag_path_str:
        diag_path = Path(diag_path_str)
        diag_tls = threading.local()
        orig_transcribe_ja = server.transcribe_ja
        mlx_mod = getattr(server, "mlx_whisper", None)
        orig_mlx_transcribe = getattr(mlx_mod, "transcribe", None) if mlx_mod is not None else None
        orig_cohere_transcribe = getattr(server, "_transcribe_ja_cohere", None)
        orig_wk_transcribe = getattr(server, "_transcribe_ja_whisperkit", None)

        if orig_mlx_transcribe is not None and mlx_mod is not None:

            def _spy_mlx_transcribe(arr: np.ndarray, **kwargs: Any) -> Any:
                res = orig_mlx_transcribe(arr, **kwargs)
                state = getattr(diag_tls, "capture", None)
                if state is not None and isinstance(res, dict):
                    state["res"] = res
                    state["engine"] = "whisper"
                return res

            mlx_mod.transcribe = _spy_mlx_transcribe

        if orig_cohere_transcribe is not None:

            def _spy_cohere_transcribe(*a: Any, **kwargs: Any) -> Any:
                res = orig_cohere_transcribe(*a, **kwargs)
                state = getattr(diag_tls, "capture", None)
                if state is not None:
                    state["cohere_text"] = res
                    state["engine"] = "cohere"
                return res

            server._transcribe_ja_cohere = _spy_cohere_transcribe  # type: ignore[assignment]

        if orig_wk_transcribe is not None:

            def _spy_wk_transcribe(*a: Any, **kwargs: Any) -> Any:
                res = orig_wk_transcribe(*a, **kwargs)
                state = getattr(diag_tls, "capture", None)
                if state is not None and isinstance(res, dict):
                    state["res"] = res
                    state["engine"] = "whisperkit"
                return res

            server._transcribe_ja_whisperkit = _spy_wk_transcribe  # type: ignore[assignment]

        def _diag_transcribe_ja(audio: np.ndarray, initial_prompt: str | None = None) -> str:
            captured_result: dict[str, Any] = {}
            chunk_rms = float(np.sqrt(np.mean(audio * audio))) if audio.size > 0 else 0.0
            chunk_drop_reason: str | None = None
            if audio.size < 4800:
                chunk_drop_reason = "chunk_too_short"
            elif chunk_rms < 0.002:
                chunk_drop_reason = "chunk_low_rms"

            diag_tls.capture = captured_result
            try:
                kept = orig_transcribe_ja(audio, initial_prompt)
            finally:
                diag_tls.capture = None

            dropped_segments: list[dict[str, Any]] = []
            raw_res = captured_result.get("res") or {}
            for seg in raw_res.get("segments") or []:
                text = (seg.get("text") or "").strip()
                if not text:
                    continue
                nsp = float(seg.get("no_speech_prob", 0.0))
                alp = float(seg.get("avg_logprob", 0.0))
                cr = float(seg.get("compression_ratio", 1.0))
                norm = server._normalize_ja(text)
                reason: str | None = None
                if nsp > 0.65:
                    reason = "no_speech_prob"
                elif alp < -1.25:
                    reason = "avg_logprob"
                elif cr > 2.4:
                    reason = "compression_ratio"
                elif not norm:
                    reason = "empty_norm"
                elif norm in server.STRICT_HALLUCINATION_PHRASES and (nsp > 0.3 or chunk_rms < 0.015):
                    reason = "strict_hallucination"
                elif norm in server.SOFT_HALLUCINATION_PHRASES and (nsp > 0.45 and chunk_rms < 0.012):
                    reason = "soft_hallucination"
                if reason is not None:
                    dropped_segments.append(
                        {
                            "reason": reason,
                            "text": text,
                            "no_speech_prob": round(nsp, 4),
                            "avg_logprob": round(alp, 4),
                            "compression_ratio": round(cr, 4),
                        }
                    )

            entry = {
                "samples": int(audio.size),
                "duration_sec": round(audio.size / float(SAMPLE_RATE), 3),
                "chunk_rms": round(chunk_rms, 5),
                "chunk_drop_reason": chunk_drop_reason,
                "kept_text": kept,
                "dropped_segments": dropped_segments,
            }
            if captured_result.get("engine"):
                entry["asr_engine"] = captured_result["engine"]
            with diag_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return kept

        server.transcribe_ja = _diag_transcribe_ja  # type: ignore[assignment]

    uvicorn.run(server.app, host="127.0.0.1", port=int(cfg["port"]), log_level="warning")


async def _wait_for_server_ready(base_url: str, timeout_sec: float = 240.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    async with httpx.AsyncClient(timeout=5.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = await client.get(f"{base_url}/health")
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("model_state") == "error":
                        raise RuntimeError(f"ASR model failed to load: {data.get('error')}")
                    if data.get("llm_state") == "error":
                        raise RuntimeError(f"LLM failed to load: {data.get('llm_error')}")
                    if data.get("model_loaded") and data.get("llm_state") == "ready":
                        return data
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError(f"Timed out waiting {timeout_sec}s for {base_url}/health ready")


def _sample_process_tree_rss_mb(root_pid: int) -> dict[str, float] | None:
    """Sample RSS in MB for root_pid and all descendant processes via `ps`."""
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,rss="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None

    children_by_ppid: dict[int, list[int]] = {}
    rss_kb_by_pid: dict[int, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            rss_kb = int(parts[2])
        except ValueError:
            continue
        rss_kb_by_pid[pid] = rss_kb
        children_by_ppid.setdefault(ppid, []).append(pid)

    if root_pid not in rss_kb_by_pid:
        return None

    python_rss_mb = rss_kb_by_pid[root_pid] / 1024.0
    child_kb = 0
    stack = list(children_by_ppid.get(root_pid, []))
    visited = {root_pid}
    while stack:
        cpid = stack.pop()
        if cpid in visited:
            continue
        visited.add(cpid)
        child_kb += rss_kb_by_pid.get(cpid, 0)
        stack.extend(children_by_ppid.get(cpid, []))

    child_rss_mb = child_kb / 1024.0
    combined_rss_mb = python_rss_mb + child_rss_mb
    return {
        "python_rss_mb": round(python_rss_mb, 2),
        "child_rss_mb": round(child_rss_mb, 2),
        "combined_rss_mb": round(combined_rss_mb, 2),
    }


async def _run_ws_eval(
    base_url: str,
    ws_url: str,
    pcm_bytes: bytes,
    args: argparse.Namespace,
    server_pid: int | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
    int,
    dict[str, Any],
]:
    all_finals: list[dict[str, Any]] = []
    final_ja_events: list[dict[str, Any]] = []
    interim_count = 0
    rows_by_id: dict[int, dict[str, Any]] = {}
    ordered_terminal_ids: list[int] = []
    errors: list[dict[str, Any]] = []
    rss_samples: list[dict[str, float]] = []
    last_event_mono = time.monotonic()
    stream_done = asyncio.Event()
    stream_start_mono = 0.0

    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
        # Consume initial status message
        _ = await asyncio.wait_for(ws.recv(), timeout=15.0)

        cfg_msg: dict[str, Any] = {
            "type": "config",
            "engine": "local",
            "local_model": args.model,
            "clause_refinement": args.clause_refinement,
        }
        if args.asr_backend != "whisperkit" and getattr(args, "asr_model", None):
            cfg_msg["asr_model"] = args.asr_model
        if args.pause_sec is not None:
            cfg_msg["pause_sec"] = args.pause_sec
        if args.max_chunk_sec is not None:
            cfg_msg["max_chunk_sec"] = args.max_chunk_sec
        await ws.send(json.dumps(cfg_msg))

        async def _receiver() -> None:
            nonlocal last_event_mono, interim_count
            last_final_provisional = False
            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                except asyncio.TimeoutError:
                    idle_limit = (
                        max(6.0, (args.merge_gap_sec or 2.5) + 12.0)
                        if last_final_provisional
                        else max(4.0, (args.merge_gap_sec or 2.5) + 3.0)
                    )
                    if stream_done.is_set() and (time.monotonic() - last_event_mono) >= idle_limit:
                        break
                    continue
                except websockets.ConnectionClosed:
                    break

                if not isinstance(raw, str):
                    continue
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype in {"final_ja", "final_delta", "final"}:
                    last_event_mono = time.monotonic()
                if mtype == "error":
                    errors.append(msg)
                elif mtype == "interim":
                    interim_count += 1
                elif mtype == "final_ja":
                    ja_wall_lag = (
                        round(
                            time.monotonic()
                            - (stream_start_mono + float(msg.get("elapsed_sec", 0.0)) / args.speed),
                            3,
                        )
                        if (args.speed > 0 and stream_start_mono > 0)
                        else None
                    )
                    final_ja_events.append(
                        {
                            "id": msg.get("id"),
                            "replaces_id": msg.get("replaces_id"),
                            "elapsed_sec": msg.get("elapsed_sec"),
                            "asr_ms": msg.get("asr_ms"),
                            "ja_wall_lag_sec": ja_wall_lag,
                        }
                    )
                elif mtype == "final":
                    last_final_provisional = bool(msg.get("provisional", False))
                    recv_mono = time.monotonic()
                    elapsed_sec = float(msg.get("elapsed_sec", 0.0))
                    wall_lag: float | None = None
                    if args.speed > 0 and stream_start_mono > 0:
                        expected_mono = stream_start_mono + (elapsed_sec / args.speed)
                        wall_lag = round(recv_mono - expected_mono, 3)
                    entry = dict(msg)
                    entry["wall_lag_sec"] = wall_lag
                    all_finals.append(entry)

                    row_id = int(entry["id"])
                    replaces_id = entry.get("replaces_id")
                    rows_by_id[row_id] = entry
                    if replaces_id is not None and int(replaces_id) in ordered_terminal_ids:
                        idx = ordered_terminal_ids.index(int(replaces_id))
                        ordered_terminal_ids[idx] = row_id
                    elif row_id not in ordered_terminal_ids:
                        ordered_terminal_ids.append(row_id)

        async def _rss_sampler() -> None:
            if server_pid is None:
                return
            while True:
                sample = await asyncio.to_thread(_sample_process_tree_rss_mb, server_pid)
                if sample is not None:
                    rss_samples.append(sample)
                await asyncio.sleep(2.0)

        recv_task = asyncio.create_task(_receiver())
        rss_task = asyncio.create_task(_rss_sampler())
        try:
            stream_start_mono = time.monotonic()
            chunk_dur_sec = (CHUNK_BYTES / 2) / float(SAMPLE_RATE)
            num_chunks = (len(pcm_bytes) + CHUNK_BYTES - 1) // CHUNK_BYTES
            for chunk_idx in range(num_chunks):
                offset = chunk_idx * CHUNK_BYTES
                await ws.send(pcm_bytes[offset : offset + CHUNK_BYTES])
                if args.speed > 0:
                    target_t = stream_start_mono + (chunk_idx + 1) * (chunk_dur_sec / args.speed)
                    delay = target_t - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                elif chunk_idx % 8 == 0:
                    await asyncio.sleep(0)

            # Trailing silence + flush so final buffered speech is emitted cleanly
            silence_bytes = np.zeros(int(2.0 * SAMPLE_RATE), dtype="<i2").tobytes()
            for offset in range(0, len(silence_bytes), CHUNK_BYTES):
                await ws.send(silence_bytes[offset : offset + CHUNK_BYTES])
                if args.speed > 0:
                    await asyncio.sleep(chunk_dur_sec / args.speed)
            await ws.send(json.dumps({"type": "flush"}))
            last_event_mono = time.monotonic()
            stream_done.set()

            await asyncio.wait_for(recv_task, timeout=300.0)
        finally:
            if not rss_task.done():
                rss_task.cancel()
                try:
                    await rss_task
                except BaseException:
                    pass
            if not recv_task.done():
                recv_task.cancel()
                try:
                    await recv_task
                except BaseException:
                    pass

    if server_pid is not None:
        final_sample = await asyncio.to_thread(_sample_process_tree_rss_mb, server_pid)
        if final_sample is not None:
            rss_samples.append(final_sample)

    process_memory: dict[str, Any] = {
        "peak_python_rss_mb": (
            round(max(s["python_rss_mb"] for s in rss_samples), 2) if rss_samples else None
        ),
        "peak_child_rss_mb": (
            round(max(s["child_rss_mb"] for s in rss_samples), 2) if rss_samples else None
        ),
        "peak_combined_rss_mb": (
            round(max(s["combined_rss_mb"] for s in rss_samples), 2) if rss_samples else None
        ),
        "samples": len(rss_samples),
    }

    async with httpx.AsyncClient(timeout=5.0) as client:
        mem_resp = await client.get(f"{base_url}/memory")
        mem_info = mem_resp.json() if mem_resp.status_code == 200 else {}

    terminal_rows = [rows_by_id[rid] for rid in ordered_terminal_ids if rid in rows_by_id]
    return (
        terminal_rows,
        all_finals,
        errors,
        mem_info,
        final_ja_events,
        interim_count,
        process_memory,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate jp-live-translator on a Japanese audio + WebVTT reference dataset."
    )
    parser.add_argument("--wav", type=Path, default=DEFAULT_WAV, help="Path to 16kHz mono Int16 WAV.")
    parser.add_argument("--vtt", type=Path, default=DEFAULT_VTT, help="Path to reference Japanese WebVTT.")
    parser.add_argument(
        "--window",
        nargs=2,
        type=float,
        metavar=("START", "END"),
        default=None,
        help="Optional time window [START, END] in seconds (e.g. --window 55 355).",
    )
    parser.add_argument("--full", action="store_true", help="Evaluate full WAV duration (default if --window omitted).")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Local MLX LLM model ID.")
    parser.add_argument(
        "--asr-model",
        type=str,
        default=DEFAULT_ASR_MODEL,
        help="MLX ASR model ID (used when --asr-backend != whisperkit).",
    )
    parser.add_argument(
        "--asr-backend",
        choices=["auto", "mlx", "whisperkit"],
        default="mlx",
        help="ASR backend to evaluate (mlx GPU vs whisperkit ANE vs auto).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Streaming speed multiplier (1.0 = real-time 64ms/2048B, 0.0 = fast/unthrottled).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Port for isolated eval server (0 = pick free ephemeral port).",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Output path for JSON evaluation report.")
    parser.add_argument("--out-md", type=Path, default=None, help="Output path for Markdown aligned transcript.")

    # Tunable parameters
    parser.add_argument("--pause-sec", type=float, default=None, help="Override AudioSegmenter pause_sec.")
    parser.add_argument("--max-chunk-sec", type=float, default=None, help="Override AudioSegmenter max_chunk_sec.")
    parser.add_argument("--min-speech-sec", type=float, default=None, help="Override AudioSegmenter min_speech_sec.")
    parser.add_argument("--valley-search-sec", type=float, default=None, help="Override AudioSegmenter valley_search_sec.")
    parser.add_argument("--merge-gap-sec", type=float, default=None, help="Override MERGE_MAX_GAP_SEC.")
    parser.add_argument("--merge-max-chars", type=int, default=None, help="Override MERGE_MAX_CHARS.")
    parser.add_argument("--max-merges", type=int, default=None, help="Override MAX_MERGES_PER_ROW.")
    parser.add_argument("--interim-interval", type=float, default=None, help="Override interim min interval sec.")
    parser.add_argument(
        "--clause-refinement",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable clause_refinement merging.",
    )
    parser.add_argument(
        "--dry-run-vtt",
        action="store_true",
        help="Parse VTT and inspect WAV only without loading MLX models or running inference.",
    )
    parser.add_argument(
        "--asr-diagnostics",
        action="store_true",
        help="Log per-segment transcribe_ja filter diagnostics during evaluation.",
    )
    parser.add_argument("--internal-serve-config", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.internal_serve_config is not None:
        _run_internal_serve(args.internal_serve_config)
        return 0

    if not args.wav.exists():
        print(f"ERROR: WAV file not found: {args.wav}", file=sys.stderr)
        return 2
    if not args.vtt.exists():
        print(f"ERROR: VTT file not found: {args.vtt}", file=sys.stderr)
        return 2

    wav_info = inspect_wav(args.wav)
    all_cues = parse_vtt(args.vtt)
    window = tuple(args.window) if (args.window is not None and not args.full) else None
    w_start = max(0.0, float(window[0])) if window else 0.0
    w_end = min(float(wav_info["duration_sec"]), float(window[1])) if window else float(wav_info["duration_sec"])
    window_cues = filter_cues_for_window(all_cues, w_start, w_end)
    spoken_cues = [c for c in window_cues if c.is_speech]
    non_speech_cues = [c for c in window_cues if not c.is_speech]

    if args.dry_run_vtt:
        filter_breakdown: dict[str, int] = {}
        for c in non_speech_cues:
            reason = c.filter_reason or "unknown"
            filter_breakdown[reason] = filter_breakdown.get(reason, 0) + 1
        summary = {
            "wav": wav_info,
            "vtt_path": str(args.vtt),
            "window": [round(w_start, 3), round(w_end, 3)],
            "total_cues_in_window": len(window_cues),
            "spoken_cues": len(spoken_cues),
            "non_speech_cues": len(non_speech_cues),
            "non_speech_breakdown": filter_breakdown,
            "spoken_ref_chars": sum(len(normalize_ja_for_eval(c.clean_text)) for c in spoken_cues),
            "sample_first_3_spoken": [
                {"index": c.index, "start": round(c.start_sec, 3), "end": round(c.end_sec, 3), "text": c.clean_text}
                for c in spoken_cues[:3]
            ],
            "sample_last_2_spoken": [
                {"index": c.index, "start": round(c.start_sec, 3), "end": round(c.end_sec, 3), "text": c.clean_text}
                for c in spoken_cues[-2:]
            ],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    pcm_bytes, actual_start, actual_end = load_wav_pcm_slice(args.wav, window)
    port = args.port if args.port > 0 else _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws"

    overrides = {
        "pause_sec": args.pause_sec,
        "max_chunk_sec": args.max_chunk_sec,
        "min_speech_sec": args.min_speech_sec,
        "valley_search_sec": args.valley_search_sec,
        "merge_gap_sec": args.merge_gap_sec,
        "merge_max_chars": args.merge_max_chars,
        "max_merges": args.max_merges,
        "interim_interval": args.interim_interval,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}

    with tempfile.TemporaryDirectory(prefix="jp_eval_srv_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        cfg_path = tmp_path / "serve_cfg.json"
        diag_path = (tmp_path / "asr_diag.jsonl") if args.asr_diagnostics else None
        serve_cfg = {
            "port": port,
            "model": args.model,
            "asr_backend": args.asr_backend,
            "asr_model": args.asr_model if args.asr_backend != "whisperkit" else None,
            "overrides": overrides,
            "unbounded_eval_queue": args.speed <= 0,
            "asr_diagnostics_path": str(diag_path) if diag_path else None,
        }
        cfg_path.write_text(json.dumps(serve_cfg), encoding="utf-8")

        env = os.environ.copy()
        env["LOCAL_MODEL"] = args.model
        env["ASR_BACKEND"] = args.asr_backend
        if args.asr_backend != "whisperkit" and args.asr_model:
            env["ASR_MODEL"] = args.asr_model
        env["PYTHONUNBUFFERED"] = "1"
        log_file = (tmp_path / "server.log").open("w+t", encoding="utf-8")

        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--internal-serve-config", str(cfg_path)],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            async def _run() -> tuple[
                dict[str, Any],
                list[dict[str, Any]],
                list[dict[str, Any]],
                list[dict[str, Any]],
                dict[str, Any],
                list[dict[str, Any]],
                int,
                dict[str, Any],
            ]:
                health_info = await _wait_for_server_ready(base_url)
                ws_res = await _run_ws_eval(base_url, ws_url, pcm_bytes, args, server_pid=proc.pid)
                return (health_info, *ws_res)

            (
                health_info,
                terminal_rows,
                all_finals,
                errors,
                mem_info,
                final_ja_events,
                interim_count,
                process_memory,
            ) = asyncio.run(_run())
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            log_file.close()

        asr_diagnostics: list[dict[str, Any]] = []
        if diag_path is not None and diag_path.exists():
            for line in diag_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    asr_diagnostics.append(json.loads(line))

    metrics = compute_metrics(
        spoken_cues=spoken_cues,
        terminal_rows=terminal_rows,
        all_finals=all_finals,
        window_start_sec=actual_start,
        memory_info=mem_info,
        asr_diagnostics=asr_diagnostics,
        final_ja_events=final_ja_events,
        interim_count=interim_count,
        process_memory=process_memory,
        health_info=health_info,
    )
    aligned_rows = align_rows_to_vtt(terminal_rows, spoken_cues, actual_start)

    metadata = {
        "wav": str(args.wav),
        "vtt": str(args.vtt),
        "model": args.model,
        "asr_backend": health_info.get("asr_backend") or args.asr_backend,
        "asr_model": (
            health_info.get("asr_model")
            or health_info.get("model")
            or (args.asr_model if args.asr_backend != "whisperkit" else None)
        ),
        "window_start_sec": round(actual_start, 3),
        "window_end_sec": round(actual_end, 3),
        "speed": args.speed,
        "clause_refinement": args.clause_refinement,
        "overrides": overrides,
    }
    report = {
        "metadata": metadata,
        "metrics": metrics,
        "errors": errors,
        "aligned_transcript": aligned_rows,
        "all_finals": all_finals,
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_md is not None:
        write_markdown_report(args.out_md, metadata, metrics, aligned_rows)

    print(
        json.dumps(
            {
                "metadata": metadata,
                "metrics": {k: v for k, v in metrics.items() if k not in {"skipped_turns", "unresolved_rows", "asr_diagnostics_samples"}},
                "skipped_turns": metrics["skipped_turns"],
                "unresolved_rows_count": len(metrics["unresolved_rows"]),
                "errors_count": len(errors),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
