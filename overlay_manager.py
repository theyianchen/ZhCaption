"""Native macOS floating subtitle overlay subprocess manager."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable

OVERLAY_SRC = Path(__file__).resolve().parent / "overlay" / "subtitle_overlay.swift"
OVERLAY_BIN = Path(__file__).resolve().parent / ".tools" / "subtitle-overlay"

_DISABLED_VALUES = {"0", "false", "no"}
_ENABLED_VALUES = {"1", "true", "yes"}
_ALLOWED_OPACITY_MODES = {"clear", "tint", "dark"}
_ALLOWED_LINE_STATES = {"past", "current", "live"}


def _resolve_native_overlay_enabled() -> bool:
    if sys.platform != "darwin":
        return False
    raw = os.environ.get("NATIVE_OVERLAY_ENABLED")
    if raw is None:
        return True
    val = raw.strip().lower()
    if val in _DISABLED_VALUES:
        return False
    if val in _ENABLED_VALUES:
        return True
    return True


NATIVE_OVERLAY_ENABLED: bool = _resolve_native_overlay_enabled()

EventCallback = Callable[[dict[str, Any]], Awaitable[None]]


def _normalize_render_payload(state: dict[str, Any]) -> dict[str, Any]:
    raw_lines = state.get("lines")
    lines: list[dict[str, str]] = []
    if isinstance(raw_lines, list):
        for item in raw_lines:
            if not isinstance(item, dict):
                continue
            line_state = str(item.get("state") or "current")
            if line_state not in _ALLOWED_LINE_STATES:
                line_state = "current"
            lines.append(
                {
                    "zh": str(item.get("zh") or ""),
                    "ja": str(item.get("ja") or ""),
                    "state": line_state,
                }
            )

    try:
        font_size = int(state.get("font_size", 26))
    except (TypeError, ValueError):
        font_size = 26
    font_size = max(16, min(44, font_size))

    opacity_mode = str(state.get("opacity_mode") or "clear").strip().lower()
    if opacity_mode not in _ALLOWED_OPACITY_MODES:
        opacity_mode = "clear"

    return {
        "type": "render",
        "lines": lines,
        "font_size": font_size,
        "show_ja": bool(state.get("show_ja", True)),
        "opacity_mode": opacity_mode,
        "click_through": bool(state.get("click_through", False)),
    }


class NativeOverlayManager:
    """Manages the lifecycle and NDJSON IPC of the native Swift subtitle overlay."""

    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=20)
        self._on_event: EventCallback | None = None
        self._write_lock = asyncio.Lock()
        self._is_open = False
        self._click_through = False
        self._closing = False

    @property
    def is_open(self) -> bool:
        return self._is_open and self._proc is not None and self._proc.returncode is None

    @property
    def click_through(self) -> bool:
        return self._click_through

    def is_available(self) -> bool:
        if not NATIVE_OVERLAY_ENABLED or sys.platform != "darwin":
            return False
        if OVERLAY_BIN.exists() and os.access(OVERLAY_BIN, os.X_OK):
            return True
        return OVERLAY_SRC.exists() and shutil.which("swiftc") is not None

    def ensure_binary_sync(self) -> Path:
        """Compile the Swift overlay helper if missing or older than source."""
        needs_compile = True
        if OVERLAY_BIN.exists() and os.access(OVERLAY_BIN, os.X_OK):
            if not OVERLAY_SRC.exists() or OVERLAY_BIN.stat().st_mtime >= OVERLAY_SRC.stat().st_mtime:
                needs_compile = False

        if not needs_compile:
            return OVERLAY_BIN

        if not OVERLAY_SRC.exists():
            raise RuntimeError(f"Overlay Swift source not found: {OVERLAY_SRC}")

        swiftc = shutil.which("swiftc")
        if not swiftc:
            raise RuntimeError("swiftc not found in PATH")

        OVERLAY_BIN.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            swiftc,
            "-O",
            "-framework",
            "AppKit",
            "-framework",
            "CoreGraphics",
            str(OVERLAY_SRC),
            "-o",
            str(OVERLAY_BIN),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or f"exit code {result.returncode}").strip()
            raise RuntimeError(f"Failed to compile native overlay: {detail}")

        if not OVERLAY_BIN.exists() or not os.access(OVERLAY_BIN, os.X_OK):
            raise RuntimeError(f"Compiled overlay binary missing or not executable: {OVERLAY_BIN}")

        return OVERLAY_BIN

    async def open(
        self,
        initial_state: dict[str, Any] | None = None,
        on_event: EventCallback | None = None,
    ) -> tuple[bool, str | None]:
        """Launch the native overlay if needed, wait for readiness, and push initial state."""
        if self.is_open:
            if on_event is not None:
                self._on_event = on_event
            if initial_state is not None:
                await self.update(initial_state)
            return True, None

        if not self.is_available():
            return False, "Native overlay is unavailable"

        await self.close()

        try:
            bin_path = await asyncio.to_thread(self.ensure_binary_sync)
            self._stderr_tail.clear()
            self._closing = False
            self._on_event = on_event

            proc = await asyncio.create_subprocess_exec(
                str(bin_path),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._proc = proc
            self._stderr_task = asyncio.create_task(self._drain_stderr(proc))

            await self._wait_for_ready(proc, timeout=3.0)
            self._is_open = True
            self._click_through = False

            if initial_state is not None:
                await self.update(initial_state)

            self._stdout_task = asyncio.create_task(self._read_stdout(proc))
            return True, None
        except Exception as exc:
            await self.close()
            return False, str(exc)

    async def update(self, state: dict[str, Any]) -> bool:
        """Send normalized subtitle/appearance state to the running overlay."""
        proc = self._proc
        if not self.is_open or proc is None or proc.stdin is None:
            return False

        payload = _normalize_render_payload(state)
        self._click_through = bool(payload["click_through"])
        raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")

        async with self._write_lock:
            if not self.is_open or self._proc is not proc or proc.stdin is None:
                return False
            try:
                proc.stdin.write(raw)
                await proc.stdin.drain()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError, RuntimeError):
                self._is_open = False
                self._click_through = False
                return False

    async def close(self) -> None:
        """Terminate the overlay cleanly and cancel background stream tasks."""
        self._closing = True
        self._is_open = False
        self._click_through = False

        proc = self._proc
        stdout_task = self._stdout_task
        stderr_task = self._stderr_task
        self._proc = None
        self._stdout_task = None
        self._stderr_task = None

        if stdout_task is not None and not stdout_task.done():
            stdout_task.cancel()
            try:
                await stdout_task
            except asyncio.CancelledError:
                pass

        if proc is not None:
            async with self._write_lock:
                if proc.stdin is not None and not proc.stdin.is_closing():
                    try:
                        proc.stdin.write(b'{"type":"close"}\n')
                        await proc.stdin.drain()
                    except (BrokenPipeError, ConnectionResetError, OSError, RuntimeError):
                        pass
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass

            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        proc.kill()
                        await proc.wait()

        if stderr_task is not None and not stderr_task.done():
            stderr_task.cancel()
            try:
                await stderr_task
            except asyncio.CancelledError:
                pass

    async def _wait_for_ready(self, proc: asyncio.subprocess.Process, timeout: float) -> None:
        if proc.stdout is None:
            raise RuntimeError("Overlay stdout pipe unavailable")

        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("Timed out waiting for native overlay ready event")

            line_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=remaining)
            if not line_bytes:
                returncode = await proc.wait()
                stderr_msg = " | ".join(self._stderr_tail).strip()
                detail = f"exit code {returncode}" + (f": {stderr_msg}" if stderr_msg else "")
                raise RuntimeError(f"Native overlay exited before ready ({detail})")

            text = line_bytes.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                msg = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict) and msg.get("type") == "ready":
                return

    async def _read_stdout(self, proc: asyncio.subprocess.Process) -> None:
        closed_forwarded = False
        try:
            if proc.stdout is None:
                return
            while True:
                line_bytes = await proc.stdout.readline()
                if not line_bytes:
                    break
                text = line_bytes.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    event = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue

                if event.get("type") == "closed":
                    self._is_open = False
                    self._click_through = False
                    closed_forwarded = True
                    await self._emit_event({"type": "closed"})
                    break

                await self._emit_event(event)
        except asyncio.CancelledError:
            raise
        finally:
            self._is_open = False
            self._click_through = False
            if not self._closing and not closed_forwarded:
                await self._emit_event({"type": "closed"})

    async def _drain_stderr(self, proc: asyncio.subprocess.Process) -> None:
        try:
            if proc.stderr is None:
                return
            while True:
                line_bytes = await proc.stderr.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._stderr_tail.append(line)
        except asyncio.CancelledError:
            raise

    async def _emit_event(self, event: dict[str, Any]) -> None:
        cb = self._on_event
        if cb is None:
            return
        try:
            await cb(event)
        except Exception:
            pass
