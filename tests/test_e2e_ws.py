from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path

import httpx
import numpy as np
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _cleanup_jp_tmp(*paths: Path) -> None:
    for p in paths:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    for p in Path("/tmp").glob("jp_test.*"):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _synthesize_kyoko_pcm_bytes(text: str, stem: str = "jp_test") -> bytes:
    aiff_path = Path(f"/tmp/{stem}.aiff")
    wav_path = Path(f"/tmp/{stem}.wav")
    try:
        subprocess.run(
            ["/usr/bin/say", "-v", "Kyoko", text, "-o", str(aiff_path)],
            check=True,
            capture_output=True,
            timeout=20,
        )
        subprocess.run(
            [
                "/usr/bin/afconvert",
                "-f",
                "WAVE",
                "-d",
                "LEI16@16000",
                "-c",
                "1",
                str(aiff_path),
                str(wav_path),
            ],
            check=True,
            capture_output=True,
            timeout=20,
        )
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000
            return wf.readframes(wf.getnframes())
    finally:
        _cleanup_jp_tmp(aiff_path, wav_path)


def _silence_bytes(seconds: float) -> bytes:
    return np.zeros(int(seconds * 16000), dtype="<i2").tobytes()


def _list_whisperkit_processes() -> list[tuple[int, int, str]]:
    res = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,comm="],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    procs: list[tuple[int, int, str]] = []
    if res.returncode != 0:
        return procs
    for line in res.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid_str, ppid_str, comm = parts
        if "whisperkit-cli" not in Path(comm).name and "whisperkit-cli" not in comm:
            continue
        try:
            procs.append((int(pid_str), int(ppid_str), comm))
        except ValueError:
            continue
    return procs


async def _stream_pcm(ws, pcm_bytes: bytes, chunk_bytes: int = 2048, delay_sec: float = 0.005) -> None:
    for idx in range(0, len(pcm_bytes), chunk_bytes):
        await ws.send(pcm_bytes[idx : idx + chunk_bytes])
        if delay_sec > 0:
            await asyncio.sleep(delay_sec)


async def _recv_until_final(ws, timeout_sec: float = 45.0) -> list[dict]:
    events: list[dict] = []
    deadline = time.monotonic() + timeout_sec
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for final message; got events={events}")
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        if not isinstance(raw, str):
            continue
        msg = json.loads(raw)
        events.append(msg)
        if msg.get("type") == "final":
            return events


async def _recv_until_type(ws, target_type: str, timeout_sec: float = 15.0) -> dict:
    seen: list[dict] = []
    deadline = time.monotonic() + timeout_sec
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for {target_type!r}; got={seen}")
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        if not isinstance(raw, str):
            continue
        msg = json.loads(raw)
        seen.append(msg)
        if msg.get("type") == target_type:
            return msg


class TestE2EWebSocket(unittest.IsolatedAsyncioTestCase):
    port: int
    base_url: str
    ws_url: str
    server_proc: subprocess.Popen | None = None
    _log_file = None
    _expected_asr_backend: str = "mlx"

    @classmethod
    def setUpClass(cls) -> None:
        cls.port = _find_free_port()
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.ws_url = f"ws://127.0.0.1:{cls.port}/ws"
        cls._log_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
        cls._expected_asr_backend = os.environ.get("ASR_BACKEND", "mlx").strip().lower()

        cls.server_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "server:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(cls.port),
            ],
            cwd=str(PROJECT_ROOT),
            env=os.environ.copy(),
            stdout=cls._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )

        # Wait for HTTP /health to come up and both Whisper + Local LLM to become ready.
        deadline = time.monotonic() + 180.0
        last_health: dict | None = None
        while time.monotonic() < deadline:
            if cls.server_proc.poll() is not None:
                cls._log_file.seek(0)
                logs = cls._log_file.read()
                raise RuntimeError(f"Server exited early ({cls.server_proc.returncode}):\n{logs}")
            try:
                resp = httpx.get(f"{cls.base_url}/health", timeout=2.0)
                if resp.status_code == 200:
                    last_health = resp.json()
                    if last_health.get("model_state") == "error":
                        raise RuntimeError(f"Whisper model failed: {last_health}")
                    if last_health.get("llm_state") == "error":
                        raise RuntimeError(f"Local LLM failed: {last_health}")
                    if last_health.get("model_state") == "ready" and last_health.get("llm_state") == "ready":
                        return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)

        raise TimeoutError(f"Server did not become ready within 180s; last_health={last_health}")

    @classmethod
    def tearDownClass(cls) -> None:
        server_pid: int | None = None
        spawned_whisperkit_pids: set[int] = set()
        if cls.server_proc is not None:
            server_pid = cls.server_proc.pid
            spawned_whisperkit_pids = {
                pid for pid, ppid, _ in _list_whisperkit_processes() if ppid == server_pid
            }
            cls.server_proc.terminate()
            try:
                cls.server_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                cls.server_proc.kill()
                cls.server_proc.wait(timeout=5)
            cls.server_proc = None
        if cls._log_file is not None:
            cls._log_file.close()
            cls._log_file = None
        _cleanup_jp_tmp()

        if server_pid is not None:
            pgrep = subprocess.run(
                ["pgrep", "-P", str(server_pid), "whisperkit-cli"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if pgrep.returncode == 0 and pgrep.stdout.strip():
                raise AssertionError(
                    f"Orphaned whisperkit-cli child process(es) of server pid={server_pid} remain: "
                    f"{pgrep.stdout.strip()}"
                )
            remaining = [
                (pid, ppid, comm)
                for pid, ppid, comm in _list_whisperkit_processes()
                if pid in spawned_whisperkit_pids or ppid == server_pid
            ]
            if remaining:
                raise AssertionError(
                    f"Orphaned whisperkit-cli process(es) spawned by server pid={server_pid} remain: "
                    f"{remaining}"
                )

    def _assert_traditional_chinese(self, zh: str) -> None:
        self.assertTrue(zh.strip(), "Expected non-empty Traditional Chinese translation")
        self.assertIsNotNone(_CJK_RE.search(zh), f"Expected CJK characters in zh={zh!r}")
        self.assertNotIn("<think>", zh)
        self.assertNotIn("</think>", zh)

    async def test_01_health_schema(self) -> None:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{self.base_url}/health")
            mem_resp = await client.get(f"{self.base_url}/memory")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["model_state"], "ready")
        self.assertEqual(data["asr_state"], "ready")
        self.assertTrue(data["model_loaded"])
        self.assertIn(data["asr_backend"], {"mlx", "whisperkit"})
        if self._expected_asr_backend in {"mlx", "whisperkit"}:
            self.assertEqual(data["asr_backend"], self._expected_asr_backend)
        else:
            # Default ASR_BACKEND=mlx unless explicitly set to whisperkit/auto
            self.assertEqual(data["asr_backend"], "mlx")
        self.assertEqual(data["asr_model"], data["model"])
        if data["asr_backend"] == "mlx":
            self.assertEqual(data["model"], "mlx-community/cohere-transcribe-2.0-nano-8bit")
            # Zero whisperkit-cli child processes spawned when ASR_BACKEND=mlx
            self.assertIsNotNone(self.server_proc)
            server_pid = self.server_proc.pid
            wk_children = [
                (pid, ppid, comm)
                for pid, ppid, comm in _list_whisperkit_processes()
                if ppid == server_pid
            ]
            self.assertEqual(wk_children, [], f"Unexpected whisperkit-cli child process(es): {wk_children}")
            pgrep = subprocess.run(
                ["pgrep", "-P", str(server_pid), "whisperkit-cli"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            self.assertNotEqual(pgrep.returncode, 0, f"Unexpected whisperkit-cli child PID: {pgrep.stdout.strip()}")
        else:
            self.assertIn("large-v3_turbo", data["model"])
        self.assertIsInstance(data.get("asr_models"), list)
        self.assertEqual(len(data["asr_models"]), 3)
        self.assertEqual(
            [m.get("id") for m in data["asr_models"]],
            [
                "mlx-community/cohere-transcribe-2.0-nano-8bit",
                "mlx-community/cohere-transcribe-2.0-8bit",
                "mlx-community/whisper-large-v3-turbo",
            ],
        )
        self.assertIsNone(data["error"])
        self.assertEqual(data["llm_state"], "ready")
        self.assertEqual(data["llm_model"], "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        self.assertIsInstance(data.get("local_models"), list)
        self.assertEqual(len(data["local_models"]), 3)
        self.assertTrue(all(isinstance(m, dict) for m in data["local_models"]))
        self.assertEqual(
            [m.get("id") for m in data["local_models"]],
            [
                "mlx-community/Qwen3-4B-Instruct-2507-4bit",
                "mlx-community/Qwen3.5-9B-4bit",
                "mlx-community/Qwen3-14B-4bit",
            ],
        )
        self.assertIn(data["vad_backend"], {"silero", "rms"})
        self.assertEqual(data["vad_backend"], "silero")

        self.assertEqual(mem_resp.status_code, 200)
        mem = mem_resp.json()
        self.assertEqual(
            set(mem.keys()),
            {
                "process_rss_mb",
                "mlx_active_mb",
                "mlx_peak_mb",
                "mlx_cache_mb",
                "llm_loaded",
                "llm_state",
                "llm_model",
                "active_connections",
                "dropped_chunks",
            },
        )
        self.assertGreater(mem["process_rss_mb"], 0)
        self.assertTrue(mem["llm_loaded"])
        self.assertEqual(mem["llm_state"], "ready")
        self.assertEqual(mem["llm_model"], "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        self.assertEqual(mem["dropped_chunks"], 0)

    async def test_02_local_streaming_pipeline(self) -> None:
        pcm = _synthesize_kyoko_pcm_bytes(
            "おはようございます。今日はとてもいい天気ですね。",
            stem="jp_test",
        )
        async with websockets.connect(self.ws_url) as ws:
            status_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            self.assertEqual(status_msg["type"], "status")
            self.assertEqual(status_msg["state"], "ready")
            self.assertEqual(status_msg["llm_state"], "ready")
            self.assertEqual(status_msg["vad_backend"], "silero")

            await ws.send(json.dumps({"type": "config", "engine": "local", "clause_refinement": True}))
            await _stream_pcm(ws, pcm + _silence_bytes(0.7))
            await ws.send(json.dumps({"type": "flush"}))

            events = await _recv_until_final(ws, timeout_sec=45.0)

        types = [e["type"] for e in events]
        self.assertIn("final_ja", types)
        self.assertIn("final", types)
        self.assertLess(types.index("final_ja"), types.index("final"))

        final_ja = next(e for e in events if e["type"] == "final_ja")
        final_msg = events[-1]
        deltas = [e for e in events if e["type"] == "final_delta"]

        self.assertEqual(final_ja["id"], final_msg["id"])
        self.assertTrue(final_ja["ja"].strip())
        self.assertGreaterEqual(final_ja["asr_ms"], 0)
        self.assertGreater(final_ja["elapsed_sec"], 0)

        for d in deltas:
            self.assertEqual(d["id"], final_msg["id"])
            self.assertIsInstance(d["zh"], str)

        self.assertIsNone(final_msg.get("replaces_id"))
        self.assertFalse(final_msg.get("provisional"))
        self.assertTrue(final_msg["ja"].strip())
        self._assert_traditional_chinese(final_msg["zh"])
        self.assertGreaterEqual(final_msg["asr_ms"], 0)
        self.assertGreaterEqual(final_msg["mt_ms"], 0)

    async def test_04_clause_refinement_replaces_id(self) -> None:
        full_pcm = _synthesize_kyoko_pcm_bytes(
            "今日はとても天気がいいので、公園に散歩に行きましょう。",
            stem="jp_test",
        )
        samples = np.frombuffer(full_pcm, dtype="<i2").astype(np.float32) / 32768.0
        win = 1600  # 100 ms at 16 kHz
        start = int(len(samples) * 0.35)
        end = int(len(samples) * 0.70)
        best_i = min(
            range(start, end - win, 160),
            key=lambda i: float(np.sqrt(np.mean(samples[i : i + win] ** 2))),
        )
        split_sample = best_i + win // 2
        split_byte = split_sample * 2
        pcm1 = full_pcm[:split_byte]
        pcm2 = full_pcm[split_byte:]

        async with websockets.connect(self.ws_url) as ws:
            status_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            self.assertEqual(status_msg["type"], "status")

            await ws.send(
                json.dumps(
                    {
                        "type": "config",
                        "engine": "local",
                        "clause_refinement": True,
                        "pause_sec": 0.45,
                    }
                )
            )

            # Part 1: incomplete clause flushed immediately so Whisper does not hallucinate trailing period.
            await _stream_pcm(ws, pcm1, chunk_bytes=4096, delay_sec=0.002)
            await ws.send(json.dumps({"type": "flush"}))
            events1 = await _recv_until_final(ws, timeout_sec=45.0)
            final1 = events1[-1]

            # Immediately stream Part 2 so it finalizes within the 2.5s merge window.
            await _stream_pcm(ws, pcm2 + _silence_bytes(0.6), chunk_bytes=4096, delay_sec=0.002)
            await ws.send(json.dumps({"type": "flush"}))
            events2 = await _recv_until_final(ws, timeout_sec=45.0)
            final_ja2 = next(e for e in events2 if e["type"] == "final_ja")
            final2 = events2[-1]

        self.assertTrue(
            final1.get("provisional"),
            f"Expected provisional=True on first incomplete clause; got final1={final1}",
        )
        self.assertEqual(final_ja2.get("replaces_id"), final1["id"])
        self.assertEqual(final2.get("replaces_id"), final1["id"])
        self.assertFalse(final2.get("provisional"))
        self.assertNotEqual(final2["id"], final1["id"])
        self.assertIn(final1["ja"].rstrip("。"), final2["ja"])
        self._assert_traditional_chinese(final2["zh"])

    async def test_05_config_and_same_local_model_noop(self) -> None:
        pcm = _synthesize_kyoko_pcm_bytes(
            "明日は晴れるといいですね。",
            stem="jp_test",
        )
        async with websockets.connect(self.ws_url) as ws:
            status_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            self.assertEqual(status_msg["type"], "status")
            self.assertEqual(status_msg["llm_state"], "ready")
            self.assertEqual(status_msg["llm_model"], "mlx-community/Qwen3-4B-Instruct-2507-4bit")
            self.assertEqual(
                [m.get("id") for m in status_msg.get("local_models", [])],
                [
                    "mlx-community/Qwen3-4B-Instruct-2507-4bit",
                    "mlx-community/Qwen3.5-9B-4bit",
                    "mlx-community/Qwen3-14B-4bit",
                ],
            )

            await ws.send(
                json.dumps(
                    {
                        "type": "config",
                        "engine": "local",
                        "local_model": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
                        "clause_refinement": True,
                    }
                )
            )
            await _stream_pcm(ws, pcm + _silence_bytes(0.7))
            await ws.send(json.dumps({"type": "flush"}))

            events = await _recv_until_final(ws, timeout_sec=45.0)

        types = [e["type"] for e in events]
        self.assertNotIn("error", types)
        self.assertIn("final_ja", types)
        self.assertIn("final", types)
        self.assertLess(types.index("final_ja"), types.index("final"))

        final_msg = events[-1]
        self.assertTrue(final_msg["ja"].strip())
        self._assert_traditional_chinese(final_msg["zh"])

        async with httpx.AsyncClient(timeout=5.0) as client:
            health = (await client.get(f"{self.base_url}/health")).json()
        self.assertEqual(health["llm_state"], "ready")
        self.assertEqual(health["llm_model"], "mlx-community/Qwen3-4B-Instruct-2507-4bit")

    async def test_06_memory_and_consecutive_sessions_clear_stop_reset(self) -> None:
        pcm1 = _synthesize_kyoko_pcm_bytes("おはようございます。今日はいい天気ですね。", stem="jp_test")
        pcm2 = _synthesize_kyoko_pcm_bytes("明日は大阪に行く予定です。", stem="jp_test")
        pcm3 = _synthesize_kyoko_pcm_bytes("昨日見た映画はとても面白かったです。", stem="jp_test")
        pcm4 = _synthesize_kyoko_pcm_bytes("今日は素晴らしい一日でした。", stem="jp_test")

        async with websockets.connect(self.ws_url) as ws:
            status_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            self.assertEqual(status_msg["type"], "status")
            self.assertEqual(status_msg["llm_state"], "ready")

            await ws.send(json.dumps({"type": "config", "engine": "local", "clause_refinement": True}))

            # Video 1
            await _stream_pcm(ws, pcm1 + _silence_bytes(0.7))
            await ws.send(json.dumps({"type": "flush"}))
            final1 = (await _recv_until_final(ws, timeout_sec=45.0))[-1]
            self.assertEqual(final1["session_gen"], 1)
            self.assertEqual(final1["id"], 1)
            self._assert_traditional_chinese(final1["zh"])

            # Clear -> keeps LLM loaded, resets session_gen=2 and final_id=0
            await ws.send(json.dumps({"type": "clear", "client_epoch": 1}))
            cleared = await _recv_until_type(ws, "cleared", timeout_sec=10.0)
            self.assertEqual(cleared["client_epoch"], 1)
            self.assertEqual(cleared["session_gen"], 2)

            async with httpx.AsyncClient(timeout=5.0) as client:
                mem_after_clear = (await client.get(f"{self.base_url}/memory")).json()
            self.assertTrue(mem_after_clear["llm_loaded"])
            self.assertEqual(mem_after_clear["llm_state"], "ready")

            # Video 2
            await _stream_pcm(ws, pcm2 + _silence_bytes(0.7))
            await ws.send(json.dumps({"type": "flush"}))
            final2 = (await _recv_until_final(ws, timeout_sec=45.0))[-1]
            self.assertEqual(final2["session_gen"], 2)
            self.assertEqual(final2["id"], 1)
            self._assert_traditional_chinese(final2["zh"])

            # Stop -> session_gen=3, final_id stays monotonic (> 1)
            await ws.send(json.dumps({"type": "stop", "client_epoch": 2}))
            stopped = await _recv_until_type(ws, "stopped", timeout_sec=10.0)
            self.assertEqual(stopped["client_epoch"], 2)
            self.assertEqual(stopped["session_gen"], 3)

            # Video 3
            await _stream_pcm(ws, pcm3 + _silence_bytes(0.7))
            await ws.send(json.dumps({"type": "flush"}))
            final3 = (await _recv_until_final(ws, timeout_sec=45.0))[-1]
            self.assertEqual(final3["session_gen"], 3)
            self.assertGreater(final3["id"], final2["id"])
            self._assert_traditional_chinese(final3["zh"])

            # Reset -> unloads LLM immediately and increments session_gen=4, resets final_id=0
            await ws.send(json.dumps({"type": "reset", "client_epoch": 3}))
            reset_ack = await _recv_until_type(ws, "reset", timeout_sec=15.0)
            self.assertEqual(reset_ack["client_epoch"], 3)
            self.assertEqual(reset_ack["session_gen"], 4)

            async with httpx.AsyncClient(timeout=5.0) as client:
                mem_after_reset = (await client.get(f"{self.base_url}/memory")).json()
            self.assertFalse(mem_after_reset["llm_loaded"])
            self.assertEqual(mem_after_reset["llm_state"], "unloaded")

            # Warmup reload and run Video 4 cleanly
            await ws.send(json.dumps({"type": "warmup_llm"}))
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                msg = await _recv_until_type(ws, "status", timeout_sec=120.0)
                if msg.get("llm_state") == "ready":
                    break
            else:
                raise TimeoutError("LLM did not return to ready after warmup_llm")

            await _stream_pcm(ws, pcm4 + _silence_bytes(0.7))
            await ws.send(json.dumps({"type": "flush"}))
            final4 = (await _recv_until_final(ws, timeout_sec=45.0))[-1]
            self.assertEqual(final4["session_gen"], 4)
            self.assertEqual(final4["id"], 1)
            self._assert_traditional_chinese(final4["zh"])

            # HTTP POST /reset also resets active connection and unloads LLM
            async with httpx.AsyncClient(timeout=10.0) as client:
                http_reset = await client.post(f"{self.base_url}/reset")
                mem_after_http_reset = (await client.get(f"{self.base_url}/memory")).json()
            self.assertEqual(http_reset.status_code, 200)
            http_reset_data = http_reset.json()
            self.assertEqual(http_reset_data["status"], "ok")
            self.assertEqual(http_reset_data["llm_state"], "unloaded")
            self.assertGreaterEqual(http_reset_data["reset_connections"], 1)
            self.assertFalse(mem_after_http_reset["llm_loaded"])
            self.assertEqual(mem_after_http_reset["llm_state"], "unloaded")
            self.assertEqual(mem_after_http_reset["dropped_chunks"], 0)

    async def test_07_pure_local_mode_no_google_fallback(self) -> None:
        pcm = _synthesize_kyoko_pcm_bytes(
            "今日はとてもいい天気ですね。散歩に行きましょう。",
            stem="jp_test",
        )
        async with websockets.connect(self.ws_url) as ws:
            status_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            self.assertEqual(status_msg["type"], "status")
            self.assertIn(status_msg.get("asr_backend"), {"mlx", "whisperkit"})
            if self._expected_asr_backend in {"mlx", "whisperkit"}:
                self.assertEqual(status_msg.get("asr_backend"), self._expected_asr_backend)

            if status_msg.get("llm_state") != "ready":
                await ws.send(json.dumps({"type": "warmup_llm"}))
                deadline = time.monotonic() + 120.0
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("LLM did not return to ready for pure_local test")
                    msg = await _recv_until_type(ws, "status", timeout_sec=remaining)
                    if msg.get("llm_state") == "ready":
                        break

            await ws.send(
                json.dumps(
                    {
                        "type": "config",
                        "engine": "local",
                        "clause_refinement": True,
                    }
                )
            )
            await _stream_pcm(ws, pcm + _silence_bytes(0.7))
            await ws.send(json.dumps({"type": "flush"}))

            events = await _recv_until_final(ws, timeout_sec=45.0)

        types = [e["type"] for e in events]
        self.assertNotIn("error", types)
        self.assertIn("final_ja", types)
        self.assertIn("final", types)
        self.assertLess(types.index("final_ja"), types.index("final"))

        final_msg = events[-1]
        self.assertTrue(final_msg["ja"].strip())
        self._assert_traditional_chinese(final_msg["zh"])

    async def test_08_runtime_asr_model_hot_swap(self) -> None:
        async with httpx.AsyncClient(timeout=5.0) as client:
            init_health = (await client.get(f"{self.base_url}/health")).json()
        if init_health.get("asr_backend") != "mlx":
            self.skipTest(f"Runtime MLX ASR hot-swap applies to asr_backend=mlx (got {init_health.get('asr_backend')})")

        pcm_nano = _synthesize_kyoko_pcm_bytes("おはようございます。今日はいい天気ですね。", stem="jp_test")
        pcm_whisper = _synthesize_kyoko_pcm_bytes("明日は東京に行く予定です。", stem="jp_test")
        pcm_cohere_2b = _synthesize_kyoko_pcm_bytes("昨日見た映画はとても面白かったです。", stem="jp_test")

        swap_plan = [
            ("mlx-community/cohere-transcribe-2.0-8bit", pcm_cohere_2b),
            ("mlx-community/whisper-large-v3-turbo", pcm_whisper),
            ("mlx-community/cohere-transcribe-2.0-nano-8bit", pcm_nano),
        ]

        async with websockets.connect(self.ws_url) as ws:
            status_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            self.assertEqual(status_msg["type"], "status")
            self.assertEqual(status_msg["asr_backend"], "mlx")
            self.assertEqual(status_msg["asr_model"], "mlx-community/cohere-transcribe-2.0-nano-8bit")
            self.assertEqual(status_msg["asr_state"], "ready")
            self.assertEqual(
                [m.get("id") for m in status_msg.get("asr_models", [])],
                [
                    "mlx-community/cohere-transcribe-2.0-nano-8bit",
                    "mlx-community/cohere-transcribe-2.0-8bit",
                    "mlx-community/whisper-large-v3-turbo",
                ],
            )

            if status_msg.get("llm_state") != "ready":
                await ws.send(json.dumps({"type": "warmup_llm"}))
                llm_deadline = time.monotonic() + 120.0
                while True:
                    remaining = llm_deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("LLM did not return to ready before ASR hot-swap test")
                    msg = await _recv_until_type(ws, "status", timeout_sec=remaining)
                    if msg.get("llm_state") == "ready":
                        break

            for target_asr, pcm in swap_plan:
                await ws.send(
                    json.dumps(
                        {
                            "type": "config",
                            "engine": "local",
                            "clause_refinement": False,
                            "asr_model": target_asr,
                        }
                    )
                )

                saw_loading = False
                deadline = time.monotonic() + 120.0
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"Timed out waiting for ASR model {target_asr!r} to become ready")
                    msg = await _recv_until_type(ws, "status", timeout_sec=remaining)
                    if msg.get("state") == "error" or msg.get("asr_state") == "error":
                        raise AssertionError(f"ASR hot-swap to {target_asr!r} failed: {msg}")
                    if msg.get("asr_model") == target_asr:
                        if msg.get("state") == "loading" and msg.get("asr_state") == "loading":
                            saw_loading = True
                        if msg.get("state") == "ready" and msg.get("asr_state") == "ready":
                            break

                self.assertTrue(saw_loading, f"Expected loading status transition when switching to {target_asr}")

                async with httpx.AsyncClient(timeout=5.0) as client:
                    h = (await client.get(f"{self.base_url}/health")).json()
                self.assertEqual(h["asr_model"], target_asr)
                self.assertEqual(h["model"], target_asr)
                self.assertEqual(h["asr_state"], "ready")
                self.assertEqual(h["llm_state"], "ready")

                await _stream_pcm(ws, pcm + _silence_bytes(0.7))
                await ws.send(json.dumps({"type": "flush"}))
                events = await _recv_until_final(ws, timeout_sec=60.0)
                types = [e["type"] for e in events]
                self.assertNotIn("error", types, f"Unexpected error events on {target_asr}: {events}")
                self.assertIn("final_ja", types)
                self.assertIn("final", types)

                final_msg = events[-1]
                self.assertTrue(final_msg["ja"].strip(), f"Empty ja transcription for {target_asr}")
                self._assert_traditional_chinese(final_msg["zh"])

        # Verify zero whisperkit-cli child processes running after all hot-swaps
        self.assertIsNotNone(self.server_proc)
        server_pid = self.server_proc.pid
        wk_children = [
            (pid, ppid, comm)
            for pid, ppid, comm in _list_whisperkit_processes()
            if ppid == server_pid
        ]
        self.assertEqual(wk_children, [], f"Unexpected whisperkit-cli child process(es) after hot-swap: {wk_children}")
        pgrep = subprocess.run(
            ["pgrep", "-P", str(server_pid), "whisperkit-cli"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        self.assertNotEqual(pgrep.returncode, 0, f"Unexpected whisperkit-cli child PID: {pgrep.stdout.strip()}")


if __name__ == "__main__":
    unittest.main()
