from __future__ import annotations

import asyncio
import importlib
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kwargs):
        return "prompt"


class TestASRHotswapRaceRegression(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import server

        mw_mod = sys.modules.get("mlx_whisper.transcribe") or importlib.import_module("mlx_whisper.transcribe")
        self._mw_holder = mw_mod.ModelHolder
        self._saved_holder_model = self._mw_holder.model
        self._saved_holder_path = self._mw_holder.model_path
        self._saved_globals = {
            "asr_backend": server.asr_backend,
            "active_asr_model_id": server.active_asr_model_id,
            "asr_model": server.asr_model,
            "_asr_load_generation": server._asr_load_generation,
            "_asr_switch_task": server._asr_switch_task,
            "model_state": server.model_state,
            "model_error": server.model_error,
            "llm_state": server.llm_state,
            "llm_model": server.llm_model,
            "llm_tokenizer": server.llm_tokenizer,
            "llm_system_cache": server.llm_system_cache,
            "llm_system_prefix_tokens": server.llm_system_prefix_tokens,
            "active_llm_model_id": server.active_llm_model_id,
            "_llm_load_generation": server._llm_load_generation,
            "_llm_switch_task": server._llm_switch_task,
        }

    async def asyncTearDown(self) -> None:
        import server

        for task_attr in ("_asr_switch_task", "_llm_switch_task"):
            task = getattr(server, task_attr, None)
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
        for name, val in self._saved_globals.items():
            setattr(server, name, val)
        self._mw_holder.model = self._saved_holder_model
        self._mw_holder.model_path = self._saved_holder_path

    async def test_cohere_to_whisper_switch_does_not_load_whisper_from_queued_asr(self) -> None:
        import server

        server.asr_backend = "mlx"
        server.active_asr_model_id = "mlx-community/cohere-transcribe-2.0-8bit"
        server.model_state = "ready"
        server.model_error = None
        server._asr_load_generation = 0
        server._asr_switch_task = None
        cohere_obj = SimpleNamespace(
            generate=lambda *_a, **_kw: SimpleNamespace(text="第一句。")
        )
        server.asr_model = cohere_obj
        self._mw_holder.model = None
        self._mw_holder.model_path = None

        server.llm_state = "ready"
        server.llm_model = object()
        server.llm_tokenizer = _FakeTokenizer()
        server.llm_system_cache = None
        server.llm_system_prefix_tokens = None

        loop = asyncio.get_running_loop()
        llm_entered = asyncio.Event()
        llm_gate = threading.Event()
        whisper_calls_with_cohere_still_loaded: list[dict] = []

        class _FakeWS:
            def __init__(self) -> None:
                self.in_q: asyncio.Queue[dict] = asyncio.Queue()
                self.sent: list[dict] = []

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            def __init__(self) -> None:
                self.generation = 0

            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                self.generation += 1
                seg = server.SegmentOutput(
                    audio=np.ones(8000, dtype=np.float32) * 0.1,
                    elapsed_sec=float(self.generation),
                    generation=self.generation,
                    duration_sec=0.5,
                )
                return [seg], None

            def reset(self, reset_clock: bool = True) -> None:
                self.generation += 1

            def flush(self):
                return None

        def _blocking_stream_generate(*_a, **_kw):
            loop.call_soon_threadsafe(llm_entered.set)
            llm_gate.wait(timeout=5.0)
            yield SimpleNamespace(text="第一句翻譯。")

        def _spy_whisper_transcribe(_audio, **kwargs):
            whisper_calls_with_cohere_still_loaded.append(
                {
                    "asr_model_resident": server.asr_model is not None,
                    "repo": kwargs.get("path_or_hf_repo"),
                }
            )
            self._mw_holder.model = "whisper_loaded_while_cohere_resident"
            return {"text": "第二句。", "segments": []}

        def _fake_warmup_asr(model_id: str):
            if server._asr_model_engine(model_id) == "whisper":
                self._mw_holder.model = f"warmed:{model_id}"
                return None
            return SimpleNamespace(generate=lambda *_a, **_kw: SimpleNamespace(text="テスト。"))

        ws = _FakeWS()
        try:
            with (
                patch.object(server, "AudioSegmenter", _FakeSeg),
                patch.object(server.mlx_lm, "stream_generate", side_effect=_blocking_stream_generate),
                patch.object(server.mlx_whisper, "transcribe", side_effect=_spy_whisper_transcribe),
                patch.object(server, "_prefetch_asr_model_sync"),
                patch.object(server, "_warmup_asr_model_sync", side_effect=_fake_warmup_asr),
                patch.object(server.mx, "clear_cache"),
            ):
                ep_task = asyncio.create_task(server.websocket_endpoint(ws))
                await ws.in_q.put(
                    {"type": "websocket.receive", "text": json.dumps({"type": "config", "engine": "local", "clause_refinement": False})}
                )
                # Chunk 1: Cohere ASR -> LLM starts and blocks mlx_executor
                await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01" * 512})
                await asyncio.wait_for(llm_entered.wait(), timeout=2.0)

                # Chunk 2: asr_worker queues ASR onto mlx_executor behind blocked LLM
                await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01" * 512})
                await asyncio.sleep(0.05)

                # Request hot-swap to Whisper BEFORE queued ASR executes
                await ws.in_q.put(
                    {
                        "type": "websocket.receive",
                        "text": json.dumps({"type": "config", "asr_model": "mlx-community/whisper-large-v3-turbo"}),
                    }
                )
                await asyncio.sleep(0.05)

                llm_gate.set()
                if server._asr_switch_task is not None:
                    await asyncio.wait_for(server._asr_switch_task, timeout=3.0)
                await ws.in_q.put({"type": "websocket.disconnect"})
                await asyncio.wait_for(ep_task, timeout=3.0)
        finally:
            llm_gate.set()

        self.assertEqual(
            [c for c in whisper_calls_with_cohere_still_loaded if c["asr_model_resident"]],
            [],
            f"Queued ASR ran mlx_whisper.transcribe while Cohere asr_model was still loaded: {whisper_calls_with_cohere_still_loaded}",
        )

    async def test_whisper_to_cohere_switch_does_not_invoke_cohere_with_none_model(self) -> None:
        import server

        server.asr_backend = "mlx"
        server.active_asr_model_id = "mlx-community/whisper-large-v3-turbo"
        server.model_state = "ready"
        server.model_error = None
        server._asr_load_generation = 0
        server._asr_switch_task = None
        server.asr_model = None
        self._mw_holder.model = "initial_whisper"
        self._mw_holder.model_path = "mlx-community/whisper-large-v3-turbo"

        server.llm_state = "ready"
        server.llm_model = object()
        server.llm_tokenizer = _FakeTokenizer()
        server.llm_system_cache = None
        server.llm_system_prefix_tokens = None

        loop = asyncio.get_running_loop()
        llm_entered = asyncio.Event()
        llm_gate = threading.Event()
        cohere_errors: list[str] = []
        orig_cohere = server._transcribe_ja_cohere

        class _FakeWS:
            def __init__(self) -> None:
                self.in_q: asyncio.Queue[dict] = asyncio.Queue()
                self.sent: list[dict] = []

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            def __init__(self) -> None:
                self.generation = 0

            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                self.generation += 1
                seg = server.SegmentOutput(
                    audio=np.ones(8000, dtype=np.float32) * 0.1,
                    elapsed_sec=float(self.generation),
                    generation=self.generation,
                    duration_sec=0.5,
                )
                return [seg], None

            def reset(self, reset_clock: bool = True) -> None:
                self.generation += 1

            def flush(self):
                return None

        def _blocking_stream_generate(*_a, **_kw):
            loop.call_soon_threadsafe(llm_entered.set)
            llm_gate.wait(timeout=5.0)
            yield SimpleNamespace(text="第一句翻譯。")

        def _spy_cohere(audio, chunk_rms):
            try:
                return orig_cohere(audio, chunk_rms)
            except Exception as exc:
                cohere_errors.append(f"{type(exc).__name__}: {exc}")
                raise

        ws = _FakeWS()
        try:
            with (
                patch.object(server, "AudioSegmenter", _FakeSeg),
                patch.object(server.mlx_lm, "stream_generate", side_effect=_blocking_stream_generate),
                patch.object(server.mlx_whisper, "transcribe", return_value={"text": "第一句。", "segments": []}),
                patch.object(server, "_transcribe_ja_cohere", side_effect=_spy_cohere),
                patch.object(server, "_prefetch_asr_model_sync"),
                patch.object(
                    server,
                    "_warmup_asr_model_sync",
                    return_value=SimpleNamespace(generate=lambda *_a, **_kw: SimpleNamespace(text="テスト。")),
                ),
                patch.object(server.mx, "clear_cache"),
            ):
                ep_task = asyncio.create_task(server.websocket_endpoint(ws))
                await ws.in_q.put(
                    {"type": "websocket.receive", "text": json.dumps({"type": "config", "engine": "local", "clause_refinement": False})}
                )
                await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01" * 512})
                await asyncio.wait_for(llm_entered.wait(), timeout=2.0)

                await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01" * 512})
                await asyncio.sleep(0.05)

                await ws.in_q.put(
                    {
                        "type": "websocket.receive",
                        "text": json.dumps({"type": "config", "asr_model": "mlx-community/cohere-transcribe-2.0-8bit"}),
                    }
                )
                await asyncio.sleep(0.05)

                llm_gate.set()
                if server._asr_switch_task is not None:
                    await asyncio.wait_for(server._asr_switch_task, timeout=3.0)
                await ws.in_q.put({"type": "websocket.disconnect"})
                await asyncio.wait_for(ep_task, timeout=3.0)
        finally:
            llm_gate.set()

        self.assertEqual(
            cohere_errors,
            [],
            f"Queued ASR ran _transcribe_ja_cohere while asr_model was None: {cohere_errors}",
        )

    async def test_startup_warmup_asr_bg_does_not_load_mutated_target_after_switch(self) -> None:
        import server

        server.asr_backend = "mlx"
        server.active_asr_model_id = "mlx-community/cohere-transcribe-2.0-8bit"
        server.model_state = "loading"
        server.model_error = None
        server.asr_model = None
        server._asr_load_generation = 0
        server._asr_switch_task = None

        loop = asyncio.get_running_loop()
        blocker_entered = threading.Event()
        release_blocker = threading.Event()
        warmup_calls: list[str] = []

        def _hold_mlx():
            blocker_entered.set()
            release_blocker.wait(timeout=5.0)

        def _spy_warmup(model_id: str):
            warmup_calls.append(model_id)
            if server._asr_model_engine(model_id) == "whisper":
                self._mw_holder.model = f"loaded:{model_id}"
                return None
            return f"loaded:{model_id}"

        blocker_fut = loop.run_in_executor(server.mlx_executor, _hold_mlx)
        self.assertTrue(blocker_entered.wait(timeout=2.0))

        try:
            with (
                patch.object(server, "_warmup_asr_model_sync", side_effect=_spy_warmup),
                patch.object(server, "_prefetch_asr_model_sync"),
                patch.object(server, "_broadcast_status", new_callable=AsyncMock),
                patch.object(server.mx, "clear_cache"),
            ):
                warmup_task = asyncio.create_task(server._warmup_asr_bg())
                await asyncio.sleep(0.05)

                self.assertTrue(server.request_asr_model_switch("mlx-community/whisper-large-v3-turbo"))
                release_blocker.set()

                await asyncio.wait_for(blocker_fut, timeout=3.0)
                await asyncio.wait_for(warmup_task, timeout=3.0)
                if server._asr_switch_task is not None:
                    await asyncio.wait_for(server._asr_switch_task, timeout=3.0)
        finally:
            release_blocker.set()

        self.assertEqual(
            warmup_calls.count("mlx-community/whisper-large-v3-turbo"),
            1,
            f"Stale startup warmup loaded mutated target Whisper model before gen=1 switch: {warmup_calls}",
        )


if __name__ == "__main__":
    unittest.main()
