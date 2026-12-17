from __future__ import annotations

import asyncio
import gc
import importlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = PROJECT_ROOT / "static" / "index.html"
JSC_PATH = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")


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


def _synthesize_kyoko_16k_pcm(text: str, stem: str = "jp_test") -> np.ndarray:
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
            raw = wf.readframes(wf.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    finally:
        _cleanup_jp_tmp(aiff_path, wav_path)


def _float_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 32767.0 / 32768.0)
    return (clipped * 32768.0).astype("<i2").tobytes()


def _make_bgm(num_samples: int, seed: int = 42, rms_level: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples, dtype=np.float32) / 16000.0
    hum = 0.5 * np.sin(2.0 * np.pi * 110.0 * t) + 0.3 * np.sin(2.0 * np.pi * 220.0 * t)
    noise = rng.normal(0.0, 0.35, size=num_samples).astype(np.float32)
    bgm = (hum + noise).astype(np.float32)
    current_rms = float(np.sqrt(np.mean(bgm * bgm)))
    if current_rms > 0:
        bgm = bgm * (rms_level / current_rms)
    return bgm


class TestEnvironmentImports(unittest.TestCase):
    def test_required_packages_import_cleanly(self) -> None:
        import mlx_audio.stt  # noqa: F401
        import mlx_lm  # noqa: F401
        import mlx_whisper  # noqa: F401
        import pysilero_vad  # noqa: F401
        from pysilero_vad import SileroVoiceActivityDetector  # noqa: F401
        import server

        self.assertEqual(server.SAMPLE_RATE, 16000)
        self.assertEqual(server.ASR_MODEL_ID, "mlx-community/cohere-transcribe-2.0-nano-8bit")
        self.assertEqual(server.MODEL_ID, server.ASR_MODEL_ID)
        self.assertEqual(server.WHISPER_MODEL_ID, "mlx-community/whisper-large-v3-turbo")
        self.assertEqual(server.LLM_MODEL_ID, "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        self.assertEqual(
            [m["id"] for m in server.ASR_MODELS],
            [
                "mlx-community/cohere-transcribe-2.0-nano-8bit",
                "mlx-community/cohere-transcribe-2.0-8bit",
                "mlx-community/whisper-large-v3-turbo",
            ],
        )
        self.assertEqual(
            server.ALLOWED_ASR_MODELS,
            {
                "mlx-community/cohere-transcribe-2.0-8bit",
                "mlx-community/cohere-transcribe-2.0-nano-8bit",
                "mlx-community/whisper-large-v3-turbo",
            },
        )
        self.assertTrue(any(m["id"] == "mlx-community/Qwen3-4B-Instruct-2507-4bit" for m in server.LOCAL_MODELS))
        self.assertIn("mlx-community/Qwen3-4B-Instruct-2507-4bit", server.ALLOWED_LOCAL_MODELS)


class TestSileroVADSegmenter(unittest.TestCase):
    def test_silero_vad_with_bgm_and_kyoko_speech(self) -> None:
        import server

        seg = server.AudioSegmenter()
        self.assertEqual(seg.vad_backend, "silero")
        self.assertEqual(seg.frame_samples, 512)
        self.assertEqual(seg._preroll.maxlen, 10)
        self.assertAlmostEqual(seg.pause_sec, 0.50, places=2)
        self.assertAlmostEqual(seg.max_chunk_sec, 6.0, places=2)
        self.assertAlmostEqual(seg.min_speech_sec, 0.45, places=2)
        self.assertAlmostEqual(seg.interim_min_sec, 0.85, places=2)
        self.assertAlmostEqual(seg.interim_interval_sec, 0.90, places=2)

        speech = _synthesize_kyoko_16k_pcm("おはようございます。今日はとてもいい天気ですね。")
        leading_bgm = _make_bgm(int(0.8 * 16000), seed=1, rms_level=0.009)
        speech_bgm = _make_bgm(len(speech), seed=2, rms_level=0.009)
        trailing_bgm = _make_bgm(int(1.0 * 16000), seed=3, rms_level=0.009)

        # Feed leading BGM only: must stay out of speech.
        finals, interim = seg.add_pcm(_float_to_pcm16_bytes(leading_bgm))
        self.assertEqual(finals, [])
        self.assertIsNone(interim)
        self.assertFalse(seg.in_speech)

        # Mix speech over BGM and feed in 1024-sample (64 ms) chunks like browser worklet.
        mixed_speech = np.clip(speech + speech_bgm, -0.99, 0.99)
        chunk_samples = 1024
        saw_speech_entry = False
        saw_interim = False
        emitted_finals = []

        for idx in range(0, len(mixed_speech), chunk_samples):
            chunk = mixed_speech[idx : idx + chunk_samples]
            f_list, i_out = seg.add_pcm(_float_to_pcm16_bytes(chunk))
            if seg.in_speech and not saw_speech_entry:
                saw_speech_entry = True
                # Preroll (up to 10 frames) + triggering frames, no duplicate frames.
                self.assertGreaterEqual(len(seg._speech_buf), 2)
                self.assertLessEqual(len(seg._speech_buf), 12)
                self.assertEqual(len(seg._speech_probs), len(seg._speech_buf))
            if i_out is not None:
                saw_interim = True
                # Verify cold-start fix: first interim must fire promptly around interim_min_sec (~0.85s),
                # not delayed until interim_min_sec + interim_interval_sec (1.75s).
                self.assertLess(len(i_out.audio) / 16000.0, 1.50)
            emitted_finals.extend(f_list)

        self.assertTrue(saw_speech_entry, "Silero VAD failed to detect Kyoko speech over BGM")
        self.assertTrue(saw_interim, "Cold-start interim failed to fire during speech")

        # Feed trailing BGM silence to trigger pause-based final emission.
        for idx in range(0, len(trailing_bgm), chunk_samples):
            chunk = trailing_bgm[idx : idx + chunk_samples]
            f_list, _ = seg.add_pcm(_float_to_pcm16_bytes(chunk))
            emitted_finals.extend(f_list)

        if not emitted_finals:
            flushed = seg.flush()
            if flushed is not None:
                emitted_finals.append(flushed)

        self.assertGreaterEqual(len(emitted_finals), 1)
        total_emitted_sec = sum(len(f.audio) for f in emitted_finals) / 16000.0
        self.assertGreaterEqual(total_emitted_sec, 0.55)

        # Verify flush() emits remaining buffered speech >= 0.5s when paused mid-utterance.
        seg2 = server.AudioSegmenter()
        mid_speech = _synthesize_kyoko_16k_pcm("こんにちは、みなさん。", stem="jp_test")
        seg2.add_pcm(_float_to_pcm16_bytes(mid_speech))
        flushed2 = seg2.flush()
        self.assertIsNotNone(flushed2)
        self.assertGreaterEqual(len(flushed2.audio) / 16000.0, 0.5)

    def test_last_interim_at_cold_start_explicit(self) -> None:
        import server

        seg = server.AudioSegmenter()
        speech = _synthesize_kyoko_16k_pcm(
            "今日は新しいプロジェクトについてお話ししたいと思います。",
            stem="jp_test",
        )
        # Feed 1024-sample chunks in a tight loop (< 50 ms wall clock total).
        # With last_interim_at initialized to 0.0 on speech entry, interim fires as soon as
        # _speech_samples >= 0.85s without waiting 0.90s of wall-clock time.
        first_interim_sec = None
        for idx in range(0, len(speech), 1024):
            finals, interim = seg.add_pcm(_float_to_pcm16_bytes(speech[idx : idx + 1024]))
            if interim is not None and first_interim_sec is None:
                first_interim_sec = len(interim.audio) / 16000.0
                break
            if finals:
                break

        self.assertIsNotNone(first_interim_sec, "First interim did not fire during fast speech feed")
        self.assertGreaterEqual(first_interim_sec, 0.85)
        self.assertLess(first_interim_sec, 1.35)

    def test_silero_vad_recovers_after_long_loud_vocalization(self) -> None:
        import server

        sr = server.SAMPLE_RATE
        t = np.arange(30 * sr, dtype=np.float32) / sr
        freq = 420.0 + 60.0 * np.sin(2.0 * np.pi * 1.3 * t) + 15.0 * np.sin(2.0 * np.pi * 5.5 * t)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        sig = (
            0.5 * np.sin(phase)
            + 0.35 * np.sin(2.0 * phase)
            + 0.2 * np.sin(3.0 * phase)
            + 0.1 * np.sin(4.0 * phase)
        )
        env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.7 * t)
        noise = np.random.default_rng(42).normal(0.0, 0.08, size=len(t)).astype(np.float32)
        moan30 = np.clip((sig * env + noise) * 0.6, -0.99, 0.99).astype(np.float32)

        quiet_speech = _synthesize_kyoko_16k_pcm("おはようございます。今日はとてもいい天気ですね。") * 0.25
        silence = np.zeros(sr, dtype=np.float32)
        stream = np.concatenate([moan30, quiet_speech, silence])

        seg = server.AudioSegmenter()
        saw_speech_entry = False
        emitted_finals = []
        for idx in range(0, len(stream), 1024):
            f_list, _ = seg.add_pcm(_float_to_pcm16_bytes(stream[idx : idx + 1024]))
            if idx >= len(moan30) and seg.in_speech:
                saw_speech_entry = True
            emitted_finals.extend(f_list)
        flushed = seg.flush()
        if flushed is not None:
            emitted_finals.append(flushed)

        self.assertTrue(saw_speech_entry, "Silero VAD failed to recover on quiet speech after 30s loud vocalization")
        post_moan_sec = sum(len(f.audio) for f in emitted_finals if f.elapsed_sec > 30.0) / float(sr)
        self.assertGreaterEqual(post_moan_sec, 0.5)

    def test_silero_vad_resets_after_pause_and_valley_split(self) -> None:
        import server

        seg = server.AudioSegmenter(pause_sec=0.50, max_chunk_sec=3.0)
        speech = _synthesize_kyoko_16k_pcm("おはようございます。今日はとてもいい天気ですね。")
        silence = np.zeros(int(0.8 * server.SAMPLE_RATE), dtype=np.float32)

        with patch.object(seg._vad, "reset", wraps=seg._vad.reset) as mock_vad_reset:
            # 1) Pause finalization calls _vad.reset()
            emitted = []
            for idx in range(0, len(speech), 1024):
                f_list, _ = seg.add_pcm(_float_to_pcm16_bytes(speech[idx : idx + 1024]))
                emitted.extend(f_list)
            for idx in range(0, len(silence), 1024):
                f_list, _ = seg.add_pcm(_float_to_pcm16_bytes(silence[idx : idx + 1024]))
                emitted.extend(f_list)
            self.assertGreaterEqual(len(emitted), 1)
            self.assertGreaterEqual(mock_vad_reset.call_count, 1)

            # 2) Valley split at max_chunk_sec calls _vad.reset()
            mock_vad_reset.reset_mock()
            long_speech = np.tile(speech, 2)
            valley_emitted = []
            for idx in range(0, len(long_speech), 1024):
                f_list, _ = seg.add_pcm(_float_to_pcm16_bytes(long_speech[idx : idx + 1024]))
                valley_emitted.extend(f_list)
                if valley_emitted:
                    break
            self.assertGreaterEqual(len(valley_emitted), 1)
            self.assertEqual(mock_vad_reset.call_count, 1)

            # 3) Explicit reset(reset_clock=True) still calls _vad.reset() once
            mock_vad_reset.reset_mock()
            seg.reset(reset_clock=True)
            mock_vad_reset.assert_called_once()


class TestClauseDetection(unittest.TestCase):
    def test_incomplete_ja_clauses(self) -> None:
        from server import _is_incomplete_ja_clause

        incomplete_cases = [
            "今日はとても天気がいいし、",
            "ちょっとコンビニへ,",
            "駅に行って",
            "電車で",
            "行きたかったが",
            "昨日買ったばかりなんですけど",
            "少し難しいけれど",
            "時間がないから",
            "雨が降っているので",
            "約束したのに",
            "値段も安いし",
            "よく考えれば",
            "家に着いたら",
            "音楽を聴きながら",
            "彼がそう言ったって",
            "映画を見るとか",
            "今日の予定は",
            "その本を",
            "友達に",
            "彼と",
            "私の",
            "これも",
            # R1 casual continuatives & punctuation
            "映画を見たり",
            "本を読んだり",
            "それなら",
            "歩きつつ",
            "というか",
            "っていうか",
            "っていう",
            "という",
            "みたいな",
            "ような",
            "それでね…",
            "えっと...",
            "だから〜",
            # Exact-match hesitation fillers
            "えっと",
            "あの",
            "その",
            "なんか",
            "つまり",
            "それで",
            "だから",
            "でも",
            "じゃあ",
        ]
        for ja in incomplete_cases:
            with self.subTest(ja=ja):
                self.assertTrue(_is_incomplete_ja_clause(ja), f"Expected incomplete: {ja!r}")

    def test_complete_ja_sentences(self) -> None:
        from server import _is_incomplete_ja_clause

        complete_cases = [
            "",
            "   ",
            "おはようございます。",
            "今日はいい天気ですね？",
            "本当にすごい！",
            "本当ですか?",
            "やった!",
            "「おはようございます。」",
            "（本当にすごい！）",
            "『どうしたの？』",
            "今日はとてもいい天気です",
            "これから公園に行きます",
            "昨日はありがとうございました",
            "よくわかりませんでした",
            "そうなんですね",
            "そうですか",
            "行きます",
            # R1 casual backchannels must remain complete (not merge into next speaker)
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
            # Standalone/complete phrases containing filler substrings without exact match
            "昨日のこともそうや",
            "これはなんでもないよ",
            "つまりそういうことだ",
            "そんなのなんか変だ",
            "それでいいと思う",
        ]
        for ja in complete_cases:
            with self.subTest(ja=ja):
                self.assertFalse(_is_incomplete_ja_clause(ja), f"Expected complete: {ja!r}")

    def test_premature_period_stems_are_incomplete(self) -> None:
        from server import _is_incomplete_ja_clause

        premature_cases = [
            "その作り方で作らないと。",
            "もう口の使い方とか。",
            "「その作り方で作らないと。」",
            "冷凍工場で働いたり、イタリア。",
        ]
        for ja in premature_cases:
            with self.subTest(ja=ja):
                self.assertTrue(_is_incomplete_ja_clause(ja), f"Expected incomplete premature period: {ja!r}")

        still_complete = [
            "おはようございます。",
            "明日は大阪に行く予定です。",
            "そうですか。",
            "ありがとうございました。",
            "イタリア。",
        ]
        for ja in still_complete:
            with self.subTest(ja=ja):
                self.assertFalse(_is_incomplete_ja_clause(ja), f"Expected complete: {ja!r}")


class TestPcmDownsamplerJSC(unittest.TestCase):
    def _extract_worklet_code(self) -> str:
        html = HTML_PATH.read_text(encoding="utf-8")
        match = re.search(r"const\s+WORKLET_CODE\s*=\s*`(.*?)`;", html, re.DOTALL)
        self.assertIsNotNone(match, "Could not locate WORKLET_CODE template string in static/index.html")
        return match.group(1)

    def _run_jsc(self, script_body: str) -> dict:
        self.assertTrue(JSC_PATH.exists(), f"jsc not found at {JSC_PATH}")
        worklet_code = self._extract_worklet_code()
        harness = f"""
        var sampleRate = 16000;
        var _registeredProcessors = {{}};
        class AudioWorkletProcessor {{
          constructor() {{
            this.port = {{ postMessage: function() {{}} }};
          }}
        }}
        function registerProcessor(name, cls) {{
          _registeredProcessors[name] = cls;
        }}
        {worklet_code}
        (function() {{
          {script_body}
        }})();
        """
        tmp_js = Path("/tmp/jp_test.worklet_check.js")
        try:
            tmp_js.write_text(harness, encoding="utf-8")
            proc = subprocess.run(
                [str(JSC_PATH), str(tmp_js)],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            return json.loads(proc.stdout.strip())
        finally:
            _cleanup_jp_tmp(tmp_js)

    def test_16khz_fast_path(self) -> None:
        result = self._run_jsc(
            """
            sampleRate = 16000;
            const Cls = _registeredProcessors["pcm-downsampler"];
            const proc = new Cls();
            const emitted = [];
            proc.port.postMessage = (msg) => {
              emitted.push({ arr: Array.from(new Int16Array(msg.pcm)), rms: msg.rms });
            };
            const expected = [];
            for (let b = 0; b < 8; b++) {
              const block = new Float32Array(128);
              for (let i = 0; i < 128; i++) {
                const v = ((b * 128 + i) - 512) / 1024;
                block[i] = v;
                expected.push(v < 0 ? Math.trunc(v * 0x8000) : Math.trunc(v * 0x7fff));
              }
              proc.process([[block]]);
            }
            print(JSON.stringify({
              chunkSize: proc.chunkSize,
              emittedCount: emitted.length,
              firstLen: emitted[0].arr.length,
              remainingBuf: proc.buffer.length,
              actual: emitted[0].arr,
              expected: expected
            }));
            """
        )
        self.assertEqual(result["chunkSize"], 1024)
        self.assertEqual(result["emittedCount"], 1)
        self.assertEqual(result["firstLen"], 1024)
        self.assertEqual(result["remainingBuf"], 0)
        self.assertEqual(result["actual"], result["expected"])

    def test_48khz_zero_dropped_samples(self) -> None:
        result = self._run_jsc(
            """
            sampleRate = 48000;
            const Cls = _registeredProcessors["pcm-downsampler"];
            const proc = new Cls();
            const emitted = [];
            proc.port.postMessage = (msg) => {
              emitted.push({ arr: Array.from(new Int16Array(msg.pcm)), rms: msg.rms });
            };

            const bufLengthsAfter3Blocks = [];
            // Feed 24 blocks of 128 samples = 3072 input samples = exact 1024 output samples.
            // Place a distinct impulse across indices 126, 127 (block 0) and 0 (block 1)
            // — indices 126 and 127 were previously dropped by Math.floor(128 / 3) = 42.
            for (let b = 0; b < 24; b++) {
              const block = new Float32Array(128);
              if (b === 0) {
                block[126] = 0.6;
                block[127] = 0.6;
              } else if (b === 1) {
                block[0] = 0.6;
              }
              proc.process([[block]]);
              if (b < 3) {
                bufLengthsAfter3Blocks.push(proc.buffer.length);
              }
            }

            print(JSON.stringify({
              bufLengthsAfter3Blocks: bufLengthsAfter3Blocks,
              emittedCount: emitted.length,
              remainingBuf: proc.buffer.length,
              tailLen: proc.tail.length,
              phase: proc.phase,
              sample42: emitted[0].arr[42],
              nonZeroIndices: emitted[0].arr
                .map((v, i) => v !== 0 ? i : -1)
                .filter(i => i >= 0)
            }));
            """
        )
        # 3 x 128-sample blocks -> 42, 42+43=85, 85+43=128
        self.assertEqual(result["bufLengthsAfter3Blocks"], [42, 85, 128])
        self.assertEqual(result["emittedCount"], 1)
        self.assertEqual(result["remainingBuf"], 0)
        self.assertEqual(result["tailLen"], 0)
        self.assertAlmostEqual(result["phase"], 0.0, places=9)
        self.assertEqual(result["nonZeroIndices"], [42])
        self.assertAlmostEqual(result["sample42"], int(0.6 * 0x7FFF), delta=1)

    def test_44100hz_dc_and_continuous_phase(self) -> None:
        result = self._run_jsc(
            """
            sampleRate = 44100;
            const Cls = _registeredProcessors["pcm-downsampler"];
            const proc = new Cls();
            const emitted = [];
            proc.port.postMessage = (msg) => {
              emitted.push(Array.from(new Int16Array(msg.pcm)));
            };

            const totalBlocks = 80; // 10240 input samples
            const dc = 0.25;
            for (let b = 0; b < totalBlocks; b++) {
              const ch0 = new Float32Array(128).fill(dc + 0.1);
              const ch1 = new Float32Array(128).fill(dc - 0.1);
              proc.process([[ch0, ch1]]);
            }

            const totalOut = emitted.reduce((acc, c) => acc + c.length, 0) + proc.buffer.length;
            const flatOut = emitted.flat();
            const minVal = Math.min(...flatOut);
            const maxVal = Math.max(...flatOut);

            print(JSON.stringify({
              totalIn: totalBlocks * 128,
              totalOut: totalOut,
              emittedChunks: emitted.length,
              bufferedRemainder: proc.buffer.length,
              phase: proc.phase,
              tailLen: proc.tail.length,
              minVal: minVal,
              maxVal: maxVal
            }));
            """
        )
        expected_out = math.floor((80 * 128) / (44100 / 16000))
        self.assertEqual(result["totalOut"], expected_out)
        self.assertEqual(result["emittedChunks"], expected_out // 1024)
        self.assertEqual(result["bufferedRemainder"], expected_out % 1024)
        self.assertGreaterEqual(result["phase"], 0.0)
        self.assertLess(result["phase"], 1.0)
        self.assertLessEqual(result["tailLen"], math.ceil(44100 / 16000))
        expected_i16 = int(0.25 * 0x7FFF)
        self.assertLessEqual(abs(result["minVal"] - expected_i16), 1)
        self.assertLessEqual(abs(result["maxVal"] - expected_i16), 1)


class TestLocalModelSelector(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import server

        self._saved_globals = {
            "active_llm_model_id": server.active_llm_model_id,
            "llm_state": server.llm_state,
            "llm_error": server.llm_error,
            "llm_model": server.llm_model,
            "llm_tokenizer": server.llm_tokenizer,
            "llm_system_cache": server.llm_system_cache,
            "llm_system_prefix_tokens": server.llm_system_prefix_tokens,
            "_llm_load_generation": server._llm_load_generation,
            "_llm_switch_task": server._llm_switch_task,
            "_idle_unload_task": server._idle_unload_task,
        }

    async def asyncTearDown(self) -> None:
        import server

        server._cancel_idle_unload_task()
        task = server._llm_switch_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
        for name, val in self._saved_globals.items():
            setattr(server, name, val)

    def test_supported_local_models_catalog(self) -> None:
        import server

        expected_ids = [
            "mlx-community/Qwen3-4B-Instruct-2507-4bit",
            "mlx-community/Qwen3.5-9B-4bit",
            "mlx-community/Qwen3-14B-4bit",
        ]
        self.assertEqual(server.LLM_MODEL_ID, "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        self.assertEqual([m["id"] for m in server.LOCAL_MODELS], expected_ids)
        self.assertEqual(server.ALLOWED_LOCAL_MODELS, set(expected_ids))
        self.assertIn("mlx-community/Qwen3-4B-Instruct-2507-4bit", server.ALLOWED_LOCAL_MODELS)

    async def test_switch_model_transitions_state_and_clears_cache(self) -> None:
        import server

        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"
        server.llm_state = "ready"
        server.llm_error = None
        server.llm_model = object()
        server.llm_tokenizer = object()
        server._llm_load_generation = 0
        server._llm_switch_task = None

        fake_model = object()
        fake_tokenizer = object()
        call_order: list[str] = []

        def _fake_configure() -> None:
            call_order.append("configure")

        def _fake_warmup(model_id: str) -> tuple[object, object]:
            call_order.append(f"warmup:{model_id}")
            return fake_model, fake_tokenizer

        with (
            patch.object(server, "_configure_mlx_memory_sync", side_effect=_fake_configure),
            patch.object(server, "_warmup_llm_sync", side_effect=_fake_warmup) as mock_warmup,
            patch.object(server.mx, "set_wired_limit") as mock_wired_limit,
            patch.object(server.mx, "clear_cache") as mock_clear_cache,
            patch.object(server, "_broadcast_status", new_callable=AsyncMock) as mock_broadcast,
        ):
            started = server.request_local_model_switch("mlx-community/Qwen3-14B-4bit")
            self.assertTrue(started)
            self.assertEqual(server.llm_state, "loading")
            self.assertEqual(server.active_llm_model_id, "mlx-community/Qwen3-14B-4bit")
            self.assertIsNotNone(server._llm_switch_task)

            await server._llm_switch_task

            # Switch back 14B -> 9B, and 9B -> 4B as well
            started_back = server.request_local_model_switch("mlx-community/Qwen3.5-9B-4bit")
            self.assertTrue(started_back)
            await server._llm_switch_task

            started_4b = server.request_local_model_switch("mlx-community/Qwen3-4B-Instruct-2507-4bit")
            self.assertTrue(started_4b)
            await server._llm_switch_task

        self.assertEqual(server.llm_state, "ready")
        self.assertIsNone(server.llm_error)
        self.assertEqual(server.active_llm_model_id, "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        self.assertIs(server.llm_model, fake_model)
        self.assertIs(server.llm_tokenizer, fake_tokenizer)
        mock_clear_cache.assert_called()
        mock_wired_limit.assert_any_call(0)
        self.assertEqual(
            call_order,
            [
                "configure",
                "warmup:mlx-community/Qwen3-14B-4bit",
                "configure",
                "warmup:mlx-community/Qwen3.5-9B-4bit",
                "configure",
                "warmup:mlx-community/Qwen3-4B-Instruct-2507-4bit",
            ],
        )
        self.assertEqual(mock_warmup.call_count, 3)
        self.assertGreaterEqual(mock_broadcast.await_count, 6)

    async def test_switch_to_same_active_model_is_noop(self) -> None:
        import server

        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"
        server._llm_load_generation = 3
        server._llm_switch_task = None

        for state in ("ready", "loading"):
            with self.subTest(llm_state=state):
                server.llm_state = state
                result = server.request_local_model_switch("mlx-community/Qwen3.5-9B-4bit")
                self.assertFalse(result)
                self.assertEqual(server._llm_load_generation, 3)
                self.assertIsNone(server._llm_switch_task)

    async def test_invalid_model_id_rejected(self) -> None:
        import server

        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"
        server.llm_state = "ready"
        server._llm_load_generation = 2
        server._llm_switch_task = None

        for bad_id in ("bad/model", "mlx-community/unsupported-model-4bit"):
            with self.subTest(bad_id=bad_id):
                result = server.request_local_model_switch(bad_id)
                self.assertFalse(result)
                self.assertEqual(server.active_llm_model_id, "mlx-community/Qwen3.5-9B-4bit")
                self.assertEqual(server.llm_state, "ready")
                self.assertEqual(server._llm_load_generation, 2)
                self.assertIsNone(server._llm_switch_task)

    async def test_rapid_switch_coalescing_settles_on_latest_model(self) -> None:
        import server

        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"
        server.llm_state = "ready"
        server.llm_error = None
        server.llm_model = object()
        server.llm_tokenizer = object()
        server._llm_load_generation = 0
        server._llm_switch_task = None

        def _fake_warmup(model_id: str) -> tuple[str, str]:
            time.sleep(0.02)
            return (f"model:{model_id}", f"tok:{model_id}")

        with (
            patch.object(server, "_warmup_llm_sync", side_effect=_fake_warmup),
            patch.object(server.mx, "clear_cache"),
            patch.object(server, "_broadcast_status", new_callable=AsyncMock),
        ):
            self.assertTrue(server.request_local_model_switch("mlx-community/Qwen3-14B-4bit"))
            task1 = server._llm_switch_task
            self.assertIsNotNone(task1)

            self.assertTrue(server.request_local_model_switch("mlx-community/Qwen3.5-9B-4bit"))
            task2 = server._llm_switch_task
            self.assertIsNotNone(task2)

            await asyncio.gather(task1, task2)

        self.assertEqual(server.active_llm_model_id, "mlx-community/Qwen3.5-9B-4bit")
        self.assertEqual(server.llm_state, "ready")
        self.assertIsNone(server.llm_error)
        self.assertEqual(server.llm_model, "model:mlx-community/Qwen3.5-9B-4bit")
        self.assertEqual(server.llm_tokenizer, "tok:mlx-community/Qwen3.5-9B-4bit")

    async def test_load_error_sets_error_state_and_message(self) -> None:
        import server

        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"
        server.llm_state = "ready"
        server.llm_error = None
        server.llm_model = object()
        server.llm_tokenizer = object()
        server._llm_load_generation = 0
        server._llm_switch_task = None

        with (
            patch.object(server, "_warmup_llm_sync", side_effect=RuntimeError("simulated weight load failure")),
            patch.object(server.mx, "clear_cache") as mock_clear_cache,
            patch.object(server, "_broadcast_status", new_callable=AsyncMock) as mock_broadcast,
        ):
            self.assertTrue(server.request_local_model_switch("mlx-community/Qwen3-14B-4bit"))
            await server._llm_switch_task

        self.assertEqual(server.llm_state, "error")
        self.assertIn("simulated weight load failure", server.llm_error or "")
        self.assertIsNone(server.llm_model)
        self.assertIsNone(server.llm_tokenizer)
        mock_clear_cache.assert_called()
        self.assertGreaterEqual(mock_broadcast.await_count, 2)


class TestLatencyOptimizations(unittest.TestCase):
    def test_compute_local_max_tokens_bounds(self) -> None:
        import server
        from server import _compute_local_max_tokens

        expected_cap = max(160, server.MERGE_MAX_CHARS + 40)
        for short_text in ("", "   ", "はい", "こんにちは"):
            with self.subTest(short_text=short_text):
                self.assertEqual(_compute_local_max_tokens(short_text), 48)
                self.assertGreaterEqual(_compute_local_max_tokens(short_text), 48)

        medium_text = "今日はとてもいい天気なので公園へ散歩に行きましょうか。"  # 26 chars -> 78
        medium_tokens = _compute_local_max_tokens(medium_text)
        self.assertEqual(medium_tokens, len(medium_text.strip()) * 3)
        self.assertGreater(medium_tokens, 48)
        self.assertLess(medium_tokens, expected_cap)

        long_text = "あ" * 100
        self.assertEqual(_compute_local_max_tokens(long_text), expected_cap)
        self.assertLessEqual(_compute_local_max_tokens(long_text), expected_cap)

    def test_frontend_includes_model_selector_and_no_google_translate(self) -> None:
        html = HTML_PATH.read_text(encoding="utf-8")
        self.assertIn('id="localModelSelect"', html)
        self.assertIn('id="geminiModelSelect"', html)
        self.assertNotIn('id="fastInterimCheck"', html)
        self.assertNotIn('id="pureLocalCheck"', html)
        self.assertNotIn('value="free"', html)
        self.assertNotIn("GTX", html)
        self.assertIn('id="btnReset"', html)
        self.assertIn('const DEFAULT_ASR_MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit";', html)
        self.assertIn('const DEFAULT_LOCAL_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit";', html)
        self.assertIn('const SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v3";', html)
        self.assertIn('const ALLOWED_ENGINES = new Set(["local", "gemini"]);', html)
        for model_id in (
            "mlx-community/Qwen3-4B-Instruct-2507-4bit",
            "mlx-community/Qwen3.5-9B-4bit",
            "mlx-community/Qwen3-14B-4bit",
        ):
            with self.subTest(model_id=model_id):
                self.assertIn(f'value="{model_id}"', html)


class TestQwen14BOptimizationsAndBackpressure(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import server

        self._saved_globals = {
            "active_llm_model_id": server.active_llm_model_id,
            "model_state": server.model_state,
            "llm_state": server.llm_state,
            "llm_error": server.llm_error,
            "llm_model": server.llm_model,
            "llm_tokenizer": server.llm_tokenizer,
            "llm_system_cache": server.llm_system_cache,
            "llm_system_prefix_tokens": server.llm_system_prefix_tokens,
        }

    async def asyncTearDown(self) -> None:
        import server

        for name, val in self._saved_globals.items():
            setattr(server, name, val)

    def test_system_prompt_kv_cache_immutability(self) -> None:
        import mlx.core as mx
        from mlx_lm.models.cache import ArraysCache, KVCache
        import server

        kv = KVCache()
        kv.update_and_fetch(mx.ones((1, 2, 136, 4)), mx.ones((1, 2, 136, 4)))
        kv.keys = kv.keys[..., : kv.offset, :]
        kv.values = kv.values[..., : kv.offset, :]
        mx.eval(kv.keys, kv.values)

        arr_cache = ArraysCache(size=2)
        arr_cache[0] = mx.ones((1, 4))
        arr_cache[1] = mx.zeros((1, 4))
        mx.eval(arr_cache.cache)

        base_cache = [kv, arr_cache]
        orig_sum = float(mx.sum(kv.keys))

        for step in range(3):
            cloned = server._clone_prompt_cache(base_cache)
            cloned[0].update_and_fetch(
                mx.full((1, 2, 16, 4), float(step + 2)),
                mx.full((1, 2, 16, 4), float(step + 2)),
            )
            cloned[1][0] = mx.full((1, 4), float(step + 9))
            mx.eval(cloned[0].keys, cloned[0].values, cloned[1][0])

            self.assertEqual(kv.offset, 136)
            self.assertEqual(cloned[0].offset, 152)
            self.assertAlmostEqual(float(mx.sum(kv.keys)), orig_sum, places=5)
            self.assertAlmostEqual(float(mx.sum(arr_cache[0])), 4.0, places=5)

    def test_local_model_context_turns_and_sanitization(self) -> None:
        import server

        self.assertEqual(server._local_context_turns("mlx-community/Qwen3-4B-Instruct-2507-4bit"), 4)
        self.assertEqual(server._local_context_turns("mlx-community/Qwen3.5-9B-4bit"), 3)
        self.assertEqual(server._local_context_turns("mlx-community/Qwen3-14B-4bit"), 2)
        self.assertFalse(server._is_large_local_model("mlx-community/Qwen3-4B-Instruct-2507-4bit"))
        self.assertTrue(server._is_large_local_model("mlx-community/Qwen3.5-9B-4bit"))
        self.assertTrue(server._is_large_local_model("mlx-community/Qwen3-14B-4bit"))

        long_ja = "あ" * 150
        long_zh = "繁" * 150
        ctx = [(f"ja{i}", f"zh{i}") for i in range(5)] + [(long_ja, long_zh)]
        msgs = server._build_chat_messages("こんにちは", ctx, max_turns=2)
        # system + 2 context turns (4 msgs) + current user = 6 messages
        self.assertEqual(len(msgs), 6)
        self.assertEqual(msgs[1]["content"], "ja4")
        self.assertEqual(len(msgs[3]["content"]), server.CONTEXT_ENTRY_MAX_CHARS)
        self.assertEqual(len(msgs[4]["content"]), server.CONTEXT_ENTRY_MAX_CHARS)

        self.assertTrue(server._is_sane_context_pair("おはようございます", "早安"))
        self.assertFalse(server._is_sane_context_pair("はい", ""))
        self.assertFalse(server._is_sane_context_pair("はい", "重複" * 100))

    def test_context_pair_rejects_kana_and_meta_notes_and_sanitizes_zh(self) -> None:
        import server

        self.assertTrue(server._is_sane_context_pair("おはようございます", "早安"))
        self.assertFalse(server._is_sane_context_pair("おはようございます", "早安です"))
        self.assertFalse(server._is_sane_context_pair("コーヒー", "咖啡テスト"))
        self.assertFalse(server._is_sane_context_pair("テスト", "這句話（語意不明）"))
        self.assertFalse(server._is_sane_context_pair("テスト", "無法辨識"))
        self.assertFalse(server._is_sane_context_pair("そうですか", "是啊（指代前文提到的問題）"))

        self.assertEqual(server._sanitize_zh_output("今天天氣很好（語意不明）"), "今天天氣很好")
        self.assertEqual(server._sanitize_zh_output("請再說一次（無法辨識）謝謝"), "請再說一次謝謝")
        self.assertEqual(server._sanitize_zh_output("請再說一次 (無法辨識) 謝謝"), "請再說一次 謝謝")
        self.assertEqual(server._sanitize_zh_output("是啊。（指代前文提到的問題或現象）"), "是啊。")
        self.assertEqual(server._sanitize_zh_output("飯野さん您好"), "飯野先生您好")
        self.assertEqual(server._sanitize_zh_output("完全正常的繁體中文翻譯"), "完全正常的繁體中文翻譯")

    async def test_local_mt_deadline_timeout_emits_error_without_external_fallback(self) -> None:
        import server

        server.llm_state = "ready"
        server.llm_model = object()
        server.active_llm_model_id = "mlx-community/Qwen3-14B-4bit"

        class _FakeTok:
            bos_token = None

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return "prompt"

            def encode(self, text, add_special_tokens=True):
                return [1, 2, 3]

        server.llm_tokenizer = _FakeTok()

        def _slow_stream(*_args, **_kwargs):
            time.sleep(0.18)
            yield SimpleNamespace(text="")
            time.sleep(0.18)
            yield SimpleNamespace(text="遲來的輸出")

        with (
            patch.object(server, "LOCAL_MT_TIMEOUT_SEC", 0.08),
            patch.object(server.mlx_lm, "stream_generate", side_effect=_slow_stream),
        ):
            zh, warn = await server.translate_ja_to_zh_tw(
                "おはようございます",
                "local",
                "",
                [],
            )

        self.assertEqual(zh, "")
        self.assertIsNotNone(warn)
        self.assertIn("Local LLM error", warn)

    async def test_premerge_lookahead_avoids_double_mt(self) -> None:
        import server

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            def __init__(self) -> None:
                self.generation = 0
                self.calls = 0

            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                self.generation += 1
                self.calls += 1
                return [
                    server.SegmentOutput(
                        audio=np.ones(16000, dtype=np.float32) * 0.1,
                        elapsed_sec=float(self.calls * 1.5),
                        generation=self.generation,
                    )
                ], None

            def flush(self):
                return None

        asr_outputs = [
            "おはようございます。",  # complete sentence so pending_merge stays None
            "今日はいい天気なので",  # incomplete clause
            "公園に散歩に行きましょう。",  # completes the clause while both sit in mt_queue
        ]
        asr_idx = 0

        def _fake_transcribe(_audio, initial_prompt=None):
            nonlocal asr_idx
            val = asr_outputs[asr_idx]
            asr_idx += 1
            return val

        mt_calls: list[str] = []
        first_mt_started = asyncio.Event()
        release_first_mt = asyncio.Event()

        async def _fake_translate(text, *_args, **_kwargs):
            mt_calls.append(text)
            if len(mt_calls) == 1:
                first_mt_started.set()
                await release_first_mt.wait()
            return f"ZH:{text}", None

        server.model_state = "ready"
        server.llm_state = "ready"
        server.active_llm_model_id = "mlx-community/Qwen3-14B-4bit"

        ws = _FakeWS()
        with (
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "transcribe_ja", side_effect=_fake_transcribe),
            patch.object(server, "translate_ja_to_zh_tw", side_effect=_fake_translate),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "config", "engine": "local", "clause_refinement": True})})
            # 1st segment starts MT and blocks until 2nd + 3rd are already queued in mt_queue
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.wait_for(first_mt_started.wait(), timeout=2.0)

            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.05)
            release_first_mt.set()
            await asyncio.sleep(0.08)

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)

        # Segments 2 and 3 should have pre-merged before MT -> total 2 MT calls instead of 3+
        self.assertEqual(len(mt_calls), 2)
        self.assertEqual(mt_calls[1], "今日はいい天気なので公園に散歩に行きましょう。")

    async def test_3min_qwen14b_stress_bounded_lag_zero_misses_and_fast_disconnect(self) -> None:
        import server

        SCALE = 0.02  # 50x speedup: 168s of speech in ~3.4s real time

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[tuple[float, dict]] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append((time.monotonic(), data))

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            def __init__(self) -> None:
                self.generation = 0
                self.elapsed = 0.0

            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                self.generation += 1
                self.elapsed += 2.8
                return [
                    server.SegmentOutput(
                        audio=np.ones(16000, dtype=np.float32) * 0.1,
                        elapsed_sec=self.elapsed,
                        generation=self.generation,
                    )
                ], None

            def flush(self):
                return None

        utterances = [
            "今日はとても天気がいいので",
            "公園に散歩に行きましょう。",
            "昨日見た映画がすごく面白かったんですけど",
            "最後の展開が本当に予想外でした。",
            "みなさんは最近おすすめのアニメとか",
            "あったらコメント欄で教えてくださいね。",
            "ちょっと待ってください、音声は",
            "ちゃんと聞こえていますか？よかったです。",
            "ではさっそく本題に入っていきたいと",
            "思いますのでよろしくお願いします。",
        ]
        utt_idx = 0

        def _fake_transcribe(_audio, initial_prompt=None):
            nonlocal utt_idx
            time.sleep(0.45 * SCALE)
            ja = f"[{utt_idx}]" + utterances[utt_idx % len(utterances)]
            utt_idx += 1
            return ja

        async def _fake_local(text, recent_context, on_delta=None, cancel_event=None, max_turns=2, **_kw):
            # Realistic Qwen3-14B timing with KV prefix cache (system prompt prefilled)
            ctx_slice = list(recent_context)[-max_turns:] if max_turns > 0 else []
            delta_toks = sum(len(j[:90]) + len(z[:90]) + 12 for j, z in ctx_slice) + len(text) + 12
            out_toks = max(12, int(len(text) * 1.1))
            total_s = (delta_toks / 180.0) + (out_toks / 27.0)

            def _sync():
                # Respect cancellation per token (~40ms simulated)
                steps = max(1, int(total_s / 0.1))
                for _ in range(steps):
                    if cancel_event is not None and cancel_event.is_set():
                        return ""
                    time.sleep((total_s / steps) * SCALE)
                return f"繁中:{text[:24]}"

            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(server.mlx_executor, _sync)

        server.model_state = "ready"
        server.llm_state = "ready"
        server.llm_model = object()
        server.llm_tokenizer = object()
        server.active_llm_model_id = "mlx-community/Qwen3-14B-4bit"

        ws = _FakeWS()
        max_lag_sim_sec = 0.0
        with (
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "transcribe_ja", side_effect=_fake_transcribe),
            patch.object(server, "_translate_local_streaming", side_effect=_fake_local),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "config", "engine": "local", "clause_refinement": True}),
                }
            )
            for i in range(60):
                await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
                await asyncio.sleep(2.8 * SCALE)
                finals = [d for _, d in ws.sent if d.get("type") == "final"]
                if finals:
                    sim_elapsed = (i + 1) * 2.8
                    lag = sim_elapsed - finals[-1]["elapsed_sec"]
                    max_lag_sim_sec = max(max_lag_sim_sec, lag)

            await asyncio.sleep(0.25)
            await ws.in_q.put({"type": "websocket.disconnect"})
            t_disc = time.monotonic()
            await asyncio.wait_for(ep_task, timeout=2.0)
            drain_sim_sec = (time.monotonic() - t_disc) / SCALE

        finals = [d for _, d in ws.sent if d.get("type") == "final"]
        # Every emitted segment [0..59] must appear in final translations (either standalone or merged)
        covered_indices: set[int] = set()
        for f in finals:
            for match in re.findall(r"\[(\d+)\]", f["ja"]):
                covered_indices.add(int(match))

        self.assertEqual(covered_indices, set(range(60)), "Missed spoken segments during 3-minute stress test")
        self.assertLess(max_lag_sim_sec, 12.0, f"Lag grew too large: {max_lag_sim_sec:.2f}s")
        self.assertLess(drain_sim_sec, 2.5, f"Zombie drain after disconnect took {drain_sim_sec:.2f}s simulated")

    def test_frontend_reconnect_row_keys_do_not_overwrite(self) -> None:
        self.assertTrue(JSC_PATH.exists(), f"jsc not found at {JSC_PATH}")
        html = HTML_PATH.read_text(encoding="utf-8")

        def _extract_fn(name: str) -> str:
            m = re.search(rf"(function\s+{name}\s*\([^)]*\)\s*\{{.*?\n    \}})", html, re.DOTALL)
            self.assertIsNotNone(m, f"Could not extract {name} from static/index.html")
            return m.group(1)

        make_row_key_src = _extract_fn("makeRowKey")
        handle_final_ja_src = _extract_fn("handleFinalJa")
        handle_final_delta_src = _extract_fn("handleFinalDelta")
        handle_final_src = _extract_fn("handleFinal")

        script = f"""
        let wsSessionId = 0;
        let entries = [];
        const rowById = new Map();
        const streamingIds = new Set();
        const emptyState = {{ style: {{ display: 'block' }} }};
        const appendedRows = [];
        const transcriptWrap = {{ appendChild(el) {{ appendedRows.push(el); }} }};

        function clearInterim() {{}}
        function updateTelemetryUI() {{}}
        function scrollToBottomIfPinned() {{}}
        function renderPip() {{}}
        function formatMMSS(sec) {{ return String(sec || 0); }}
        function createRowElement(entry, isStreaming) {{
          const zhEl = {{ textContent: entry.zh || '' }};
          const jaEl = {{ textContent: entry.ja || '' }};
          const tsEl = {{ textContent: formatMMSS(entry.elapsed_sec || 0) }};
          const classes = new Set(['row']);
          if (isStreaming) classes.add('streaming');
          if (entry.provisional) classes.add('provisional');
          return {{
            dataset: {{ id: entry.id != null ? String(entry.id) : '' }},
            classList: {{
              add(c) {{ classes.add(c); }},
              remove(c) {{ classes.delete(c); }},
              toggle(c, force) {{ if (force) classes.add(c); else classes.delete(c); }},
              has(c) {{ return classes.has(c); }}
            }},
            querySelector(sel) {{
              if (sel === '.zh') return zhEl;
              if (sel === '.ja') return jaEl;
              if (sel === '.ts') return tsEl;
              return null;
            }}
          }};
        }}

        {make_row_key_src}
        {handle_final_ja_src}
        {handle_final_delta_src}
        {handle_final_src}

        // Session 1
        wsSessionId += 1;
        handleFinalJa({{ id: 1, replaces_id: null, elapsed_sec: 2, ja: '一回目', asr_ms: 400 }});
        handleFinal({{ id: 1, replaces_id: null, elapsed_sec: 2, ja: '一回目', zh: '第一次', provisional: false, asr_ms: 400, mt_ms: 500 }});

        // Simulate WebSocket disconnect + reconnect -> Session 2 restarts id=1
        wsSessionId += 1;
        handleFinalJa({{ id: 1, replaces_id: null, elapsed_sec: 3, ja: '二回目', asr_ms: 420 }});
        handleFinalDelta({{ id: 1, zh: '第二' }});
        handleFinal({{ id: 1, replaces_id: null, elapsed_sec: 3, ja: '二回目', zh: '第二次', provisional: false, asr_ms: 420, mt_ms: 520 }});

        print(JSON.stringify({{
          entryCount: entries.length,
          appendedCount: appendedRows.length,
          row0Zh: appendedRows[0].querySelector('.zh').textContent,
          row1Zh: appendedRows[1].querySelector('.zh').textContent,
          entries: entries.map(e => ({{ id: e.id, key: e.key, zh: e.zh }}))
        }}));
        """
        tmp_js = Path("/tmp/jp_test.reconnect_check.js")
        try:
            tmp_js.write_text(script, encoding="utf-8")
            proc = subprocess.run(
                [str(JSC_PATH), str(tmp_js)],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            res = json.loads(proc.stdout.strip())
        finally:
            _cleanup_jp_tmp(tmp_js)

        self.assertEqual(res["entryCount"], 2)
        self.assertEqual(res["appendedCount"], 2)
        self.assertEqual(res["row0Zh"], "第一次")
        self.assertEqual(res["row1Zh"], "第二次")
        self.assertEqual([e["key"] for e in res["entries"]], ["1:1", "2:1"])


class TestR1AudioGapMultiClauseAndUpgrade(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import server

        self._saved_globals = {
            "active_llm_model_id": server.active_llm_model_id,
            "model_state": server.model_state,
            "llm_state": server.llm_state,
            "llm_error": server.llm_error,
            "llm_model": server.llm_model,
            "llm_tokenizer": server.llm_tokenizer,
            "llm_system_cache": server.llm_system_cache,
            "llm_system_prefix_tokens": server.llm_system_prefix_tokens,
            "_llm_load_generation": server._llm_load_generation,
            "_llm_switch_task": server._llm_switch_task,
            "_idle_unload_task": server._idle_unload_task,
        }

    async def asyncTearDown(self) -> None:
        import server

        server._cancel_idle_unload_task()
        task = server._llm_switch_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
        for name, val in self._saved_globals.items():
            setattr(server, name, val)

    def test_is_within_merge_gap_stream_time_vs_wall_clock(self) -> None:
        import server

        # Stream-time gap = part2_start (5.0 - 1.5 = 3.5) - prev_end (3.0) = 0.5s <= 2.5s
        # Even though wall-clock finalized_at - prev_finalized_at = 6.0s > 2.5s, must merge!
        item_ok = server.FinalAsrItem(
            ja="散歩に行きましょう。",
            elapsed_sec=5.0,
            asr_ms=500,
            finalized_at=106.0,
            duration_sec=1.5,
        )
        self.assertTrue(server._is_within_merge_gap(3.0, 100.0, item_ok))

        # Stream-time gap = (8.0 - 1.5 = 6.5) - 3.0 = 3.5s > 2.5s -> must NOT merge
        item_far = server.FinalAsrItem(
            ja="別の話題です。",
            elapsed_sec=8.0,
            asr_ms=500,
            finalized_at=101.0,
            duration_sec=1.5,
        )
        self.assertFalse(server._is_within_merge_gap(3.0, 100.0, item_far))

        # Legacy duration_sec == 0 falls back to wall-clock gap
        legacy_ok = server.FinalAsrItem(
            ja="続き",
            elapsed_sec=10.0,
            asr_ms=100,
            finalized_at=102.0,
            duration_sec=0.0,
        )
        self.assertTrue(server._is_within_merge_gap(3.0, 100.0, legacy_ok))

    async def test_audio_gap_merge_and_three_clause_max_merges(self) -> None:
        import server

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            def __init__(self) -> None:
                self.generation = 0
                self.segments = [
                    (3.0, 1.5),   # Part 1 ends at 3.0s
                    (5.0, 1.2),   # Part 2 starts at 3.8s (gap 0.8s <= 2.5s)
                    (7.0, 1.4),   # Part 3 starts at 5.6s (gap 0.6s <= 2.5s)
                ]
                self.idx = 0

            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                self.generation += 1
                el, dur = self.segments[self.idx]
                self.idx += 1
                return [
                    server.SegmentOutput(
                        audio=np.ones(int(dur * 16000), dtype=np.float32) * 0.1,
                        elapsed_sec=el,
                        generation=self.generation,
                        duration_sec=dur,
                    )
                ], None

            def flush(self):
                return None

        asr_outputs = [
            "今日は天気がいいので",   # incomplete
            "駅まで歩いたり",         # still incomplete -> re-arms (merge_count=1 < 2)
            "カフェに寄りました。",   # completes 3-clause sentence (merge_count=2)
        ]
        asr_idx = 0

        def _fake_transcribe(_audio, initial_prompt=None):
            nonlocal asr_idx
            val = asr_outputs[asr_idx]
            asr_idx += 1
            return val

        async def _fake_local(text, recent_context, **_kw):
            return f"LLM:{text}"

        server.model_state = "ready"
        server.llm_state = "ready"
        server.llm_model = object()
        server.llm_tokenizer = object()
        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"

        ws = _FakeWS()
        # Shift FinalAsrItem.finalized_at forward by +10s per item so wall-clock delta > MERGE_MAX_GAP_SEC
        # without touching global time.monotonic().
        orig_final_item = server.FinalAsrItem
        item_counter = 0

        def _shifted_final_item(*args, **kwargs):
            nonlocal item_counter
            if "finalized_at" in kwargs:
                kwargs["finalized_at"] = kwargs["finalized_at"] + (item_counter * 10.0)
            item_counter += 1
            return orig_final_item(*args, **kwargs)

        with (
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "transcribe_ja", side_effect=_fake_transcribe),
            patch.object(server, "_translate_local_streaming", side_effect=_fake_local),
            patch.object(server, "FinalAsrItem", side_effect=_shifted_final_item),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "config", "engine": "local", "clause_refinement": True}),
                }
            )
            for _ in range(3):
                await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
                await asyncio.sleep(0.05)

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)

        finals = [m for m in ws.sent if m.get("type") == "final"]
        self.assertEqual(len(finals), 3)
        self.assertTrue(finals[0]["provisional"])
        self.assertEqual(finals[1]["replaces_id"], finals[0]["id"])
        self.assertTrue(finals[1]["provisional"])
        self.assertEqual(finals[2]["replaces_id"], finals[1]["id"])
        self.assertFalse(finals[2]["provisional"])
        self.assertEqual(finals[2]["ja"], "今日は天気がいいので駅まで歩いたりカフェに寄りました。")
        self.assertEqual(finals[2]["zh"], "LLM:今日は天気がいいので駅まで歩いたりカフェに寄りました。")

    async def test_premerge_lookahead_merges_three_queued_clauses(self) -> None:
        import server

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            def __init__(self) -> None:
                self.generation = 0
                self.calls = 0

            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                self.generation += 1
                self.calls += 1
                return [
                    server.SegmentOutput(
                        audio=np.ones(16000, dtype=np.float32) * 0.1,
                        elapsed_sec=float(self.calls * 1.5),
                        generation=self.generation,
                        duration_sec=1.0,
                    )
                ], None

            def flush(self):
                return None

        asr_outputs = [
            "おはようございます。",
            "今日は天気がいいので",
            "駅まで歩いたり",
            "カフェに寄りました。",
        ]
        asr_idx = 0

        def _fake_transcribe(_audio, initial_prompt=None):
            nonlocal asr_idx
            val = asr_outputs[asr_idx]
            asr_idx += 1
            return val

        mt_calls: list[str] = []
        first_started = asyncio.Event()
        release_first = asyncio.Event()

        async def _fake_translate(text, *_args, **_kwargs):
            mt_calls.append(text)
            if len(mt_calls) == 1:
                first_started.set()
                await release_first.wait()
            return f"ZH:{text}", None

        server.model_state = "ready"
        server.llm_state = "ready"
        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"

        ws = _FakeWS()
        with (
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "transcribe_ja", side_effect=_fake_transcribe),
            patch.object(server, "translate_ja_to_zh_tw", side_effect=_fake_translate),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "config", "engine": "local", "clause_refinement": True}),
                }
            )
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.wait_for(first_started.wait(), timeout=2.0)

            for _ in range(3):
                await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.05)
            release_first.set()
            await asyncio.sleep(0.08)

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)

        self.assertEqual(len(mt_calls), 2)
        self.assertEqual(mt_calls[1], "今日は天気がいいので駅まで歩いたりカフェに寄りました。")

    async def test_max_merges_per_row_four_and_five_clause_merge(self) -> None:
        import server

        self.assertEqual(server.MAX_MERGES_PER_ROW, 4)

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            def __init__(self) -> None:
                self.generation = 0
                self.segments = [
                    (2.0, 1.0),
                    (3.5, 1.0),
                    (5.0, 1.0),
                    (6.5, 1.0),
                    (8.0, 1.0),
                ]
                self.idx = 0

            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                self.generation += 1
                el, dur = self.segments[self.idx]
                self.idx += 1
                return [
                    server.SegmentOutput(
                        audio=np.ones(int(dur * 16000), dtype=np.float32) * 0.1,
                        elapsed_sec=el,
                        generation=self.generation,
                        duration_sec=dur,
                    )
                ], None

            def flush(self):
                return None

        asr_outputs = [
            "今日は天気がいいので",
            "駅まで歩いたり",
            "友達と話しながら",
            "パン屋に寄って",
            "コーヒーを買いました。",
        ]
        asr_idx = 0

        def _fake_transcribe(_audio, initial_prompt=None):
            nonlocal asr_idx
            val = asr_outputs[asr_idx]
            asr_idx += 1
            return val

        async def _fake_local(text, recent_context, **_kw):
            return f"繁中:{len(text)}"

        server.model_state = "ready"
        server.llm_state = "ready"
        server.llm_model = object()
        server.llm_tokenizer = object()
        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"

        ws = _FakeWS()
        with (
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "transcribe_ja", side_effect=_fake_transcribe),
            patch.object(server, "_translate_local_streaming", side_effect=_fake_local),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "config", "engine": "local", "clause_refinement": True}),
                }
            )
            for _ in range(5):
                await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
                await asyncio.sleep(0.05)

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)

        finals = [m for m in ws.sent if m.get("type") == "final"]
        self.assertEqual(len(finals), 5)
        self.assertIsNone(finals[0]["replaces_id"])
        for i in range(1, 5):
            self.assertEqual(finals[i]["replaces_id"], finals[i - 1]["id"])
        self.assertTrue(all(finals[i]["provisional"] for i in range(4)))
        self.assertFalse(finals[4]["provisional"])
        expected_ja = "今日は天気がいいので駅まで歩いたり友達と話しながらパン屋に寄ってコーヒーを買いました。"
        self.assertEqual(finals[4]["ja"], expected_ja)
        self.assertEqual(finals[4]["zh"], f"繁中:{len(expected_ja)}")


class TestFrontendR1R3JSC(unittest.TestCase):
    def _extract_fn(self, html: str, name: str) -> str:
        m = re.search(rf"(    (?:async\s+)?function\s+{name}\s*\([^)]*\)\s*\{{.*?\n    \}})", html, re.DOTALL)
        self.assertIsNotNone(m, f"Could not extract {name} from static/index.html")
        return m.group(1)

    def _run_jsc_snippet(self, script_body: str) -> dict:
        self.assertTrue(JSC_PATH.exists(), f"jsc not found at {JSC_PATH}")
        tmp_js = Path("/tmp/jp_test.frontend_r1r3.js")
        try:
            tmp_js.write_text(script_body, encoding="utf-8")
            proc = subprocess.run(
                [str(JSC_PATH), str(tmp_js)],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            return json.loads(proc.stdout.strip())
        finally:
            _cleanup_jp_tmp(tmp_js)

    def test_v3_settings_migration_and_model_helpers(self) -> None:
        html = HTML_PATH.read_text(encoding="utf-8")
        fns = "\n".join(
            self._extract_fn(html, fn)
            for fn in ("shortAsrModelName", "shortLocalModelName", "clampNum", "syncSettingsUI", "loadSettings", "saveSettings")
        )
        script = f"""
        const LEGACY_SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v1";
        const PREV_SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v2";
        const SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v3";
        const ALLOWED_ENGINES = new Set(["local", "gemini"]);
        const DEFAULT_ASR_MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit";
        const ALLOWED_ASR_MODELS = new Set([
          "mlx-community/cohere-transcribe-2.0-8bit",
          "mlx-community/cohere-transcribe-2.0-nano-8bit",
          "mlx-community/whisper-large-v3-turbo",
        ]);
        const DEFAULT_LOCAL_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit";
        const ALLOWED_LOCAL_MODELS = new Set([
          "mlx-community/Qwen3-4B-Instruct-2507-4bit",
          "mlx-community/Qwen3.5-9B-4bit",
          "mlx-community/Qwen3-14B-4bit",
        ]);
        const ALLOWED_GEMINI_MODELS = new Set(["gemini-2.5-flash", "gemini-2.5-flash-lite"]);
        const DEFAULT_PAUSE_SEC = 0.50;
        const DEFAULT_MAX_CHUNK_SEC = 6.0;

        let asrBackend = "mlx";
        let hasSavedAsrModel = false;
        let store = {{
          [LEGACY_SETTINGS_STORAGE_KEY]: JSON.stringify({{
            engine: "gemini",
            local_model: "mlx-community/deprecated-model-4bit",
            asr_model: "mlx-community/cohere-transcribe-2.0-8bit",
            gemini_model: "gemini-2.5-flash-lite",
            pause_sec: 0.90,
            max_chunk_sec: 8.5,
            clause_refinement: false
          }})
        }};
        const localStorage = {{
          getItem(k) {{ return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null; }},
          setItem(k, v) {{ store[k] = String(v); }}
        }};

        const asrModelField = {{ style: {{ display: "flex" }} }};
        const asrModelSelect = {{ value: DEFAULT_ASR_MODEL }};
        const engineSelect = {{ value: "local" }};
        const localModelSelect = {{ value: DEFAULT_LOCAL_MODEL }};
        const geminiModelSelect = {{ value: "gemini-2.5-flash" }};
        const localModelField = {{ style: {{ display: "flex" }} }};
        const geminiModelField = {{ style: {{ display: "none" }} }};
        const geminiKeyField = {{ style: {{ display: "none" }} }};
        const pauseSlider = {{ value: "0.50" }};
        const pauseVal = {{ textContent: "" }};
        const maxChunkSlider = {{ value: "6.0" }};
        const maxChunkVal = {{ textContent: "" }};
        const clauseRefinementCheck = {{ checked: true }};

        {fns}

        // 1) v1 -> v3 migration
        loadSettings();
        const migratedV1 = JSON.parse(store[SETTINGS_STORAGE_KEY]);

        // 2) v2 -> v3 migration (preserves pause_sec/max_chunk_sec, adopts Cohere Nano + Qwen3-4B, coerces legacy "free" -> "local")
        store = {{
          [PREV_SETTINGS_STORAGE_KEY]: JSON.stringify({{
            engine: "free",
            asr_model: "mlx-community/cohere-transcribe-2.0-8bit",
            local_model: "mlx-community/Qwen3.5-9B-4bit",
            gemini_model: "gemini-2.5-flash-lite",
            pause_sec: 0.80,
            max_chunk_sec: 7.5,
            clause_refinement: false
          }})
        }};
        engineSelect.value = "gemini";
        geminiModelSelect.value = "gemini-2.5-flash";
        clauseRefinementCheck.checked = true;
        loadSettings();
        const migratedV2 = JSON.parse(store[SETTINGS_STORAGE_KEY]);

        // 3) v3 persistence when user switches ASR/LLM models
        asrModelSelect.value = "mlx-community/cohere-transcribe-2.0-8bit";
        localModelSelect.value = "mlx-community/Qwen3.5-9B-4bit";
        saveSettings();
        asrModelSelect.value = DEFAULT_ASR_MODEL;
        localModelSelect.value = DEFAULT_LOCAL_MODEL;
        loadSettings();
        const persisted2b = asrModelSelect.value;
        const persisted9b = localModelSelect.value;

        print(JSON.stringify({{
          migratedV1,
          migratedV2,
          persisted2b,
          persisted9b,
          short4b: shortLocalModelName("mlx-community/Qwen3-4B-Instruct-2507-4bit"),
          short9b: shortLocalModelName("mlx-community/Qwen3.5-9B-4bit"),
          short14b: shortLocalModelName("mlx-community/Qwen3-14B-4bit"),
          shortUnknown: shortLocalModelName("mlx-community/deprecated-model-4bit"),
          pauseSlider: pauseSlider.value,
          maxChunkSlider: maxChunkSlider.value
        }}));
        """
        res = self._run_jsc_snippet(script)
        self.assertIn("const DEFAULT_PAUSE_SEC = 0.50;", html)
        self.assertIn("const DEFAULT_MAX_CHUNK_SEC = 6.0;", html)
        self.assertEqual(res["short4b"], "Qwen3-4B")
        self.assertEqual(res["short9b"], "Qwen3.5-9B")
        self.assertEqual(res["short14b"], "Qwen3-14B")
        self.assertEqual(res["shortUnknown"], "Local LLM")
        self.assertEqual(res["persisted2b"], "mlx-community/cohere-transcribe-2.0-8bit")
        self.assertEqual(res["persisted9b"], "mlx-community/Qwen3.5-9B-4bit")

        mig1 = res["migratedV1"]
        self.assertEqual(mig1["engine"], "gemini")
        self.assertEqual(mig1["asr_model"], "mlx-community/cohere-transcribe-2.0-nano-8bit")
        self.assertEqual(mig1["local_model"], "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        self.assertEqual(mig1["gemini_model"], "gemini-2.5-flash-lite")
        self.assertFalse(mig1["clause_refinement"])
        self.assertNotIn("fast_interim", mig1)
        self.assertNotIn("pure_local", mig1)
        self.assertAlmostEqual(mig1["pause_sec"], 0.50, places=2)
        self.assertAlmostEqual(mig1["max_chunk_sec"], 6.0, places=1)

        mig2 = res["migratedV2"]
        self.assertEqual(mig2["engine"], "local")
        self.assertEqual(mig2["asr_model"], "mlx-community/cohere-transcribe-2.0-nano-8bit")
        self.assertEqual(mig2["local_model"], "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        self.assertEqual(mig2["gemini_model"], "gemini-2.5-flash-lite")
        self.assertFalse(mig2["clause_refinement"])
        self.assertAlmostEqual(mig2["pause_sec"], 0.80, places=2)
        self.assertAlmostEqual(mig2["max_chunk_sec"], 7.5, places=1)

    def test_status_and_asr_ane_telemetry_js(self) -> None:
        html = HTML_PATH.read_text(encoding="utf-8")
        fns = "\n".join(
            self._extract_fn(html, fn)
            for fn in (
                "shortLocalModelName",
                "syncSettingsUI",
                "asrTelemetryPrefix",
                "updateTelemetryUI",
                "updateStatusUI",
            )
        )
        script = f"""
        const DEFAULT_LOCAL_MODEL = "mlx-community/Qwen3.5-9B-4bit";
        let modelState = "ready";
        let llmState = "ready";
        let activeLlmModel = DEFAULT_LOCAL_MODEL;
        let isCapturing = false;
        let asrBackend = "whisperkit";
        let lastAsrMs = null;
        let lastMtMs = null;

        const engineSelect = {{ value: "local" }};
        const localModelSelect = {{ value: DEFAULT_LOCAL_MODEL }};
        const localModelField = {{ style: {{ display: "flex" }} }};
        const geminiModelField = {{ style: {{ display: "none" }} }};
        const geminiKeyField = {{ style: {{ display: "none" }} }};
        const pauseSlider = {{ value: "0.50" }};
        const pauseVal = {{ textContent: "" }};
        const maxChunkSlider = {{ value: "6.0" }};
        const maxChunkVal = {{ textContent: "" }};
        const statusClasses = new Set();
        const statusPill = {{
          classList: {{
            remove(...cs) {{ cs.forEach(c => statusClasses.delete(c)); }},
            add(c) {{ statusClasses.add(c); }}
          }}
        }};
        const statusText = {{ textContent: "" }};
        const telemetryPill = {{ textContent: "", title: "" }};

        {fns}

        syncSettingsUI();
        updateStatusUI();
        const readyStatus = statusText.textContent;
        llmState = "unloaded";
        updateStatusUI();
        const unloadedStatus = statusText.textContent;
        isCapturing = true;
        llmState = "loading";
        updateStatusUI();
        const listeningLoadingStatus = statusText.textContent;
        llmState = "ready";
        updateStatusUI();
        const listeningReadyStatus = statusText.textContent;

        updateTelemetryUI(42, 120);
        const aneTelemetry = telemetryPill.textContent;
        const aneTitle = telemetryPill.title;
        asrBackend = "mlx";
        updateTelemetryUI(55, 90);
        const mlxTelemetry = telemetryPill.textContent;

        print(JSON.stringify({{
          readyStatus,
          unloadedStatus,
          listeningLoadingStatus,
          listeningReadyStatus,
          aneTelemetry,
          aneTitle,
          mlxTelemetry
        }}));
        """
        res = self._run_jsc_snippet(script)
        self.assertEqual(res["readyStatus"], "Ready (Qwen3.5-9B)")
        self.assertEqual(res["unloadedStatus"], "Ready (LLM unloaded)")
        self.assertEqual(res["listeningLoadingStatus"], "Listening (Loading Qwen3.5-9B...)")
        self.assertEqual(res["listeningReadyStatus"], "Listening (Qwen3.5-9B)")
        self.assertEqual(res["aneTelemetry"], "ASR(ANE) 42ms · MT 120ms")
        self.assertIn("ANE", res["aneTitle"])
        self.assertEqual(res["mlxTelemetry"], "ASR 55ms · MT 90ms")

    def test_clear_stop_reset_status_and_epoch_filtering_js(self) -> None:
        html = HTML_PATH.read_text(encoding="utf-8")
        fns = "\n".join(
            self._extract_fn(html, fn)
            for fn in (
                "shortLocalModelName",
                "shouldAcceptTranscriptMessage",
                "updateStatusUI",
                "resetTelemetryUI",
                "clearTranscriptUI",
                "stopCapture",
                "resetSession",
            )
        )
        script = f"""
        const WebSocket = {{ OPEN: 1 }};
        const DEFAULT_LOCAL_MODEL = "mlx-community/Qwen3.5-9B-4bit";
        const WORKLET_CODE = "";
        let wsSessionId = 1;
        let clientEpoch = 0;
        let pendingAckEpoch = 0;
        let activeServerSessionGen = null;
        let modelState = "ready";
        let llmState = "unloaded";
        let activeLlmModel = DEFAULT_LOCAL_MODEL;
        let isCapturing = true;
        let entries = [{{ id: 1, key: "1:1", ja: "old", zh: "舊" }}];
        const rowById = new Map([["1:1", {{}}]]);
        const streamingIds = new Set(["1:1"]);
        let lastAsrMs = 100;
        let lastMtMs = 200;
        let removedRows = 0;
        let interimCleared = 0;
        let tracksStopped = 0;
        let audioCtxClosed = 0;

        const sentWs = [];
        const fetchCalls = [];
        const ws = {{ readyState: 1, send(s) {{ sentWs.push(JSON.parse(s)); }} }};
        const statusClasses = new Set();
        const statusPill = {{
          classList: {{
            remove(...cs) {{ cs.forEach(c => statusClasses.delete(c)); }},
            add(c) {{ statusClasses.add(c); }}
          }}
        }};
        const statusText = {{ textContent: "" }};
        const engineSelect = {{ value: "local" }};
        const localModelSelect = {{ value: DEFAULT_LOCAL_MODEL }};
        const telemetryPill = {{ textContent: "" }};
        const emptyState = {{ style: {{ display: "none" }} }};
        const meterFill = {{ style: {{ width: "50%" }} }};
        const btnTab = {{ disabled: true }};
        const btnMic = {{ disabled: true }};
        const btnStop = {{ disabled: false }};
        const transcriptWrap = {{
          querySelectorAll() {{ return [{{ remove() {{ removedRows += 1; }} }}]; }}
        }};
        let workletNode = {{ disconnect() {{}} }};
        let scriptNode = null;
        let sourceNode = {{ disconnect() {{}} }};
        let audioCtx = {{ close() {{ audioCtxClosed += 1; return Promise.resolve(); }} }};
        let displayStream = {{ getTracks() {{ return [{{ stop() {{ tracksStopped += 1; }} }}]; }} }};

        function clearInterim() {{ interimCleared += 1; }}
        function showBanner() {{}}
        function renderPip() {{}}
        function fetch(url, opts) {{ fetchCalls.push({{ url, opts }}); return Promise.resolve({{}}); }}

        {fns}

        // Check unloaded status UI when not capturing
        isCapturing = false;
        updateStatusUI();
        const unloadedStatus = statusText.textContent;

        // Re-arm capture and test stopCapture -> sends stop + increments wsSessionId + sets pendingAckEpoch
        isCapturing = true;
        Promise.resolve().then(async () => {{
          await stopCapture();
          const afterStopAcceptStale = shouldAcceptTranscriptMessage({{ type: "final", session_gen: 1 }});
          // Simulate ack arrival
          pendingAckEpoch = 0;
          activeServerSessionGen = 2;
          const afterAckRejectOldGen = shouldAcceptTranscriptMessage({{ type: "final", session_gen: 1 }});
          const afterAckAcceptNewGen = shouldAcceptTranscriptMessage({{ type: "final", session_gen: 2 }});

          // Test resetSession while capturing: must NOT double-send "stop", only "reset"
          isCapturing = true;
          displayStream = {{ getTracks() {{ return [{{ stop() {{ tracksStopped += 1; }} }}]; }} }};
          audioCtx = {{ close() {{ audioCtxClosed += 1; return Promise.resolve(); }} }};
          entries = [{{ id: 2, key: "2:2", ja: "x", zh: "y" }}];
          await resetSession();

          print(JSON.stringify({{
            unloadedStatus,
            sentWs,
            afterStopAcceptStale,
            afterAckRejectOldGen,
            afterAckAcceptNewGen,
            entriesLen: entries.length,
            rowMapSize: rowById.size,
            streamingSize: streamingIds.size,
            telemetry: telemetryPill.textContent,
            emptyDisplay: emptyState.style.display,
            removedRows,
            tracksStopped,
            audioCtxClosed,
            wsSessionId,
            fetchCalls
          }}));
        }});
        """
        res = self._run_jsc_snippet(script)
        self.assertEqual(res["unloadedStatus"], "Ready (LLM unloaded)")
        self.assertEqual([m["type"] for m in res["sentWs"]], ["stop", "reset"])
        self.assertFalse(res["afterStopAcceptStale"])
        self.assertFalse(res["afterAckRejectOldGen"])
        self.assertTrue(res["afterAckAcceptNewGen"])
        self.assertEqual(res["entriesLen"], 0)
        self.assertEqual(res["rowMapSize"], 0)
        self.assertEqual(res["streamingSize"], 0)
        self.assertEqual(res["telemetry"], "ASR — · MT —")
        self.assertEqual(res["emptyDisplay"], "block")
        self.assertEqual(res["removedRows"], 1)
        self.assertEqual(res["tracksStopped"], 2)
        self.assertEqual(res["audioCtxClosed"], 2)
        self.assertGreaterEqual(res["wsSessionId"], 4)
        self.assertEqual(res["fetchCalls"], [])

    def test_stop_capture_clears_handlers_and_blocks_post_stop_pcm_race_js(self) -> None:
        html = HTML_PATH.read_text(encoding="utf-8")
        fns = "\n".join(
            self._extract_fn(html, fn)
            for fn in (
                "shortLocalModelName",
                "updateStatusUI",
                "createFallbackDownsampler",
                "startAudioPipeline",
                "stopCapture",
            )
        )
        script = f"""
        const WebSocket = {{ OPEN: 1 }};
        const DEFAULT_LOCAL_MODEL = "mlx-community/Qwen3.5-9B-4bit";
        const WORKLET_CODE = "";
        let wsSessionId = 1;
        let clientEpoch = 0;
        let pendingAckEpoch = 0;
        let modelState = "ready";
        let llmState = "ready";
        let activeLlmModel = DEFAULT_LOCAL_MODEL;
        let isCapturing = false;

        let workletNode = null;
        let scriptNode = null;
        let sourceNode = null;
        let audioCtx = null;
        let displayStream = null;

        const engineSelect = {{ value: "local" }};
        const localModelSelect = {{ value: DEFAULT_LOCAL_MODEL }};
        const statusClasses = new Set();
        const statusPill = {{
          classList: {{
            remove(...cs) {{ cs.forEach(c => statusClasses.delete(c)); }},
            add(c) {{ statusClasses.add(c); }}
          }}
        }};
        const statusText = {{ textContent: "" }};
        const meterFill = {{ style: {{ width: "0%" }} }};
        const btnTab = {{ disabled: false }};
        const btnMic = {{ disabled: false }};
        const btnStop = {{ disabled: true }};

        function showBanner() {{}}
        function clearInterim() {{}}

        const events = [];
        const ws = {{
          readyState: 1,
          send(payload) {{
            if (typeof payload === "string") {{
              events.push({{ kind: "text", data: JSON.parse(payload) }});
            }} else {{
              events.push({{ kind: "binary", byteLength: payload.byteLength }});
            }}
          }}
        }};

        class MediaStream {{
          constructor(tracks) {{ this.tracks = tracks; }}
          getAudioTracks() {{ return this.tracks; }}
          getTracks() {{ return this.tracks; }}
        }}
        class Blob {{ constructor(parts, opts) {{ this.parts = parts; this.opts = opts; }} }}
        const URL = {{
          createObjectURL() {{ return "blob:mock"; }},
          revokeObjectURL() {{}}
        }};

        let useWorklet = true;
        let resolveClose = null;
        let lastCreatedWorklet = null;
        let lastCreatedScript = null;

        class AudioWorkletNode {{
          constructor(_ctx, _name) {{
            this._onmessage = null;
            this.port = {{
              get onmessage() {{ return this._parent._onmessage; }},
              set onmessage(fn) {{
                if (fn === null) events.push({{ kind: "clear_worklet_onmessage" }});
                this._parent._onmessage = fn;
              }},
              _parent: this
            }};
            lastCreatedWorklet = this;
          }}
          connect() {{}}
          disconnect() {{ events.push({{ kind: "disconnect_worklet" }}); }}
        }}

        class AudioContext {{
          constructor() {{
            this.sampleRate = 16000;
            this.state = "running";
            this.destination = {{}};
            this.audioWorklet = useWorklet ? {{ addModule() {{ return Promise.resolve(); }} }} : null;
          }}
          resume() {{ return Promise.resolve(); }}
          createMediaStreamSource() {{
            return {{
              connect() {{}},
              disconnect() {{ events.push({{ kind: "disconnect_source" }}); }}
            }};
          }}
          createGain() {{
            return {{ gain: {{ value: 1 }}, connect() {{}} }};
          }}
          createScriptProcessor() {{
            const node = {{
              _onaudioprocess: null,
              get onaudioprocess() {{ return this._onaudioprocess; }},
              set onaudioprocess(fn) {{
                if (fn === null) events.push({{ kind: "clear_script_onaudioprocess" }});
                this._onaudioprocess = fn;
              }},
              connect() {{}},
              disconnect() {{ events.push({{ kind: "disconnect_script" }}); }}
            }};
            lastCreatedScript = node;
            return node;
          }}
          close() {{
            events.push({{ kind: "audioCtx_close_called" }});
            return new Promise((resolve) => {{ resolveClose = resolve; }});
          }}
        }}

        {fns}

        const originalCreateFallback = createFallbackDownsampler;
        let capturedHandleChunk = null;
        createFallbackDownsampler = function(sampleRate, onChunk) {{
          capturedHandleChunk = onChunk;
          return originalCreateFallback(sampleRate, onChunk);
        }};

        Promise.resolve().then(async () => {{
          // 1) AudioWorklet path: queued post-stop message + re-entrant stopCapture during pending close()
          useWorklet = true;
          const stream1 = new MediaStream([{{ stop() {{ events.push({{ kind: "track_stop_1" }}); }} }}]);
          await startAudioPipeline(stream1);
          const queuedWorkletMsg = lastCreatedWorklet.port.onmessage;
          const pStop1 = stopCapture();
          const pStop2 = stopCapture();
          // Simulate queued post-stop AudioWorklet invocation while close() is pending
          queuedWorkletMsg({{ data: {{ pcm: new ArrayBuffer(2048), rms: 0.2 }} }});
          const workletNullOnStop = lastCreatedWorklet.port.onmessage === null;
          resolveClose();
          await Promise.all([pStop1, pStop2]);

          const workletEvents = events.splice(0, events.length);

          // 2) ScriptProcessor fallback path: queued post-stop onaudioprocess + direct handleChunk + re-entrant stopCapture
          useWorklet = false;
          const stream2 = new MediaStream([{{ stop() {{ events.push({{ kind: "track_stop_2" }}); }} }}]);
          await startAudioPipeline(stream2);
          const queuedScriptProcess = lastCreatedScript.onaudioprocess;
          const pScript1 = stopCapture();
          const pScript2 = stopCapture();
          queuedScriptProcess({{
            inputBuffer: {{
              numberOfChannels: 1,
              length: 4096,
              getChannelData() {{ return new Float32Array(4096).fill(0.1); }}
            }}
          }});
          if (capturedHandleChunk) {{
            capturedHandleChunk(new ArrayBuffer(2048), 0.25);
          }}
          const scriptNullOnStop = lastCreatedScript.onaudioprocess === null;
          resolveClose();
          await Promise.all([pScript1, pScript2]);

          const scriptEvents = events.splice(0, events.length);

          print(JSON.stringify({{
            workletNullOnStop,
            scriptNullOnStop,
            workletEvents,
            scriptEvents
          }}));
        }}).catch((err) => {{
          print(JSON.stringify({{ jsError: String(err), stack: err && err.stack ? String(err.stack) : "" }}));
        }});
        """
        res = self._run_jsc_snippet(script)
        self.assertNotIn("jsError", res)
        self.assertTrue(res["workletNullOnStop"])
        self.assertTrue(res["scriptNullOnStop"])

        w_events = res["workletEvents"]
        w_kinds = [e["kind"] for e in w_events]
        self.assertEqual([e for e in w_events if e["kind"] == "binary"], [])
        w_stops = [e for e in w_events if e["kind"] == "text" and e["data"].get("type") == "stop"]
        self.assertEqual(len(w_stops), 1)
        self.assertLess(w_kinds.index("clear_worklet_onmessage"), w_kinds.index("text"))
        self.assertLess(w_kinds.index("disconnect_worklet"), w_kinds.index("text"))

        s_events = res["scriptEvents"]
        s_kinds = [e["kind"] for e in s_events]
        self.assertEqual([e for e in s_events if e["kind"] == "binary"], [])
        s_stops = [e for e in s_events if e["kind"] == "text" and e["data"].get("type") == "stop"]
        self.assertEqual(len(s_stops), 1)
        self.assertLess(s_kinds.index("clear_script_onaudioprocess"), s_kinds.index("text"))
        self.assertLess(s_kinds.index("disconnect_script"), s_kinds.index("text"))

    def test_asr_model_selector_ui_and_v3_persistence_js(self) -> None:
        html = HTML_PATH.read_text(encoding="utf-8")
        self.assertIn('id="asrModelField"', html)
        self.assertIn('id="asrModelSelect"', html)
        self.assertIn('const DEFAULT_ASR_MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit";', html)
        for model_id in (
            "mlx-community/cohere-transcribe-2.0-nano-8bit",
            "mlx-community/cohere-transcribe-2.0-8bit",
            "mlx-community/whisper-large-v3-turbo",
        ):
            with self.subTest(asr_model_id=model_id):
                self.assertIn(f'value="{model_id}"', html)

        fns = "\n".join(
            self._extract_fn(html, fn)
            for fn in ("shortAsrModelName", "shortLocalModelName", "clampNum", "syncSettingsUI", "loadSettings", "saveSettings")
        )
        script = f"""
        const LEGACY_SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v1";
        const PREV_SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v2";
        const SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v3";
        const ALLOWED_ENGINES = new Set(["local", "gemini"]);
        const DEFAULT_ASR_MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit";
        const ALLOWED_ASR_MODELS = new Set([
          "mlx-community/cohere-transcribe-2.0-8bit",
          "mlx-community/cohere-transcribe-2.0-nano-8bit",
          "mlx-community/whisper-large-v3-turbo",
        ]);
        const DEFAULT_LOCAL_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit";
        const ALLOWED_LOCAL_MODELS = new Set([
          "mlx-community/Qwen3-4B-Instruct-2507-4bit",
          "mlx-community/Qwen3.5-9B-4bit",
          "mlx-community/Qwen3-14B-4bit",
        ]);
        const ALLOWED_GEMINI_MODELS = new Set(["gemini-2.5-flash", "gemini-2.5-flash-lite"]);
        const DEFAULT_PAUSE_SEC = 0.50;
        const DEFAULT_MAX_CHUNK_SEC = 6.0;

        let asrBackend = "mlx";
        let hasSavedAsrModel = false;
        const store = {{}};
        const localStorage = {{
          getItem(k) {{ return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null; }},
          setItem(k, v) {{ store[k] = String(v); }}
        }};

        const asrModelField = {{ style: {{ display: "flex" }} }};
        const asrModelSelect = {{ value: DEFAULT_ASR_MODEL }};
        const engineSelect = {{ value: "local" }};
        const localModelSelect = {{ value: DEFAULT_LOCAL_MODEL }};
        const geminiModelSelect = {{ value: "gemini-2.5-flash" }};
        const localModelField = {{ style: {{ display: "flex" }} }};
        const geminiModelField = {{ style: {{ display: "none" }} }};
        const geminiKeyField = {{ style: {{ display: "none" }} }};
        const pauseSlider = {{ value: "0.50" }};
        const pauseVal = {{ textContent: "" }};
        const maxChunkSlider = {{ value: "6.0" }};
        const maxChunkVal = {{ textContent: "" }};
        const clauseRefinementCheck = {{ checked: true }};

        {fns}

        // 1) No saved settings -> defaults to Cohere Nano + Qwen3-4B and hasSavedAsrModel=false
        loadSettings();
        const initialAsrValue = asrModelSelect.value;
        const initialLocalValue = localModelSelect.value;
        const initialHasSaved = hasSavedAsrModel;
        const mlxDisplay = asrModelField.style.display;

        // 2) WhisperKit hides #asrModelField
        asrBackend = "whisperkit";
        syncSettingsUI();
        const wkDisplay = asrModelField.style.display;
        asrBackend = "mlx";
        syncSettingsUI();

        // 3) Save Cohere 2B + Qwen3.5-9B -> reload restores them and sets hasSavedAsrModel=true
        asrModelSelect.value = "mlx-community/cohere-transcribe-2.0-8bit";
        localModelSelect.value = "mlx-community/Qwen3.5-9B-4bit";
        saveSettings();
        const savedPayload = JSON.parse(store[SETTINGS_STORAGE_KEY]);
        asrModelSelect.value = DEFAULT_ASR_MODEL;
        localModelSelect.value = DEFAULT_LOCAL_MODEL;
        loadSettings();
        const reloaded2b = asrModelSelect.value;
        const reloaded9b = localModelSelect.value;
        const reloadedHasSaved = hasSavedAsrModel;

        // 4) Invalid stored asr_model falls back to DEFAULT_ASR_MODEL (Cohere Nano) with hasSavedAsrModel=false
        store[SETTINGS_STORAGE_KEY] = JSON.stringify({{ asr_model: "invalid/asr-model" }});
        loadSettings();
        const invalidFallback = asrModelSelect.value;
        const invalidHasSaved = hasSavedAsrModel;

        print(JSON.stringify({{
          short2b: shortAsrModelName("mlx-community/cohere-transcribe-2.0-8bit"),
          shortNano: shortAsrModelName("mlx-community/cohere-transcribe-2.0-nano-8bit"),
          shortWhisper: shortAsrModelName("mlx-community/whisper-large-v3-turbo"),
          shortUnknown: shortAsrModelName("unknown/model"),
          initialAsrValue,
          initialLocalValue,
          initialHasSaved,
          mlxDisplay,
          wkDisplay,
          savedAsrModel: savedPayload.asr_model,
          reloaded2b,
          reloaded9b,
          reloadedHasSaved,
          invalidFallback,
          invalidHasSaved
        }}));
        """
        res = self._run_jsc_snippet(script)
        self.assertEqual(res["short2b"], "Cohere 2B")
        self.assertEqual(res["shortNano"], "Cohere Nano")
        self.assertEqual(res["shortWhisper"], "Whisper v3 Turbo")
        self.assertEqual(res["shortUnknown"], "ASR")
        self.assertEqual(res["initialAsrValue"], "mlx-community/cohere-transcribe-2.0-nano-8bit")
        self.assertEqual(res["initialLocalValue"], "mlx-community/Qwen3-4B-Instruct-2507-4bit")
        self.assertFalse(res["initialHasSaved"])
        self.assertEqual(res["mlxDisplay"], "flex")
        self.assertEqual(res["wkDisplay"], "none")
        self.assertEqual(res["savedAsrModel"], "mlx-community/cohere-transcribe-2.0-8bit")
        self.assertEqual(res["reloaded2b"], "mlx-community/cohere-transcribe-2.0-8bit")
        self.assertEqual(res["reloaded9b"], "mlx-community/Qwen3.5-9B-4bit")
        self.assertTrue(res["reloadedHasSaved"])
        self.assertEqual(res["invalidFallback"], "mlx-community/cohere-transcribe-2.0-nano-8bit")
        self.assertFalse(res["invalidHasSaved"])

    def test_asr_model_ws_onopen_and_status_sync_js(self) -> None:
        html = HTML_PATH.read_text(encoding="utf-8")
        fns = "\n".join(
            self._extract_fn(html, fn)
            for fn in (
                "shortAsrModelName",
                "shortLocalModelName",
                "clampNum",
                "syncSettingsUI",
                "loadSettings",
                "saveSettings",
                "asrTelemetryPrefix",
                "updateTelemetryUI",
                "resetTelemetryUI",
                "updateStatusUI",
                "sendConfig",
                "connectWebSocket",
                "onSettingChanged",
            )
        )
        script = f"""
        const LEGACY_SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v1";
        const PREV_SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v2";
        const SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v3";
        const ALLOWED_ENGINES = new Set(["local", "gemini"]);
        const DEFAULT_ASR_MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit";
        const ALLOWED_ASR_MODELS = new Set([
          "mlx-community/cohere-transcribe-2.0-8bit",
          "mlx-community/cohere-transcribe-2.0-nano-8bit",
          "mlx-community/whisper-large-v3-turbo",
        ]);
        const DEFAULT_LOCAL_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit";
        const ALLOWED_LOCAL_MODELS = new Set([
          "mlx-community/Qwen3-4B-Instruct-2507-4bit",
          "mlx-community/Qwen3.5-9B-4bit",
          "mlx-community/Qwen3-14B-4bit",
        ]);
        const ALLOWED_GEMINI_MODELS = new Set(["gemini-2.5-flash", "gemini-2.5-flash-lite"]);
        const DEFAULT_PAUSE_SEC = 0.50;
        const DEFAULT_MAX_CHUNK_SEC = 6.0;

        const location = {{ protocol: "http:", host: "127.0.0.1:8765" }};
        const sentPayloads = [];
        let saveCount = 0;
        const store = {{}};
        const localStorage = {{
          getItem(k) {{ return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null; }},
          setItem(k, v) {{ saveCount += 1; store[k] = String(v); }}
        }};
        function setTimeout() {{}}
        function showBanner() {{}}

        let latestWs = null;
        class WebSocket {{
          constructor(url) {{
            this.url = url;
            this.readyState = WebSocket.OPEN;
            this.binaryType = "";
            this.onopen = null;
            this.onmessage = null;
            this.onclose = null;
            latestWs = this;
          }}
          send(s) {{ sentPayloads.push(JSON.parse(s)); }}
        }}
        WebSocket.OPEN = 1;

        let ws = null;
        let wsSessionId = 0;
        let clientEpoch = 0;
        let pendingAckEpoch = 0;
        let activeServerSessionGen = null;
        let modelState = "loading";
        let llmState = "loading";
        let activeLlmModel = DEFAULT_LOCAL_MODEL;
        let vadBackend = "silero";
        let asrBackend = "mlx";
        let asrModel = DEFAULT_ASR_MODEL;
        let hasSavedAsrModel = false;
        let hasReceivedInitialStatus = false;
        let lastServerAsrModel = null;
        let pendingAsrModelSwitch = null;
        let isCapturing = false;
        let lastAsrMs = null;
        let lastMtMs = null;
        const streamingIds = new Set();
        const rowById = new Map();

        const asrModelField = {{ style: {{ display: "flex" }} }};
        const asrModelSelect = {{ value: DEFAULT_ASR_MODEL }};
        const engineSelect = {{ value: "local" }};
        const localModelSelect = {{ value: DEFAULT_LOCAL_MODEL }};
        const geminiModelSelect = {{ value: "gemini-2.5-flash" }};
        const geminiKeyInput = {{ value: "" }};
        const localModelField = {{ style: {{ display: "flex" }} }};
        const geminiModelField = {{ style: {{ display: "none" }} }};
        const geminiKeyField = {{ style: {{ display: "none" }} }};
        const pauseSlider = {{ value: "0.50" }};
        const pauseVal = {{ textContent: "" }};
        const maxChunkSlider = {{ value: "6.0" }};
        const maxChunkVal = {{ textContent: "" }};
        const clauseRefinementCheck = {{ checked: true }};
        const statusClasses = new Set();
        const statusPill = {{
          classList: {{
            remove(...cs) {{ cs.forEach(c => statusClasses.delete(c)); }},
            add(c) {{ statusClasses.add(c); }}
          }}
        }};
        const statusText = {{ textContent: "" }};
        const telemetryPill = {{ textContent: "", title: "" }};

        {fns}

        // Scenario 1: Fresh browser without saved asr_model -> ws.onopen omits asr_model, adopts server ASR_MODEL
        loadSettings();
        connectWebSocket();
        latestWs.onopen();
        const freshOnOpenConfig = sentPayloads[sentPayloads.length - 1];
        const saveCountBeforeInitialStatus = saveCount;
        latestWs.onmessage({{
          data: JSON.stringify({{
            type: "status",
            state: "ready",
            asr_backend: "mlx",
            asr_model: "mlx-community/cohere-transcribe-2.0-8bit",
            llm_state: "loading",
            llm_model: DEFAULT_LOCAL_MODEL,
            vad_backend: "silero"
          }})
        }});
        const adoptedDropdownAfterInitialStatus = asrModelSelect.value;
        const saveCountAfterInitialStatus = saveCount;

        // Scenario 2: User selects Whisper Turbo -> pendingAsrModelSwitch guards against unrelated llm_state status
        asrModelSelect.value = "mlx-community/whisper-large-v3-turbo";
        onSettingChanged({{ target: asrModelSelect }});
        const userChangeConfig = sentPayloads[sentPayloads.length - 1];
        latestWs.onmessage({{
          data: JSON.stringify({{
            type: "status",
            state: "ready",
            asr_backend: "mlx",
            asr_model: "mlx-community/cohere-transcribe-2.0-8bit",
            llm_state: "ready",
            llm_model: DEFAULT_LOCAL_MODEL
          }})
        }});
        const dropdownDuringPendingSwitch = asrModelSelect.value;

        // Server confirms switch to Whisper Turbo
        latestWs.onmessage({{
          data: JSON.stringify({{
            type: "status",
            state: "ready",
            asr_backend: "mlx",
            asr_model: "mlx-community/whisper-large-v3-turbo",
            llm_state: "ready",
            llm_model: DEFAULT_LOCAL_MODEL
          }})
        }});
        const pendingAfterConfirm = pendingAsrModelSwitch;

        // Scenario 3: External/multi-tab switch when pendingAsrModelSwitch is null syncs dropdown
        latestWs.onmessage({{
          data: JSON.stringify({{
            type: "status",
            state: "ready",
            asr_backend: "mlx",
            asr_model: "mlx-community/cohere-transcribe-2.0-nano-8bit",
            llm_state: "ready",
            llm_model: DEFAULT_LOCAL_MODEL
          }})
        }});
        const externalSwitchDropdown = asrModelSelect.value;

        // Scenario 4: Reconnect when user has saved preference sends asr_model on ws.onopen
        asrModelSelect.value = "mlx-community/whisper-large-v3-turbo";
        saveSettings();
        loadSettings();
        connectWebSocket();
        latestWs.onopen();
        const savedReconnectConfig = sentPayloads[sentPayloads.length - 1];

        print(JSON.stringify({{
          freshOnOpenHasAsrModel: Object.prototype.hasOwnProperty.call(freshOnOpenConfig, "asr_model"),
          adoptedDropdownAfterInitialStatus,
          saveCountUnchangedOnAdopt: saveCountBeforeInitialStatus === saveCountAfterInitialStatus,
          userChangeAsrModel: userChangeConfig.asr_model,
          dropdownDuringPendingSwitch,
          pendingAfterConfirm,
          externalSwitchDropdown,
          savedReconnectAsrModel: savedReconnectConfig.asr_model
        }}));
        """
        res = self._run_jsc_snippet(script)
        self.assertFalse(res["freshOnOpenHasAsrModel"])
        self.assertEqual(res["adoptedDropdownAfterInitialStatus"], "mlx-community/cohere-transcribe-2.0-8bit")
        self.assertTrue(res["saveCountUnchangedOnAdopt"])
        self.assertEqual(res["userChangeAsrModel"], "mlx-community/whisper-large-v3-turbo")
        self.assertEqual(res["dropdownDuringPendingSwitch"], "mlx-community/whisper-large-v3-turbo")
        self.assertIsNone(res["pendingAfterConfirm"])
        self.assertEqual(res["externalSwitchDropdown"], "mlx-community/cohere-transcribe-2.0-nano-8bit")
        self.assertEqual(res["savedReconnectAsrModel"], "mlx-community/whisper-large-v3-turbo")

    def test_borderless_transparent_pip_and_native_overlay_bridge_js(self) -> None:
        html = HTML_PATH.read_text(encoding="utf-8")
        self.assertIn('id="btnPipLock"', html)
        self.assertIn('let pipOpacityMode = "clear";', html)
        self.assertIn("background: transparent;", html)
        self.assertIn("border: none;", html)
        self.assertIn("outline: none;", html)
        self.assertIn("body.clear {", html)

        lock_match = re.search(r"(^    if \(btnPipLock\) \{.*?\n    \})", html, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(lock_match, "Could not extract btnPipLock click handler from static/index.html")
        lock_snippet = lock_match.group(1)

        pip_doc_match = re.search(
            r"(    function\s+buildPipDocument\s*\([^)]*\)\s*\{.*?\n    \})(?=\n\n    function\s+renderPip)",
            html,
            re.DOTALL,
        )
        self.assertIsNotNone(pip_doc_match, "Could not extract buildPipDocument from static/index.html")

        fns = "\n".join(
            [
                *(
                    self._extract_fn(html, fn)
                    for fn in (
                        "clampNum",
                        "shortAsrModelName",
                        "shortLocalModelName",
                        "shouldAcceptTranscriptMessage",
                        "computePipLines",
                        "buildOverlayPayload",
                        "updatePipButtonUI",
                        "cleanupPip",
                        "closePip",
                    )
                ),
                pip_doc_match.group(1),
                *(
                    self._extract_fn(html, fn)
                    for fn in (
                        "renderPip",
                        "openBrowserPip",
                        "togglePip",
                        "closeAllPipOnUnload",
                        "connectWebSocket",
                    )
                ),
            ]
        )

        script = f"""
        const location = {{ protocol: "http:", host: "127.0.0.1:8765" }};
        const DEFAULT_ASR_MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit";
        const ALLOWED_ASR_MODELS = new Set([
          "mlx-community/cohere-transcribe-2.0-nano-8bit",
          "mlx-community/cohere-transcribe-2.0-8bit",
          "mlx-community/whisper-large-v3-turbo",
        ]);
        const DEFAULT_LOCAL_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit";
        const ALLOWED_LOCAL_MODELS = new Set([
          "mlx-community/Qwen3-4B-Instruct-2507-4bit",
          "mlx-community/Qwen3.5-9B-4bit",
          "mlx-community/Qwen3-14B-4bit",
        ]);

        function makeClassList(initial = []) {{
          const s = new Set(initial);
          return {{
            add(...cs) {{ cs.forEach(c => s.add(c)); }},
            remove(...cs) {{ cs.forEach(c => s.delete(c)); }},
            toggle(c, force) {{
              if (force === undefined) {{
                if (s.has(c)) {{ s.delete(c); return false; }}
                s.add(c); return true;
              }}
              if (force) s.add(c); else s.delete(c);
              return Boolean(force);
            }},
            contains(c) {{ return s.has(c); }},
            toArray() {{ return Array.from(s); }}
          }};
        }}

        function makeEl(id = "") {{
          return {{
            id,
            textContent: "",
            innerHTML: "",
            className: "",
            style: {{}},
            children: [],
            listeners: {{}},
            classList: makeClassList(),
            appendChild(child) {{ this.children.push(child); return child; }},
            addEventListener(ev, fn) {{ this.listeners[ev] = fn; }},
          }};
        }}

        function makePipWin() {{
          const elems = {{
            pipFontDown: makeEl("pipFontDown"),
            pipFontUp: makeEl("pipFontUp"),
            pipToggleJa: makeEl("pipToggleJa"),
            pipToggleOpacity: makeEl("pipToggleOpacity"),
            pipStage: makeEl("pipStage"),
            pipStageInner: makeEl("pipStageInner"),
          }};
          elems.pipStage.scrollTop = 0;
          elems.pipStage.scrollHeight = 120;
          const win = {{
            closed: false,
            listeners: {{}},
            writtenHtml: "",
            close() {{ this.closed = true; }},
            addEventListener(ev, fn) {{ this.listeners[ev] = fn; }},
            document: {{
              body: {{ classList: makeClassList(["clear"]) }},
              open() {{}},
              write(str) {{ win.writtenHtml += str; }},
              close() {{}},
              getElementById(id) {{ return elems[id] || null; }},
              createElement(_tag) {{ return makeEl(); }},
              elems,
            }},
          }};
          return win;
        }}

        const sentPayloads = [];
        let latestWs = null;
        class WebSocket {{
          constructor(url) {{
            this.url = url;
            this.readyState = WebSocket.OPEN;
            this.binaryType = "";
            this.onopen = null;
            this.onmessage = null;
            this.onclose = null;
            latestWs = this;
          }}
          send(s) {{ sentPayloads.push(JSON.parse(s)); }}
        }}
        WebSocket.OPEN = 1;

        let ws = null;
        let wsSessionId = 0;
        let clientEpoch = 0;
        let pendingAckEpoch = 0;
        let activeServerSessionGen = null;
        let modelState = "ready";
        let llmState = "ready";
        let activeLlmModel = DEFAULT_LOCAL_MODEL;
        let vadBackend = "silero";
        let asrBackend = "mlx";
        let asrModel = DEFAULT_ASR_MODEL;
        let hasSavedAsrModel = false;
        let hasReceivedInitialStatus = false;
        let lastServerAsrModel = null;
        let pendingAsrModelSwitch = null;
        let lastAsrMs = null;
        let lastMtMs = null;

        let entries = [
          {{ id: 1, key: "1:1", elapsed_sec: 1.0, ja: "前の文。", zh: "上一句。", provisional: false }},
          {{ id: 2, key: "1:2", elapsed_sec: 2.0, ja: "今の文。", zh: "現在這句。", provisional: false }},
          {{ id: 3, key: "1:3", elapsed_sec: 3.0, ja: "途中まで", zh: "正在翻譯", provisional: false }},
        ];
        const rowById = new Map();
        const streamingIds = new Set(["1:3"]);
        let interimState = {{ ja: "ライブ", zh: "即時" }};

        let pipWin = null;
        let pipFontSize = 26;
        let pipShowJa = true;
        let pipOpacityMode = "clear";
        let pipClickThrough = false;
        let nativeOverlayAvailable = false;
        let nativeOverlayOpen = false;
        let pendingNativeOpen = false;

        const btnPip = makeEl("btnPip");
        const btnPipLock = makeEl("btnPipLock");
        btnPipLock.style.display = "none";
        const asrModelSelect = {{ value: DEFAULT_ASR_MODEL }};
        const telemetryPill = {{ textContent: "", title: "" }};
        const statusPill = {{ classList: makeClassList() }};
        const statusText = {{ textContent: "" }};

        let docPipRequests = 0;
        const createdPipWin = makePipWin();
        const window = {{
          documentPictureInPicture: {{
            async requestWindow(opts) {{
              docPipRequests += 1;
              window.lastReqOpts = opts;
              return createdPipWin;
            }}
          }},
          open() {{ return null; }},
          addEventListener() {{}},
        }};

        function setTimeout() {{}}
        function showBanner() {{}}
        function syncSettingsUI() {{}}
        function updateStatusUI() {{}}
        function sendConfig() {{}}
        function resetTelemetryUI() {{}}
        function updateTelemetryUI() {{}}
        function renderInterim() {{}}
        function handleFinalJa() {{}}
        function handleFinalDelta() {{}}
        function handleFinal() {{}}

        {fns}
        {lock_snippet}

        Promise.resolve().then(async () => {{
          const computedLines = computePipLines();
          const initialOpacity = pipOpacityMode;

          // Connect WS and advertise native overlay available
          connectWebSocket();
          latestWs.onopen();
          streamingIds.add("1:3");
          latestWs.onmessage({{
            data: JSON.stringify({{
              type: "status",
              state: "ready",
              asr_backend: "mlx",
              asr_model: DEFAULT_ASR_MODEL,
              llm_state: "ready",
              llm_model: DEFAULT_LOCAL_MODEL,
              native_overlay_available: true,
              overlay_open: false,
              overlay_click_through: false,
            }})
          }});

          // 1) togglePip sends overlay_open
          await togglePip();
          const openMsg = sentPayloads[sentPayloads.length - 1];

          // Server confirms overlay_status open=true
          latestWs.onmessage({{
            data: JSON.stringify({{
              type: "overlay_status",
              open: true,
              mode: "native",
              click_through: false,
            }})
          }});
          const lockDisplayWhenOpen = btnPipLock.style.display;
          const lockTextInitial = btnPipLock.textContent;
          const openUpdateMsg = sentPayloads[sentPayloads.length - 1];

          // 2) Clicking btnPipLock toggles click_through and sends overlay_update
          btnPipLock.listeners.click();
          const lockTextAfterClick = btnPipLock.textContent;
          const lockUpdateMsg = sentPayloads[sentPayloads.length - 1];

          // 3) togglePip again sends overlay_close
          await togglePip();
          const closeMsg = sentPayloads[sentPayloads.length - 1];
          const lockDisplayAfterClose = btnPipLock.style.display;

          // 4) overlay_status error automatically falls back to Document PiP
          latestWs.onmessage({{
            data: JSON.stringify({{
              type: "overlay_status",
              open: false,
              mode: "native",
              click_through: false,
              error: "Native overlay unavailable",
            }})
          }});
          await Promise.resolve();
          await Promise.resolve();

          print(JSON.stringify({{
            computedLines,
            initialOpacity,
            openMsg,
            lockDisplayWhenOpen,
            lockTextInitial,
            openUpdateMsg,
            lockTextAfterClick,
            lockUpdateMsg,
            closeMsg,
            lockDisplayAfterClose,
            docPipRequests,
            pipWinOpen: Boolean(pipWin && !pipWin.closed),
            pipHtmlHasTransparentBg: createdPipWin.writtenHtml.includes("background: transparent;"),
            pipHtmlHasBorderNone: createdPipWin.writtenHtml.includes("border: none;"),
            pipHtmlHasOutlineNone: createdPipWin.writtenHtml.includes("outline: none;"),
            pipHtmlHasClearBody: createdPipWin.writtenHtml.includes('<body class="clear">'),
            pipRenderedLineCount: createdPipWin.document.elems.pipStageInner.children.length,
          }}));
        }}).catch((err) => {{
          print(JSON.stringify({{ jsError: String(err), stack: err && err.stack ? String(err.stack) : "" }}));
        }});
        """
        res = self._run_jsc_snippet(script)
        self.assertNotIn("jsError", res)
        self.assertEqual(res["initialOpacity"], "clear")
        self.assertEqual(
            [line["state"] for line in res["computedLines"]],
            ["past", "past", "live", "live"],
        )
        self.assertEqual(res["openMsg"]["type"], "overlay_open")
        self.assertEqual(res["openMsg"]["opacity_mode"], "clear")
        self.assertFalse(res["openMsg"]["click_through"])
        self.assertEqual(res["lockDisplayWhenOpen"], "inline-block")
        self.assertEqual(res["lockTextInitial"], "Click-Through: OFF")
        self.assertEqual(res["openUpdateMsg"]["type"], "overlay_update")
        self.assertEqual(res["lockTextAfterClick"], "Click-Through: ON")
        self.assertEqual(res["lockUpdateMsg"]["type"], "overlay_update")
        self.assertTrue(res["lockUpdateMsg"]["click_through"])
        self.assertEqual(res["closeMsg"]["type"], "overlay_close")
        self.assertEqual(res["lockDisplayAfterClose"], "none")
        self.assertEqual(res["docPipRequests"], 1)
        self.assertTrue(res["pipWinOpen"])
        self.assertTrue(res["pipHtmlHasTransparentBg"])
        self.assertTrue(res["pipHtmlHasBorderNone"])
        self.assertTrue(res["pipHtmlHasOutlineNone"])
        self.assertTrue(res["pipHtmlHasClearBody"])
        self.assertEqual(res["pipRenderedLineCount"], 4)


class TestR3MemoryAndSessionIsolation(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import server

        self._saved_globals = {
            "active_llm_model_id": server.active_llm_model_id,
            "model_state": server.model_state,
            "llm_state": server.llm_state,
            "llm_error": server.llm_error,
            "llm_model": server.llm_model,
            "llm_tokenizer": server.llm_tokenizer,
            "llm_system_cache": server.llm_system_cache,
            "llm_system_prefix_tokens": server.llm_system_prefix_tokens,
            "_llm_load_generation": server._llm_load_generation,
            "_llm_switch_task": server._llm_switch_task,
            "_idle_unload_task": server._idle_unload_task,
            "total_dropped_chunks": server.total_dropped_chunks,
        }
        self._saved_clients = set(server.connected_clients)
        self._saved_capturing = set(server.capturing_clients)
        self._saved_handlers = dict(server._connection_reset_handlers)

    async def asyncTearDown(self) -> None:
        import server

        server._cancel_idle_unload_task()
        task = server._llm_switch_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
        for name, val in self._saved_globals.items():
            setattr(server, name, val)
        server.connected_clients.clear()
        server.connected_clients.update(self._saved_clients)
        server.capturing_clients.clear()
        server.capturing_clients.update(self._saved_capturing)
        server._connection_reset_handlers.clear()
        server._connection_reset_handlers.update(self._saved_handlers)

    def test_audio_segmenter_reset_clears_buffers_vad_and_clock(self) -> None:
        import server

        seg = server.AudioSegmenter()
        speech = _synthesize_kyoko_16k_pcm("こんにちは、みなさん。", stem="jp_test")
        # Feed partial chunk so _pending, _speech_buf, total_samples, and Silero VAD state are populated.
        seg.add_pcm(_float_to_pcm16_bytes(speech[: 16000 + 123]))
        seg.noise_floor = 0.02
        prev_gen = seg.generation
        self.assertGreater(seg.total_samples, 0)
        self.assertGreater(seg._pending.size, 0)

        with patch.object(seg._vad, "reset", wraps=seg._vad.reset) as mock_vad_reset:
            seg.reset(reset_clock=True)

        mock_vad_reset.assert_called_once()
        self.assertEqual(seg._pending.size, 0)
        self.assertEqual(len(seg._preroll), 0)
        self.assertEqual(len(seg._preroll_probs), 0)
        self.assertEqual(len(seg._speech_buf), 0)
        self.assertEqual(len(seg._speech_probs), 0)
        self.assertEqual(seg._speech_samples, 0)
        self.assertEqual(seg._speech_streak, 0)
        self.assertFalse(seg.in_speech)
        self.assertEqual(seg.silence_samples, 0)
        self.assertEqual(seg.total_samples, 0)
        self.assertAlmostEqual(seg.noise_floor, 0.005, places=6)
        self.assertEqual(seg.generation, prev_gen + 1)

        # reset(reset_clock=False) keeps total_samples monotonic while clearing buffers
        seg.add_pcm(_float_to_pcm16_bytes(speech[:4096]))
        saved_samples = seg.total_samples
        self.assertGreater(saved_samples, 0)
        seg.reset(reset_clock=False)
        self.assertEqual(seg.total_samples, saved_samples)
        self.assertFalse(seg.in_speech)
        self.assertEqual(seg.generation, prev_gen + 2)

    def test_get_process_rss_mb_uses_mach_task_basic_info_on_macos(self) -> None:
        import server

        with patch.object(server.resource, "getrusage", side_effect=AssertionError("should not fall back to ru_maxrss")):
            rss_mb = server.get_process_rss_mb()

        self.assertIsInstance(rss_mb, float)
        self.assertGreater(rss_mb, 10.0)

    async def test_memory_endpoint_schema(self) -> None:
        import httpx
        import server

        server.llm_model = object()
        server.llm_state = "ready"
        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"
        server.total_dropped_chunks = 0

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app),
            base_url="http://testserver",
        ) as client:
            resp = await client.get("/memory")

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        expected_keys = {
            "process_rss_mb",
            "mlx_active_mb",
            "mlx_peak_mb",
            "mlx_cache_mb",
            "llm_loaded",
            "llm_state",
            "llm_model",
            "active_connections",
            "dropped_chunks",
        }
        self.assertEqual(set(data.keys()), expected_keys)
        self.assertGreater(data["process_rss_mb"], 0)
        self.assertTrue(data["llm_loaded"])
        self.assertEqual(data["llm_state"], "ready")
        self.assertEqual(data["llm_model"], "mlx-community/Qwen3.5-9B-4bit")
        self.assertEqual(data["dropped_chunks"], 0)

    async def test_unload_and_generation_cancellation_protects_unloaded_state(self) -> None:
        import server

        server.llm_model = object()
        server.llm_tokenizer = object()
        server.llm_system_cache = [object()]
        server.llm_system_prefix_tokens = [1, 2, 3]
        server.llm_state = "ready"
        server._llm_load_generation = 0

        with (
            patch.object(server.mx, "set_wired_limit") as mock_wired,
            patch.object(server.mx, "clear_cache") as mock_clear,
        ):
            server._unload_llm_sync()

        self.assertIsNone(server.llm_model)
        self.assertIsNone(server.llm_tokenizer)
        self.assertIsNone(server.llm_system_cache)
        self.assertIsNone(server.llm_system_prefix_tokens)
        mock_wired.assert_called_once_with(0)
        mock_clear.assert_called_once()

        # Simulate an in-flight model load racing against unload_local_llm_async()
        loop = asyncio.get_running_loop()
        load_started = asyncio.Event()
        allow_load_finish = threading.Event()

        def _slow_warmup(model_id: str) -> tuple[object, object]:
            loop.call_soon_threadsafe(load_started.set)
            allow_load_finish.wait(timeout=2.0)
            return ("stale_model", "stale_tok")

        with (
            patch.object(server, "_warmup_llm_sync", side_effect=_slow_warmup),
            patch.object(server.mx, "set_wired_limit"),
            patch.object(server.mx, "clear_cache"),
            patch.object(server, "_broadcast_status", new_callable=AsyncMock),
        ):
            self.assertTrue(server.request_local_model_switch("mlx-community/Qwen3-14B-4bit"))
            await asyncio.wait_for(load_started.wait(), timeout=2.0)

            # Unload increments _llm_load_generation and cancels active switch task
            unload_task = asyncio.create_task(server.unload_local_llm_async())
            allow_load_finish.set()
            await asyncio.wait_for(unload_task, timeout=2.0)

        self.assertEqual(server.llm_state, "unloaded")
        self.assertIsNone(server.llm_model)
        self.assertIsNone(server.llm_tokenizer)

    async def test_consecutive_sessions_clear_stop_reset_and_http_reset(self) -> None:
        import httpx
        import server

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            last_instance = None

            def __init__(self) -> None:
                self.generation = 0
                self.reset_calls: list[bool] = []
                _FakeSeg.last_instance = self

            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                self.generation += 1
                return [
                    server.SegmentOutput(
                        audio=np.ones(16000, dtype=np.float32) * 0.1,
                        elapsed_sec=2.0,
                        generation=self.generation,
                        duration_sec=1.0,
                    )
                ], None

            def reset(self, reset_clock: bool = True) -> None:
                self.reset_calls.append(reset_clock)
                self.generation += 1

            def flush(self):
                return None

        recorded_prompts: list[str | None] = []
        recorded_contexts: list[list[tuple[str, str]]] = []
        asr_texts = [
            "ビデオ一の不完全な",  # Video 1 incomplete -> arms pending_merge
            "ビデオ二です。",        # Video 2 after clear
            "ビデオ三です。",        # Video 3 after stop
            "ビデオ四です。",        # Video 4 after reset + warmup_llm reload
        ]
        asr_idx = 0

        def _fake_transcribe(_audio, initial_prompt=None):
            nonlocal asr_idx
            recorded_prompts.append(initial_prompt)
            val = asr_texts[asr_idx]
            asr_idx += 1
            return val

        async def _fake_local(text, recent_context, **_kw):
            recorded_contexts.append(list(recent_context))
            return f"LLM:{text}"

        configure_calls = 0

        def _fake_configure() -> None:
            nonlocal configure_calls
            configure_calls += 1

        server.model_state = "ready"
        server.llm_state = "ready"
        server.llm_model = object()
        server.llm_tokenizer = object()
        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"

        ws = _FakeWS()
        with (
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "transcribe_ja", side_effect=_fake_transcribe),
            patch.object(server, "_translate_local_streaming", side_effect=_fake_local),
            patch.object(server, "_configure_mlx_memory_sync", side_effect=_fake_configure),
            patch.object(server, "_warmup_llm_sync", return_value=(object(), object())),
            patch.object(server.mx, "set_wired_limit"),
            patch.object(server.mx, "clear_cache"),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "config", "engine": "local", "clause_refinement": True}),
                }
            )
            # Video 1: complete translation & arm pending_merge
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.06)

            # Clear between Video 1 -> Video 2
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "clear", "client_epoch": 11})})
            await asyncio.sleep(0.04)
            cleared_ack = next(m for m in ws.sent if m.get("type") == "cleared")
            self.assertEqual(cleared_ack["client_epoch"], 11)
            self.assertEqual(cleared_ack["session_gen"], 2)
            # LLM stays loaded after Clear
            self.assertEqual(server.llm_state, "ready")

            # Video 2: must receive initial_prompt=None and empty recent_context, and final_id resets to 1
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.06)

            # Stop between Video 2 -> Video 3
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "stop", "client_epoch": 12})})
            await asyncio.sleep(0.04)
            stopped_ack = next(m for m in ws.sent if m.get("type") == "stopped")
            self.assertEqual(stopped_ack["client_epoch"], 12)
            self.assertEqual(stopped_ack["session_gen"], 3)

            # Video 3: must also receive initial_prompt=None and empty recent_context, and final_id is monotonic (> 1)
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.06)

            # Reset: unloads LLM immediately and resets session + final_id
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "reset", "client_epoch": 13})})
            await asyncio.sleep(0.06)
            reset_ack = next(m for m in ws.sent if m.get("type") == "reset")
            self.assertEqual(reset_ack["client_epoch"], 13)
            self.assertEqual(reset_ack["session_gen"], 4)
            self.assertEqual(server.llm_state, "unloaded")
            self.assertIsNone(server.llm_model)

            # Warmup reload before Video 4 -> re-runs _configure_mlx_memory_sync()
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "warmup_llm"})})
            await asyncio.sleep(0.06)
            self.assertEqual(server.llm_state, "ready")
            self.assertGreaterEqual(configure_calls, 1)

            # Video 4: fresh context, final_id reset to 1
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.06)

            # Also verify HTTP POST /reset resets active connections and unloads LLM
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app),
                base_url="http://testserver",
            ) as client:
                post_resp = await client.post("/reset")
            self.assertEqual(post_resp.status_code, 200)
            post_data = post_resp.json()
            self.assertEqual(post_data["status"], "ok")
            self.assertEqual(post_data["llm_state"], "unloaded")
            self.assertGreaterEqual(post_data["reset_connections"], 1)

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)

        self.assertEqual(recorded_prompts, [None, None, None, None])
        self.assertEqual(recorded_contexts, [[], [], [], []])
        finals = [m for m in ws.sent if m.get("type") == "final"]
        self.assertEqual(len(finals), 4)
        self.assertEqual([f["session_gen"] for f in finals], [1, 2, 3, 4])
        # Clear & Reset reset final_id to 1; Stop keeps final_id monotonic (2)
        self.assertEqual([f["id"] for f in finals], [1, 1, 2, 1])
        self.assertTrue(all(f.get("replaces_id") is None for f in finals))
        self.assertGreaterEqual(len(_FakeSeg.last_instance.reset_calls), 4)
        self.assertTrue(all(_FakeSeg.last_instance.reset_calls))

    async def test_stale_session_gen_frames_discarded_after_clear(self) -> None:
        import server

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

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
                return [
                    server.SegmentOutput(
                        audio=np.ones(16000, dtype=np.float32) * 0.1,
                        elapsed_sec=1.5,
                        generation=self.generation,
                        duration_sec=1.0,
                    )
                ], None

            def reset(self, reset_clock: bool = True) -> None:
                self.generation += 1

            def flush(self):
                return None

        loop = asyncio.get_running_loop()
        asr_started = asyncio.Event()
        allow_asr_finish = threading.Event()
        prompts: list[str | None] = []
        contexts: list[list[tuple[str, str]]] = []
        call_num = 0

        def _fake_transcribe(_audio, initial_prompt=None):
            nonlocal call_num
            call_num += 1
            prompts.append(initial_prompt)
            if call_num == 1:
                loop.call_soon_threadsafe(asr_started.set)
                allow_asr_finish.wait(timeout=2.0)
                return "古いビデオの発言。"
            return "新しいビデオの発言。"

        async def _fake_local(text, recent_context, **_kw):
            contexts.append(list(recent_context))
            return f"LLM:{text}"

        server.model_state = "ready"
        server.llm_state = "ready"
        server.llm_model = object()
        server.llm_tokenizer = object()
        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"

        ws = _FakeWS()
        with (
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "transcribe_ja", side_effect=_fake_transcribe),
            patch.object(server, "_translate_local_streaming", side_effect=_fake_local),
            patch.object(server.mx, "clear_cache"),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "config", "engine": "local", "clause_refinement": True}),
                }
            )
            # Start Video 1 ASR, then issue clear before Video 1 ASR returns
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.wait_for(asr_started.wait(), timeout=2.0)
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "clear", "client_epoch": 1})})
            await asyncio.sleep(0.03)
            allow_asr_finish.set()
            await asyncio.sleep(0.05)

            # Video 2 utterance must not see stale Video 1 prompt/context or stale emissions
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.06)

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)

        finals = [m for m in ws.sent if m.get("type") == "final"]
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0]["session_gen"], 2)
        self.assertEqual(finals[0]["ja"], "新しいビデオの発言。")
        self.assertEqual(prompts, [None, None])
        self.assertEqual(contexts, [[]])

    async def test_idle_unload_completes_and_allows_warmup_and_pcm_reload(self) -> None:
        import server

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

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
                return [], None

            def reset(self, reset_clock: bool = True) -> None:
                self.generation += 1

            def flush(self):
                return None

        reloaded_model = object()
        reloaded_tok = object()
        server.model_state = "ready"
        server.llm_state = "ready"
        server.llm_model = object()
        server.llm_tokenizer = object()
        server.llm_system_cache = [object()]
        server.llm_system_prefix_tokens = [1, 2]
        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"
        server.capturing_clients.clear()

        ws = _FakeWS()
        with (
            patch.object(server, "IDLE_LLM_UNLOAD_SEC", 0.05),
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "_configure_mlx_memory_sync"),
            patch.object(server, "_warmup_llm_sync", return_value=(reloaded_model, reloaded_tok)) as mock_warmup,
            patch.object(server.mx, "set_wired_limit"),
            patch.object(server.mx, "clear_cache"),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "config", "engine": "local"})})
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.02)
            self.assertIn(ws, server.capturing_clients)

            # Stop capture and let idle unload timer (0.05s) fire without self-cancelling
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "stop", "client_epoch": 1})})
            await asyncio.sleep(0.15)

            self.assertEqual(server.llm_state, "unloaded")
            self.assertIsNone(server.llm_model)
            self.assertIsNone(server._idle_unload_task)
            unloaded_statuses = [m for m in ws.sent if m.get("type") == "status" and m.get("llm_state") == "unloaded"]
            self.assertGreaterEqual(len(unloaded_statuses), 1)

            # 1) Reload via warmup_llm
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "warmup_llm"})})
            await asyncio.sleep(0.08)
            self.assertEqual(server.llm_state, "ready")
            self.assertIs(server.llm_model, reloaded_model)
            self.assertEqual(mock_warmup.call_count, 1)

            # Stop + idle unload again, then verify 2) PCM auto-reload works
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.02)
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "stop", "client_epoch": 2})})
            await asyncio.sleep(0.15)
            self.assertEqual(server.llm_state, "unloaded")
            self.assertIsNone(server.llm_model)

            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.08)
            self.assertEqual(server.llm_state, "ready")
            self.assertIs(server.llm_model, reloaded_model)
            self.assertEqual(mock_warmup.call_count, 2)

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)

    async def test_config_with_local_model_while_unloaded_does_not_reload_llm(self) -> None:
        import server

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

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
                return [], None

            def reset(self, reset_clock: bool = True) -> None:
                self.generation += 1

            def flush(self):
                return None

        server.model_state = "ready"
        server.llm_state = "unloaded"
        server.llm_model = None
        server.llm_tokenizer = None
        server.active_llm_model_id = "mlx-community/Qwen3.5-9B-4bit"
        server.capturing_clients.clear()

        ws = _FakeWS()
        with (
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "request_local_model_switch", wraps=server.request_local_model_switch) as mock_switch,
            patch.object(server, "_warmup_llm_sync", side_effect=AssertionError("LLM must not load from config while unloaded")),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))

            # 1) Reconnect config with same local_model while unloaded
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {
                            "type": "config",
                            "engine": "local",
                            "local_model": "mlx-community/Qwen3.5-9B-4bit",
                            "pause_sec": 0.50,
                            "max_chunk_sec": 6.0,
                        }
                    ),
                }
            )
            # 2) Slider change while unloaded
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {
                            "type": "config",
                            "engine": "local",
                            "local_model": "mlx-community/Qwen3.5-9B-4bit",
                            "pause_sec": 0.65,
                            "max_chunk_sec": 7.0,
                        }
                    ),
                }
            )
            # 3) Engine switch to gemini with different local_model while unloaded
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {
                            "type": "config",
                            "engine": "gemini",
                            "local_model": "mlx-community/Qwen3-14B-4bit",
                        }
                    ),
                }
            )
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {
                            "type": "config",
                            "engine": "gemini",
                            "local_model": "mlx-community/Qwen3.5-9B-4bit",
                        }
                    ),
                }
            )
            # 4) Idle local_model selection while engine == "local" and NOT capturing
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {
                            "type": "config",
                            "engine": "local",
                            "local_model": "mlx-community/Qwen3-14B-4bit",
                        }
                    ),
                }
            )
            await asyncio.sleep(0.05)

            mock_switch.assert_not_called()
            self.assertEqual(server.llm_state, "unloaded")
            self.assertIsNone(server.llm_model)
            self.assertEqual(server.active_llm_model_id, "mlx-community/Qwen3-14B-4bit")
            self.assertTrue(
                any(
                    m.get("type") == "status"
                    and m.get("llm_state") == "unloaded"
                    and m.get("llm_model") == "mlx-community/Qwen3-14B-4bit"
                    for m in ws.sent
                )
            )

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)


class TestWhisperKitANEAndPureLocal(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import server

        self._saved_globals = {
            "asr_backend": server.asr_backend,
            "active_asr_model_id": server.active_asr_model_id,
            "ASR_BACKEND_ENV": server.ASR_BACKEND_ENV,
            "asr_model": server.asr_model,
            "_asr_load_generation": server._asr_load_generation,
            "_asr_switch_task": server._asr_switch_task,
            "model_state": server.model_state,
            "model_error": server.model_error,
            "llm_state": server.llm_state,
            "llm_error": server.llm_error,
            "llm_model": server.llm_model,
            "llm_tokenizer": server.llm_tokenizer,
            "llm_system_cache": server.llm_system_cache,
            "llm_system_prefix_tokens": server.llm_system_prefix_tokens,
            "active_llm_model_id": server.active_llm_model_id,
            "_whisperkit_sync_client": server._whisperkit_sync_client,
            "_whisperkit_proc": server._whisperkit_proc,
            "_whisperkit_tmpdir": server._whisperkit_tmpdir,
            "_whisperkit_base_url": server._whisperkit_base_url,
            "WHISPERKIT_DOWNLOAD_DIR": server.WHISPERKIT_DOWNLOAD_DIR,
            "WHISPERKIT_MODEL_PATH": server.WHISPERKIT_MODEL_PATH,
            "WHISPERKIT_MODEL": server.WHISPERKIT_MODEL,
            "WHISPERKIT_BIN": server.WHISPERKIT_BIN,
            "WHISPERKIT_URL": server.WHISPERKIT_URL,
        }
        server.capturing_clients.clear()

    async def asyncTearDown(self) -> None:
        import server

        server.capturing_clients.clear()
        task = server._asr_switch_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
        for name, val in self._saved_globals.items():
            setattr(server, name, val)

    @staticmethod
    def _make_fake_ws():
        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def receive(self) -> dict:
                return await self.in_q.get()

        return _FakeWS()

    def test_pcm_float32_to_wav_bytes_valid_16k_mono_int16(self) -> None:
        import io
        import server

        audio = np.array([-1.5, -1.0, 0.0, 0.5, 1.0, 1.5], dtype=np.float32)
        wav_bytes = server._pcm_float32_to_wav_bytes(audio)

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnframes(), len(audio))
            pcm16 = np.frombuffer(wf.readframes(len(audio)), dtype="<i2")

        expected = np.array([-32767, -32767, 0, round(0.5 * 32767), 32767, 32767], dtype="<i2")
        np.testing.assert_array_equal(pcm16, expected)

    def test_filter_whisper_segments_parity_with_whisperkit_verbose_json(self) -> None:
        import server

        verbose_json = {
            "text": "ignored",
            "segments": [
                {"text": "今日はいい天気ですね。", "no_speech_prob": 0.08, "avg_logprob": -0.25, "compression_ratio": 1.1},
                {"text": "無音ノイズ", "no_speech_prob": 0.70, "avg_logprob": -0.3, "compression_ratio": 1.0},
                {"text": "低確率", "no_speech_prob": 0.1, "avg_logprob": -1.30, "compression_ratio": 1.0},
                {"text": "繰り返し", "no_speech_prob": 0.1, "avg_logprob": -0.3, "compression_ratio": 2.5},
                {"text": "ご視聴ありがとうございました。", "no_speech_prob": 0.1, "avg_logprob": -0.2, "compression_ratio": 1.1},
                {"text": "ありがとうございます。", "no_speech_prob": 0.50, "avg_logprob": -0.3, "compression_ratio": 1.1},
            ],
        }
        # Low RMS + high no_speech_prob drops strict & soft hallucination phrases, keeps valid segment
        filtered = server._filter_whisper_segments(verbose_json, chunk_rms=0.010)
        self.assertEqual(filtered, "今日はいい天気ですね。")

        # Strict phrase with high no_speech_prob is also dropped even on higher RMS
        strict_high_nsp = {
            "segments": [
                {"text": "チャンネル登録よろしくお願いします。", "no_speech_prob": 0.35, "avg_logprob": -0.2, "compression_ratio": 1.1},
            ]
        }
        self.assertEqual(server._filter_whisper_segments(strict_high_nsp, chunk_rms=0.05), "")

    async def test_whisperkit_asr_runs_concurrently_while_mlx_executor_blocked(self) -> None:
        import server

        server.asr_backend = "whisperkit"
        server.model_state = "ready"
        server.llm_state = "ready"
        server.llm_model = object()
        server.llm_tokenizer = SimpleNamespace(apply_chat_template=lambda *_a, **_kw: "prompt")
        server.llm_system_cache = None
        server.llm_system_prefix_tokens = None

        mlx_started = threading.Event()
        mlx_gate = threading.Event()
        final_ja_seen = asyncio.Event()
        asr_threads: list[str] = []

        def _block_mlx() -> None:
            mlx_started.set()
            mlx_gate.wait(timeout=3.0)

        blocker_future = server.mlx_executor.submit(_block_mlx)
        self.assertTrue(await asyncio.to_thread(mlx_started.wait, 2.0))

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)
                if data.get("type") == "final_ja":
                    final_ja_seen.set()

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            def __init__(self) -> None:
                self.generation = 0

            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                seg = server.SegmentOutput(
                    audio=np.ones(8000, dtype=np.float32) * 0.1,
                    elapsed_sec=0.5,
                    generation=self.generation,
                    duration_sec=0.5,
                )
                return [seg], None

            def reset(self, reset_clock: bool = True) -> None:
                self.generation += 1

            def flush(self):
                return None

        def _fake_transcribe_ja(_audio, _prompt=None) -> str:
            asr_threads.append(threading.current_thread().name)
            return "おはようございます。"

        ws = _FakeWS()
        try:
            with (
                patch.object(server, "AudioSegmenter", _FakeSeg),
                patch.object(server, "transcribe_ja", side_effect=_fake_transcribe_ja),
                patch.object(
                    server.mlx_lm,
                    "stream_generate",
                    side_effect=lambda *_a, **_kw: iter([SimpleNamespace(text="早安。")]),
                ),
            ):
                ep_task = asyncio.create_task(server.websocket_endpoint(ws))
                await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "config", "engine": "local"})})
                await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01" * 512})

                # final_ja must arrive BEFORE mlx_gate is released
                await asyncio.wait_for(final_ja_seen.wait(), timeout=2.0)
                self.assertFalse(mlx_gate.is_set())
                self.assertEqual(len(asr_threads), 1)
                self.assertTrue(asr_threads[0].startswith("asr"), f"Expected asr thread, got {asr_threads[0]}")
                self.assertFalse(any(m.get("type") == "final" for m in ws.sent))

                # Unblock mlx_executor so MT completes cleanly
                mlx_gate.set()
                await asyncio.wait_for(asyncio.wrap_future(blocker_future), timeout=2.0)
                for _ in range(40):
                    if any(m.get("type") == "final" for m in ws.sent):
                        break
                    await asyncio.sleep(0.025)

                finals = [m for m in ws.sent if m.get("type") == "final"]
                self.assertEqual(len(finals), 1)
                self.assertEqual(finals[0]["ja"], "おはようございます。")
                self.assertEqual(finals[0]["zh"], "早安。")

                await ws.in_q.put({"type": "websocket.disconnect"})
                await asyncio.wait_for(ep_task, timeout=2.0)
        finally:
            mlx_gate.set()

    async def test_whisperkit_auto_fallback_to_mlx_on_startup_error(self) -> None:
        import server

        server.asr_backend = "whisperkit"
        server.active_asr_model_id = f"whisperkit/{server.WHISPERKIT_MODEL}"
        server.ASR_BACKEND_ENV = "auto"
        server.asr_model = None
        server._asr_load_generation = 0
        server.model_state = "loading"
        server.model_error = None

        fake_cohere_model = MagicMock()
        fake_cohere_model.generate.return_value = SimpleNamespace(text="")

        with (
            patch.object(server, "_start_whisperkit_server_sync", side_effect=RuntimeError("wk boom")) as mock_start,
            patch.object(server, "_stop_whisperkit_server_sync") as mock_stop,
            patch.object(server, "_broadcast_status", new=AsyncMock()) as mock_bcast,
            patch.object(server.mlx_audio.stt, "load", return_value=fake_cohere_model) as mock_cohere_load,
        ):
            await server._warmup_asr_bg()

        mock_start.assert_called_once()
        mock_stop.assert_called_once()
        mock_cohere_load.assert_called_once_with("mlx-community/cohere-transcribe-2.0-nano-8bit")
        fake_cohere_model.generate.assert_called_once()
        gen_args, gen_kwargs = fake_cohere_model.generate.call_args
        self.assertEqual(gen_kwargs.get("language"), "ja")
        self.assertEqual(gen_kwargs.get("transcript_mode"), "clean")
        self.assertFalse(gen_kwargs.get("word_timestamps"))
        self.assertGreaterEqual(mock_bcast.await_count, 2)
        self.assertEqual(server.asr_backend, "mlx")
        self.assertEqual(server.active_asr_model_id, server.MODEL_ID)
        self.assertEqual(server.active_asr_model_id, "mlx-community/cohere-transcribe-2.0-nano-8bit")
        self.assertIs(server.asr_model, fake_cohere_model)
        self.assertEqual(server.model_state, "ready")
        self.assertIsNone(server.model_error)

    async def test_pure_local_no_google_translate_module_or_fallback(self) -> None:
        import server

        self.assertFalse(hasattr(server, "_translate_free"))
        self.assertFalse(hasattr(server, "GoogleTranslator"))

        server.asr_backend = "whisperkit"
        server.model_state = "ready"
        server.llm_state = "loading"
        server.llm_model = None
        server.llm_tokenizer = None
        server.active_llm_model_id = "mlx-community/Qwen3-14B-4bit"

        batches: list[tuple[list, object | None]] = [
            # (a) interim while llm_state == "loading"
            ([], server.SegmentOutput(audio=np.ones(8000, dtype=np.float32) * 0.1, elapsed_sec=0.3, generation=0)),
            # (b) provisional half-clause on large model (Qwen3-14B)
            ([server.SegmentOutput(audio=np.ones(8000, dtype=np.float32) * 0.1, elapsed_sec=1.0, generation=0, duration_sec=0.8)], None),
            # (c) 5 queued segments -> while 1st blocks on gate, 4 queue up so 2nd sees queued_behind=3 -> ctx_turns=0
            (
                [
                    server.SegmentOutput(audio=np.ones(8000, dtype=np.float32) * 0.1, elapsed_sec=5.0, generation=0, duration_sec=0.8),
                    server.SegmentOutput(audio=np.ones(8000, dtype=np.float32) * 0.1, elapsed_sec=6.2, generation=0, duration_sec=0.8),
                    server.SegmentOutput(audio=np.ones(8000, dtype=np.float32) * 0.1, elapsed_sec=7.4, generation=0, duration_sec=0.8),
                    server.SegmentOutput(audio=np.ones(8000, dtype=np.float32) * 0.1, elapsed_sec=8.6, generation=0, duration_sec=0.8),
                    server.SegmentOutput(audio=np.ones(8000, dtype=np.float32) * 0.1, elapsed_sec=9.8, generation=0, duration_sec=0.8),
                ],
                None,
            ),
            # (d) final that triggers Local LLM error
            ([server.SegmentOutput(audio=np.ones(8000, dtype=np.float32) * 0.1, elapsed_sec=11.5, generation=0, duration_sec=0.8)], None),
        ]
        ja_list = [
            "テスト中です",
            "今日は天気がいいので",
            "京都に着きました。",
            "ご飯を食べます。",
            "お茶を飲みます。",
            "駅に向かいます。",
            "電車に乗ります。",
            "雨が降っています。",
        ]
        ja_calls = 0

        def _next_ja(*_a, **_kw) -> str:
            nonlocal ja_calls
            val = ja_list[ja_calls]
            ja_calls += 1
            return val

        local_calls: list[tuple[str, int | None]] = []
        backlog_gate = asyncio.Event()

        class _FakeSeg:
            def __init__(self) -> None:
                self.generation = 0

            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                if batches:
                    return batches.pop(0)
                return [], None

            def reset(self, reset_clock: bool = True) -> None:
                self.generation += 1

            def flush(self):
                return None

        async def _fake_local_streaming(text: str, _ctx, **kwargs) -> str:
            local_calls.append((text, kwargs.get("max_turns")))
            if text == "今日は天気がいいので":
                return "今天天氣很好，所以"
            if text == "京都に着きました。":
                await asyncio.wait_for(backlog_gate.wait(), timeout=2.0)
                return "抵達京都了。"
            if text == "雨が降っています。":
                raise RuntimeError("mlx boom")
            return f"繁中:{text}"

        ws = self._make_fake_ws()
        with (
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "transcribe_ja", side_effect=_next_ja),
            patch.object(server, "_translate_local_streaming", side_effect=_fake_local_streaming),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            # Legacy "engine": "free" coerces cleanly to local
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {
                            "type": "config",
                            "engine": "free",
                            "local_model": "mlx-community/Qwen3-14B-4bit",
                            "clause_refinement": True,
                        }
                    ),
                }
            )
            # (a) interim while llm_state == "loading"
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01" * 512})
            for _ in range(40):
                if any(m.get("type") == "interim" for m in ws.sent):
                    break
                await asyncio.sleep(0.02)
            interims = [m for m in ws.sent if m.get("type") == "interim"]
            self.assertEqual(len(interims), 1)
            self.assertEqual(interims[0]["ja"], "テスト中です")
            self.assertEqual(interims[0]["zh"], "")

            # Switch LLM to ready for (b), (c), (d)
            server.llm_state = "ready"
            server.llm_model = object()
            server.llm_tokenizer = object()

            # (b) provisional half-clause -> uses Local LLM
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01" * 512})
            for _ in range(40):
                if any(m.get("type") == "final" and m.get("ja") == "今日は天気がいいので" for m in ws.sent):
                    break
                await asyncio.sleep(0.02)

            # (c) 5 queued segments -> wait until all 5 complete ASR while 1st blocks mt_worker
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01" * 512})
            for _ in range(60):
                if ja_calls >= 7 and any(txt == "京都に着きました。" for txt, _ in local_calls):
                    break
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.02)
            backlog_gate.set()
            for _ in range(60):
                if any(m.get("type") == "final" and m.get("ja") == "電車に乗ります。" for m in ws.sent):
                    break
                await asyncio.sleep(0.02)

            # (d) Local LLM error -> sends error banner without external fallback
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01" * 512})
            for _ in range(40):
                if any(m.get("type") == "error" for m in ws.sent):
                    break
                await asyncio.sleep(0.02)

            self.assertEqual(
                [txt for txt, _ in local_calls],
                [
                    "今日は天気がいいので",
                    "京都に着きました。",
                    "ご飯を食べます。",
                    "お茶を飲みます。",
                    "駅に向かいます。",
                    "電車に乗ります。",
                    "雨が降っています。",
                ],
            )
            self.assertEqual(local_calls[2], ("ご飯を食べます。", 0))
            finals = [m for m in ws.sent if m.get("type") == "final"]
            self.assertTrue(any(m["ja"] == "今日は天気がいいので" and m["provisional"] is True for m in finals))
            errors = [m for m in ws.sent if m.get("type") == "error"]
            self.assertTrue(any("Local LLM error" in m["message"] for m in errors))

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)

    async def test_gemini_missing_key_emits_error_without_external_fallback(self) -> None:
        import server

        server.model_state = "ready"

        class _FakeSeg:
            def __init__(self) -> None:
                self.generation = 0
                self._sent = False

            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                if self._sent:
                    return [], None
                self._sent = True
                return [
                    server.SegmentOutput(
                        audio=np.ones(8000, dtype=np.float32) * 0.1,
                        elapsed_sec=0.5,
                        generation=self.generation,
                        duration_sec=0.5,
                    )
                ], None

            def reset(self, reset_clock: bool = True) -> None:
                self.generation += 1

            def flush(self):
                return None

        ws = self._make_fake_ws()
        with (
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "transcribe_ja", return_value="おはようございます。"),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps({"type": "config", "engine": "gemini", "gemini_api_key": ""}),
                }
            )
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01" * 512})

            for _ in range(40):
                if any(m.get("type") == "error" for m in ws.sent):
                    break
                await asyncio.sleep(0.02)

            errors = [m["message"] for m in ws.sent if m.get("type") == "error"]
            self.assertIn("Gemini API key is missing.", errors)

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)

    def test_whisperkit_default_download_dir_is_local_documents(self) -> None:
        import server

        self.assertEqual(server.DEFAULT_WHISPERKIT_DOWNLOAD_DIR, Path.home() / "Documents" / "huggingface")

    def test_resolve_whisperkit_local_model_path(self) -> None:
        import server

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "huggingface"
            model_dir = base / "models" / "argmaxinc" / "whisperkit-coreml" / "openai_whisper-large-v3_turbo"
            model_dir.mkdir(parents=True)

            # Missing required .mlmodelc bundles -> None
            self.assertIsNone(server._resolve_whisperkit_local_model_path("large-v3_turbo", download_dir=base, explicit_model_path=""))

            # Partial bundles -> still None
            (model_dir / "AudioEncoder.mlmodelc").mkdir()
            (model_dir / "MelSpectrogram.mlmodelc").mkdir()
            self.assertIsNone(server._resolve_whisperkit_local_model_path("large-v3_turbo", download_dir=base, explicit_model_path=""))

            # Complete bundles -> resolved model directory
            (model_dir / "TextDecoder.mlmodelc").mkdir()
            resolved = server._resolve_whisperkit_local_model_path("large-v3_turbo", download_dir=base, explicit_model_path="")
            self.assertEqual(resolved, model_dir)

            # Explicit model path overrides discovery and expands ~
            explicit = server._resolve_whisperkit_local_model_path(
                "large-v3_turbo",
                download_dir=base,
                explicit_model_path="~/Documents/custom-wk-model",
            )
            self.assertEqual(explicit, Path.home() / "Documents" / "custom-wk-model")

    def test_start_whisperkit_server_uses_local_download_dir_and_model_path(self) -> None:
        import server

        with tempfile.TemporaryDirectory() as tmpdir:
            download_dir = Path(tmpdir) / "Documents" / "huggingface"
            model_dir = (
                download_dir
                / "models"
                / "argmaxinc"
                / "whisperkit-coreml"
                / "openai_whisper-large-v3_turbo"
            )
            model_dir.mkdir(parents=True)
            for bundle in server._WHISPERKIT_REQUIRED_BUNDLES:
                (model_dir / bundle).mkdir()

            server.WHISPERKIT_BIN = "/opt/homebrew/bin/whisperkit-cli"
            server.WHISPERKIT_URL = ""
            server.WHISPERKIT_MODEL = "large-v3_turbo"
            server.WHISPERKIT_MODEL_PATH = ""
            server.WHISPERKIT_DOWNLOAD_DIR = download_dir

            spawned_cmds: list[list[str]] = []

            class _FakeProc:
                def __init__(self) -> None:
                    self.stderr = None

                def poll(self):
                    return None

                def terminate(self) -> None:
                    pass

                def wait(self, timeout: float | None = None) -> int:
                    return 0

                def kill(self) -> None:
                    pass

            def _fake_popen(cmd, **_kwargs):
                spawned_cmds.append(list(cmd))
                return _FakeProc()

            fake_ok_resp = SimpleNamespace(status_code=200)

            try:
                with (
                    patch.object(server.subprocess, "Popen", side_effect=_fake_popen),
                    patch.object(server.httpx, "get", return_value=fake_ok_resp),
                ):
                    server._start_whisperkit_server_sync()
                    self.assertEqual(len(spawned_cmds), 1)
                    cmd_with_local = spawned_cmds[0]
                    self.assertIn("--download-model-path", cmd_with_local)
                    self.assertEqual(cmd_with_local[cmd_with_local.index("--download-model-path") + 1], str(download_dir))
                    self.assertIn("--download-tokenizer-path", cmd_with_local)
                    self.assertEqual(
                        cmd_with_local[cmd_with_local.index("--download-tokenizer-path") + 1],
                        str(download_dir),
                    )
                    self.assertIn("--model-path", cmd_with_local)
                    self.assertEqual(cmd_with_local[cmd_with_local.index("--model-path") + 1], str(model_dir))
                    self.assertNotIn("--model", cmd_with_local)
                    server._stop_whisperkit_server_sync()

                    # Without local model present -> falls back to --model while still pinning download paths
                    empty_download_dir = Path(tmpdir) / "empty_docs" / "huggingface"
                    server.WHISPERKIT_DOWNLOAD_DIR = empty_download_dir
                    server._start_whisperkit_server_sync()
                    self.assertEqual(len(spawned_cmds), 2)
                    cmd_without_local = spawned_cmds[1]
                    self.assertTrue(empty_download_dir.is_dir())
                    self.assertEqual(
                        cmd_without_local[cmd_without_local.index("--download-model-path") + 1],
                        str(empty_download_dir),
                    )
                    self.assertEqual(
                        cmd_without_local[cmd_without_local.index("--download-tokenizer-path") + 1],
                        str(empty_download_dir),
                    )
                    self.assertIn("--model", cmd_without_local)
                    self.assertEqual(cmd_without_local[cmd_without_local.index("--model") + 1], "large-v3_turbo")
                    self.assertNotIn("--model-path", cmd_without_local)
            finally:
                server._stop_whisperkit_server_sync()


class TestCohereASRAndModelSelector(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import server

        self._saved_globals = {
            "asr_backend": server.asr_backend,
            "active_asr_model_id": server.active_asr_model_id,
            "ASR_BACKEND_ENV": server.ASR_BACKEND_ENV,
            "_env_asr_model": server._env_asr_model,
            "asr_model": server.asr_model,
            "_asr_load_generation": server._asr_load_generation,
            "_asr_switch_task": server._asr_switch_task,
            "model_state": server.model_state,
            "model_error": server.model_error,
            "llm_state": server.llm_state,
            "llm_model": server.llm_model,
            "_llm_load_generation": server._llm_load_generation,
            "_llm_switch_task": server._llm_switch_task,
            "WHISPERKIT_BIN": server.WHISPERKIT_BIN,
            "WHISPERKIT_URL": server.WHISPERKIT_URL,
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

    def test_asr_models_catalog_env_override_and_mlx_default_no_whisperkit(self) -> None:
        import server

        self.assertEqual(server.ASR_MODEL_ID, "mlx-community/cohere-transcribe-2.0-nano-8bit")
        self.assertEqual(server.MODEL_ID, "mlx-community/cohere-transcribe-2.0-nano-8bit")
        self.assertEqual(server.LLM_MODEL_ID, "mlx-community/Qwen3-4B-Instruct-2507-4bit")

        expected_ids = [
            "mlx-community/cohere-transcribe-2.0-nano-8bit",
            "mlx-community/cohere-transcribe-2.0-8bit",
            "mlx-community/whisper-large-v3-turbo",
        ]
        self.assertEqual([m["id"] for m in server.ASR_MODELS], expected_ids)
        self.assertEqual(server.ALLOWED_ASR_MODELS, set(expected_ids))
        self.assertEqual(server._asr_model_short_name("mlx-community/cohere-transcribe-2.0-8bit"), "Cohere 2B")
        self.assertEqual(server._asr_model_short_name("mlx-community/cohere-transcribe-2.0-nano-8bit"), "Cohere Nano")
        self.assertEqual(server._asr_model_short_name("mlx-community/whisper-large-v3-turbo"), "Whisper v3 Turbo")
        self.assertEqual(server._asr_model_engine("mlx-community/cohere-transcribe-2.0-8bit"), "cohere")
        self.assertEqual(server._asr_model_engine("mlx-community/cohere-transcribe-2.0-nano-8bit"), "cohere")
        self.assertEqual(server._asr_model_engine("mlx-community/whisper-large-v3-turbo"), "whisper")

        # ASR_MODEL env override validation
        with patch.object(server, "_env_asr_model", "mlx-community/cohere-transcribe-2.0-8bit"):
            self.assertEqual(server._default_asr_model_id("mlx"), "mlx-community/cohere-transcribe-2.0-8bit")
        with patch.object(server, "_env_asr_model", "invalid/asr-model"):
            self.assertEqual(server._default_asr_model_id("mlx"), "mlx-community/cohere-transcribe-2.0-nano-8bit")
        with patch.object(server, "_env_asr_model", ""):
            self.assertEqual(server._default_asr_model_id("mlx"), "mlx-community/cohere-transcribe-2.0-nano-8bit")

        # Default ASR_BACKEND=mlx never selects whisperkit even if whisperkit-cli exists
        with (
            patch.object(server, "ASR_BACKEND_ENV", "mlx"),
            patch.object(server, "WHISPERKIT_BIN", "/opt/homebrew/bin/whisperkit-cli"),
        ):
            self.assertEqual(server._resolve_initial_asr_backend(), "mlx")

        # _warmup_model_sync under asr_backend="mlx" does not touch _start_whisperkit_server_sync
        server.asr_backend = "mlx"
        server.active_asr_model_id = server.ASR_MODEL_ID
        fake_cohere = MagicMock()
        fake_cohere.generate.return_value = SimpleNamespace(text="")
        with (
            patch.object(server, "_start_whisperkit_server_sync", side_effect=AssertionError("whisperkit must not start")),
            patch.object(server.mlx_audio.stt, "load", return_value=fake_cohere),
        ):
            loaded = server._warmup_model_sync()
        self.assertIs(loaded, fake_cohere)

    def test_transcribe_ja_cohere_clean_mode_cache_cleanup_and_filtering(self) -> None:
        import server

        server.asr_backend = "mlx"
        server.active_asr_model_id = "mlx-community/cohere-transcribe-2.0-8bit"
        audio_loud = np.ones(16000, dtype=np.float32) * 0.05
        audio_quiet = np.ones(16000, dtype=np.float32) * 0.008

        # Missing asr_model raises clearly
        server.asr_model = None
        with self.assertRaises(RuntimeError):
            server.transcribe_ja(audio_loud)

        fake_model = MagicMock()
        fake_model.generate.return_value = SimpleNamespace(text="  おはようございます。  ")
        server.asr_model = fake_model

        # 1) Normal transcription with Metal cache above threshold -> clear_cache called
        with (
            patch.object(server.mx, "get_cache_memory", return_value=server.MLX_CLEAR_CACHE_THRESHOLD_BYTES + 1024),
            patch.object(server.mx, "clear_cache") as mock_clear,
        ):
            out = server.transcribe_ja(audio_loud, initial_prompt="無視されるべき")
        self.assertEqual(out, "おはようございます。")
        mock_clear.assert_called_once()
        fake_model.generate.assert_called_once()
        call_args, call_kwargs = fake_model.generate.call_args
        np.testing.assert_array_equal(call_args[0], audio_loud)
        self.assertEqual(
            call_kwargs,
            {"language": "ja", "transcript_mode": "clean", "word_timestamps": False, "max_tokens": 64},
        )

        # 2) STRICT_HALLUCINATION_PHRASES dropped when chunk_rms < 0.015, kept when >= 0.015
        fake_model.generate.reset_mock()
        fake_model.generate.return_value = SimpleNamespace(text="ご視聴ありがとうございました。")
        with patch.object(server.mx, "get_cache_memory", return_value=0):
            self.assertEqual(server.transcribe_ja(audio_quiet), "")
            self.assertEqual(server.transcribe_ja(audio_loud), "ご視聴ありがとうございました。")

        # 3) Empty / punctuation-only text returns ""
        for blank in ("", "   ", "。、！？"):
            fake_model.generate.return_value = SimpleNamespace(text=blank)
            with patch.object(server.mx, "get_cache_memory", return_value=0):
                self.assertEqual(server.transcribe_ja(audio_loud), "")

        # 3b) Repetitive vocalization loops are filtered out
        for loop_txt in ("ああああああああああ", "んんんんんんんん", "はあはあはあはあはあはあ", "あーあーあーあーあーあー"):
            fake_model.generate.return_value = SimpleNamespace(text=loop_txt)
            with patch.object(server.mx, "get_cache_memory", return_value=0):
                self.assertEqual(server.transcribe_ja(audio_loud), "")

        # 4) Switching active_asr_model_id to Whisper routes transcribe_ja to mlx_whisper.transcribe
        server.active_asr_model_id = "mlx-community/whisper-large-v3-turbo"
        with patch.object(
            server.mlx_whisper,
            "transcribe",
            return_value={"segments": [{"text": "こんにちは。", "no_speech_prob": 0.05, "avg_logprob": -0.2, "compression_ratio": 1.0}]},
        ) as mock_whisper:
            w_out = server.transcribe_ja(audio_loud, initial_prompt="前の文脈")
        self.assertEqual(w_out, "こんにちは。")
        mock_whisper.assert_called_once()
        _, w_kwargs = mock_whisper.call_args
        self.assertEqual(w_kwargs["path_or_hf_repo"], "mlx-community/whisper-large-v3-turbo")
        self.assertEqual(w_kwargs["language"], "ja")
        self.assertFalse(w_kwargs["condition_on_previous_text"])
        self.assertEqual(w_kwargs["temperature"], 0.0)
        self.assertEqual(w_kwargs["initial_prompt"], "前の文脈")

    def test_unload_asr_sync_clears_cohere_and_whisper_model_holder_without_wired_limit_reset(self) -> None:
        import mlx_whisper
        import server

        # Confirm mlx_whisper.transcribe is a function attribute shadowing the submodule name
        self.assertTrue(callable(mlx_whisper.transcribe))
        mw_transcribe_mod = sys.modules.get("mlx_whisper.transcribe") or importlib.import_module("mlx_whisper.transcribe")
        holder = mw_transcribe_mod.ModelHolder
        orig_holder_model = holder.model
        orig_holder_path = holder.model_path

        try:
            server.asr_model = object()
            holder.model = object()
            holder.model_path = "mlx-community/whisper-large-v3-turbo"

            with (
                patch.object(server.mx, "set_wired_limit") as mock_wired,
                patch.object(server.mx, "clear_cache") as mock_clear,
                patch.object(server.gc, "collect") as mock_gc,
            ):
                server._unload_asr_sync()

            self.assertIsNone(server.asr_model)
            self.assertIsNone(holder.model)
            self.assertIsNone(holder.model_path)
            mock_gc.assert_called_once()
            mock_clear.assert_called_once()
            mock_wired.assert_not_called()
        finally:
            holder.model = orig_holder_model
            holder.model_path = orig_holder_path

    async def test_request_asr_model_switch_valid_invalid_noop_and_whisperkit_blocked(self) -> None:
        import server

        server.asr_backend = "mlx"
        server.active_asr_model_id = "mlx-community/cohere-transcribe-2.0-8bit"
        server.model_state = "ready"
        server.model_error = None
        server.asr_model = object()
        server._asr_load_generation = 0
        server._asr_switch_task = None

        # Invalid & no-op checks
        self.assertFalse(server.request_asr_model_switch("bad/asr-model"))
        self.assertFalse(server.request_asr_model_switch("mlx-community/cohere-transcribe-2.0-8bit"))
        server.model_state = "loading"
        self.assertFalse(server.request_asr_model_switch("mlx-community/cohere-transcribe-2.0-8bit"))
        server.model_state = "ready"

        # Blocked under whisperkit
        server.asr_backend = "whisperkit"
        self.assertFalse(server.request_asr_model_switch("mlx-community/cohere-transcribe-2.0-nano-8bit"))
        server.asr_backend = "mlx"

        call_order: list[str] = []

        def _fake_unload() -> None:
            call_order.append("unload")
            server.asr_model = None

        def _fake_warmup_asr(model_id: str):
            call_order.append(f"warmup:{model_id}")
            if server._asr_model_engine(model_id) == "whisper":
                return None
            return f"cohere_obj:{model_id}"

        with (
            patch.object(server, "_unload_asr_sync", side_effect=_fake_unload),
            patch.object(server, "_warmup_asr_model_sync", side_effect=_fake_warmup_asr),
            patch.object(server, "_broadcast_status", new_callable=AsyncMock) as mock_bcast,
        ):
            # 2B -> Nano
            self.assertTrue(server.request_asr_model_switch("mlx-community/cohere-transcribe-2.0-nano-8bit"))
            self.assertEqual(server.model_state, "loading")
            loading_payload = server._status_payload()
            self.assertIn("Cohere Nano", loading_payload["message"])
            self.assertEqual(loading_payload["asr_state"], "loading")
            self.assertEqual(len(loading_payload["asr_models"]), 3)
            await server._asr_switch_task
            self.assertEqual(server.model_state, "ready")
            self.assertEqual(server.asr_model, "cohere_obj:mlx-community/cohere-transcribe-2.0-nano-8bit")

            # Nano -> Whisper
            self.assertTrue(server.request_asr_model_switch("mlx-community/whisper-large-v3-turbo"))
            await server._asr_switch_task
            self.assertEqual(server.model_state, "ready")
            self.assertIsNone(server.asr_model)

            # Whisper -> 2B
            self.assertTrue(server.request_asr_model_switch("mlx-community/cohere-transcribe-2.0-8bit"))
            await server._asr_switch_task
            self.assertEqual(server.model_state, "ready")
            self.assertEqual(server.asr_model, "cohere_obj:mlx-community/cohere-transcribe-2.0-8bit")

        self.assertEqual(
            call_order,
            [
                "unload",
                "warmup:mlx-community/cohere-transcribe-2.0-nano-8bit",
                "unload",
                "warmup:mlx-community/whisper-large-v3-turbo",
                "unload",
                "warmup:mlx-community/cohere-transcribe-2.0-8bit",
            ],
        )
        self.assertGreaterEqual(mock_bcast.await_count, 6)

    async def test_asr_rapid_switch_coalescing_does_not_unload_newer_model(self) -> None:
        import server

        server.asr_backend = "mlx"
        server.active_asr_model_id = "mlx-community/cohere-transcribe-2.0-8bit"
        server.model_state = "ready"
        server.model_error = None
        server.asr_model = "initial_2b"
        server._asr_load_generation = 0
        server._asr_switch_task = None

        events: list[str] = []
        loop = asyncio.get_running_loop()
        gen1_warmup_started = asyncio.Event()
        allow_gen1_warmup = threading.Event()

        def _fake_unload() -> None:
            events.append("unload")
            server.asr_model = None

        def _fake_clear(run_gc: bool = True) -> None:
            events.append("clear_only")

        def _fake_warmup_asr(model_id: str):
            events.append(f"warmup:{model_id}")
            if model_id == "mlx-community/cohere-transcribe-2.0-nano-8bit":
                loop.call_soon_threadsafe(gen1_warmup_started.set)
                allow_gen1_warmup.wait(timeout=2.0)
            return f"loaded:{model_id}"

        with (
            patch.object(server, "_unload_asr_sync", side_effect=_fake_unload),
            patch.object(server, "_clear_mlx_cache_sync", side_effect=_fake_clear),
            patch.object(server, "_warmup_asr_model_sync", side_effect=_fake_warmup_asr),
            patch.object(server, "_broadcast_status", new_callable=AsyncMock),
        ):
            # Case A: Gen 1 is already inside _warmup_asr_model_sync when Gen 2 is requested
            self.assertTrue(server.request_asr_model_switch("mlx-community/cohere-transcribe-2.0-nano-8bit"))
            task1 = server._asr_switch_task
            self.assertIsNotNone(task1)
            await asyncio.wait_for(gen1_warmup_started.wait(), timeout=2.0)

            self.assertTrue(server.request_asr_model_switch("mlx-community/whisper-large-v3-turbo"))
            task2 = server._asr_switch_task
            self.assertIsNotNone(task2)
            allow_gen1_warmup.set()

            await asyncio.gather(task1, task2)

        self.assertEqual(server.active_asr_model_id, "mlx-community/whisper-large-v3-turbo")
        self.assertEqual(server.model_state, "ready")
        self.assertEqual(server.asr_model, "loaded:mlx-community/whisper-large-v3-turbo")
        # Stale gen 1 discarded its model with clear_only and never called unload after gen 2 warmed up
        self.assertEqual(
            events,
            [
                "unload",
                "warmup:mlx-community/cohere-transcribe-2.0-nano-8bit",
                "clear_only",
                "unload",
                "warmup:mlx-community/whisper-large-v3-turbo",
            ],
        )

        # Case B: Synchronous back-to-back requests coalesce before gen 1 even enters _switch_asr_sync
        events_b: list[str] = []
        with (
            patch.object(server, "_unload_asr_sync", side_effect=lambda: events_b.append("unload")),
            patch.object(server, "_clear_mlx_cache_sync", side_effect=lambda run_gc=True: events_b.append("clear_only")),
            patch.object(server, "_warmup_asr_model_sync", side_effect=lambda m: events_b.append(f"warmup:{m}") or f"loaded:{m}"),
            patch.object(server, "_broadcast_status", new_callable=AsyncMock),
        ):
            self.assertTrue(server.request_asr_model_switch("mlx-community/cohere-transcribe-2.0-nano-8bit"))
            t_b1 = server._asr_switch_task
            self.assertTrue(server.request_asr_model_switch("mlx-community/cohere-transcribe-2.0-8bit"))
            t_b2 = server._asr_switch_task
            await asyncio.gather(t_b1, t_b2)

        self.assertEqual(server.active_asr_model_id, "mlx-community/cohere-transcribe-2.0-8bit")
        self.assertEqual(server.asr_model, "loaded:mlx-community/cohere-transcribe-2.0-8bit")
        self.assertEqual(events_b, ["unload", "warmup:mlx-community/cohere-transcribe-2.0-8bit"])

    async def test_startup_warmup_asr_bg_generation_gating_and_errors(self) -> None:
        import server

        # 1) Superseded startup warmup must NOT overwrite newer generation's asr_model or model_state
        server.asr_backend = "mlx"
        server.active_asr_model_id = "mlx-community/cohere-transcribe-2.0-8bit"
        server.model_state = "loading"
        server.model_error = None
        server.asr_model = None
        server._asr_load_generation = 0

        loop = asyncio.get_running_loop()
        warmup_entered = asyncio.Event()
        allow_warmup_finish = threading.Event()

        def _slow_startup_warmup():
            loop.call_soon_threadsafe(warmup_entered.set)
            allow_warmup_finish.wait(timeout=2.0)
            return "stale_startup_cohere"

        with (
            patch.object(server, "_warmup_model_sync", side_effect=_slow_startup_warmup),
            patch.object(server, "_clear_mlx_cache_sync") as mock_clear_only,
            patch.object(server, "_broadcast_status", new_callable=AsyncMock) as mock_bcast,
        ):
            bg_task = asyncio.create_task(server._warmup_asr_bg())
            await asyncio.wait_for(warmup_entered.wait(), timeout=2.0)
            # Newer switch takes generation 1 and sets its own model
            server._asr_load_generation = 1
            server.active_asr_model_id = "mlx-community/cohere-transcribe-2.0-nano-8bit"
            server.asr_model = "newer_nano_model"
            server.model_state = "ready"
            allow_warmup_finish.set()
            await asyncio.wait_for(bg_task, timeout=2.0)

        self.assertEqual(server.asr_model, "newer_nano_model")
        self.assertEqual(server.model_state, "ready")
        mock_clear_only.assert_called_once()
        mock_bcast.assert_not_awaited()

        # 2) Error state propagation on _load_asr_model_bg for matching generation
        server._asr_load_generation = 1
        server.active_asr_model_id = "mlx-community/cohere-transcribe-2.0-nano-8bit"
        server.asr_model = "old_model"
        server.model_state = "ready"
        server.model_error = None

        with (
            patch.object(server, "_unload_asr_sync"),
            patch.object(server, "_warmup_asr_model_sync", side_effect=RuntimeError("asr weight boom")),
            patch.object(server, "_broadcast_status", new_callable=AsyncMock) as mock_err_bcast,
        ):
            self.assertTrue(server.request_asr_model_switch("mlx-community/cohere-transcribe-2.0-8bit"))
            await server._asr_switch_task

        self.assertEqual(server.model_state, "error")
        self.assertIn("asr weight boom", server.model_error or "")
        self.assertIsNone(server.asr_model)
        self.assertGreaterEqual(mock_err_bcast.await_count, 2)


class TestEvalHarnessVTT(unittest.TestCase):
    def test_parse_vtt_deduplicates_rolling_youtube_autocaptions(self) -> None:
        from scripts import eval_sample_video as ev

        rolling_vtt = "\n".join(
            [
                "WEBVTT",
                "Kind: captions",
                "Language: ja",
                "",
                "00:00:01.000 --> 00:00:03.000 align:start position:0%",
                " ",
                "こんにちは<00:00:01.500><c>みなさん</c>",
                "",
                "00:00:03.000 --> 00:00:03.010 align:start position:0%",
                "こんにちはみなさん",
                " ",
                "",
                "00:00:03.010 --> 00:00:05.500 align:start position:0%",
                "こんにちはみなさん",
                "今日は<00:00:03.600><c>いい天気ですね</c>",
                "",
                "00:00:05.500 --> 00:00:05.515 align:start position:0%",
                "今日はいい天気ですね",
                " ",
                "",
                "00:00:05.515 --> 00:00:07.000 align:start position:0%",
                "今日はいい天気ですね",
                "よろしくお願いします。",
                "",
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            vtt_path = Path(tmpdir) / "rolling.ja.vtt"
            vtt_path.write_text(rolling_vtt, encoding="utf-8")
            cues = ev.parse_vtt(vtt_path)

        spoken = [c for c in cues if c.is_speech]
        transitions = [c for c in cues if c.filter_reason == "rolling_transition"]
        self.assertEqual([c.clean_text for c in spoken], ["こんにちはみなさん", "今日はいい天気ですね", "よろしくお願いします。"])
        self.assertEqual(len(transitions), 2)
        ref_concat = "".join(ev.normalize_ja_for_eval(c.clean_text) for c in spoken)
        self.assertEqual(ref_concat, "こんにちはみなさん今日はいい天気ですねよろしくお願いします")

    def test_parse_vtt_non_rolling_invariance(self) -> None:
        from scripts import eval_sample_video as ev

        clean_vtt = "\n".join(
            [
                "WEBVTT",
                "",
                "00:00:00.500 --> 00:00:02.000",
                "おはようございます。",
                "",
                "00:00:02.050 --> 00:00:03.200",
                "[音楽]",
                "",
                "00:00:03.200 --> 00:00:04.500",
                "はい",
                "",
                "00:00:04.550 --> 00:00:05.500",
                "はい",
                "",
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            vtt_path = Path(tmpdir) / "clean.ja.vtt"
            vtt_path.write_text(clean_vtt, encoding="utf-8")
            cues = ev.parse_vtt(vtt_path)

        self.assertEqual(len(cues), 4)
        self.assertEqual([c.clean_text for c in cues if c.is_speech], ["おはようございます。", "はい", "はい"])
        self.assertEqual(cues[1].filter_reason, "non_speech_marker")
        self.assertFalse(cues[1].is_speech)


class TestNativeOverlayManager(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _make_fake_process():
        class _FakeStdin:
            def __init__(self, on_close_cb) -> None:
                self.chunks: list[bytes] = []
                self._closing = False
                self._on_close_cb = on_close_cb

            def write(self, data: bytes) -> None:
                self.chunks.append(data)

            async def drain(self) -> None:
                pass

            def is_closing(self) -> bool:
                return self._closing

            def close(self) -> None:
                self._closing = True
                self._on_close_cb()

            def ndjson_messages(self) -> list[dict]:
                raw = b"".join(self.chunks).decode("utf-8")
                return [json.loads(line) for line in raw.splitlines() if line.strip()]

        class _FakeProcess:
            def __init__(self) -> None:
                self.returncode: int | None = None
                self.stdout = asyncio.StreamReader()
                self.stderr = asyncio.StreamReader()
                self._exited = asyncio.Event()
                self.terminated = False
                self.killed = False
                self.stdin = _FakeStdin(self._mark_exited)

            def _mark_exited(self) -> None:
                if self.returncode is None:
                    self.returncode = 0
                self.stdout.feed_eof()
                self.stderr.feed_eof()
                self._exited.set()

            async def wait(self) -> int:
                await self._exited.wait()
                return 0 if self.returncode is None else self.returncode

            def terminate(self) -> None:
                self.terminated = True
                self._mark_exited()

            def kill(self) -> None:
                self.killed = True
                self._mark_exited()

        return _FakeProcess()

    def test_is_available_checks_platform_env_binary_and_swiftc(self) -> None:
        import overlay_manager

        mgr = overlay_manager.NativeOverlayManager()
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path = Path(tmpdir) / "subtitle-overlay"
            src_path = Path(tmpdir) / "subtitle_overlay.swift"

            with (
                patch.object(overlay_manager, "NATIVE_OVERLAY_ENABLED", True),
                patch.object(overlay_manager.sys, "platform", "darwin"),
                patch.object(overlay_manager, "OVERLAY_BIN", bin_path),
                patch.object(overlay_manager, "OVERLAY_SRC", src_path),
            ):
                # Neither binary nor source/swiftc exists
                with patch.object(overlay_manager.shutil, "which", return_value=None):
                    self.assertFalse(mgr.is_available())

                # Source + swiftc present -> available
                src_path.write_text("// swift", encoding="utf-8")
                with patch.object(overlay_manager.shutil, "which", return_value="/usr/bin/swiftc"):
                    self.assertTrue(mgr.is_available())

                # Executable binary present -> available even without swiftc
                bin_path.write_text("#!/bin/sh\n", encoding="utf-8")
                bin_path.chmod(0o755)
                with patch.object(overlay_manager.shutil, "which", return_value=None):
                    self.assertTrue(mgr.is_available())

                # Disabled via env -> False
                with patch.object(overlay_manager, "NATIVE_OVERLAY_ENABLED", False):
                    self.assertFalse(mgr.is_available())

            # Non-macOS -> False
            with (
                patch.object(overlay_manager, "NATIVE_OVERLAY_ENABLED", True),
                patch.object(overlay_manager.sys, "platform", "linux"),
            ):
                self.assertFalse(mgr.is_available())

    async def test_open_update_events_and_close_ndjson_pipes(self) -> None:
        import overlay_manager

        mgr = overlay_manager.NativeOverlayManager()
        fake_proc = self._make_fake_process()
        fake_proc.stdout.feed_data(b'{"type":"ready"}\n')
        received_events: list[dict] = []

        async def _on_event(ev: dict) -> None:
            received_events.append(ev)

        with (
            patch.object(mgr, "is_available", return_value=True),
            patch.object(mgr, "ensure_binary_sync", return_value=Path("/tmp/fake-overlay")),
            patch.object(overlay_manager.asyncio, "create_subprocess_exec", new=AsyncMock(return_value=fake_proc)),
        ):
            ok, err = await mgr.open(
                initial_state={
                    "lines": [
                        {"zh": "上一句", "ja": "前の文", "state": "past"},
                        {"zh": "即時", "ja": "ライブ", "state": "live"},
                    ],
                    "font_size": 28,
                    "show_ja": True,
                    "opacity_mode": "tint",
                    "click_through": False,
                },
                on_event=_on_event,
            )
            self.assertTrue(ok)
            self.assertIsNone(err)
            self.assertTrue(mgr.is_open)
            self.assertFalse(mgr.click_through)

            # Verify update normalizes/clamps fields and updates click_through
            sent_ok = await mgr.update(
                {
                    "lines": [{"zh": "更新", "ja": "テスト", "state": "bad_state"}],
                    "font_size": 99,
                    "show_ja": False,
                    "opacity_mode": "unknown_mode",
                    "click_through": True,
                }
            )
            self.assertTrue(sent_ok)
            self.assertTrue(mgr.click_through)

            # Verify stdout prefs callback fires
            fake_proc.stdout.feed_data(
                b'{"type":"prefs","font_size":32,"show_ja":false,"opacity_mode":"dark"}\n'
            )
            for _ in range(30):
                if received_events:
                    break
                await asyncio.sleep(0.01)

            await mgr.close()

        self.assertFalse(mgr.is_open)
        self.assertFalse(mgr.click_through)
        self.assertEqual(
            received_events,
            [{"type": "prefs", "font_size": 32, "show_ja": False, "opacity_mode": "dark"}],
        )

        msgs = fake_proc.stdin.ndjson_messages()
        self.assertEqual(len(msgs), 3)
        self.assertEqual(
            msgs[0],
            {
                "type": "render",
                "lines": [
                    {"zh": "上一句", "ja": "前の文", "state": "past"},
                    {"zh": "即時", "ja": "ライブ", "state": "live"},
                ],
                "font_size": 28,
                "show_ja": True,
                "opacity_mode": "tint",
                "click_through": False,
            },
        )
        self.assertEqual(
            msgs[1],
            {
                "type": "render",
                "lines": [{"zh": "更新", "ja": "テスト", "state": "current"}],
                "font_size": 44,
                "show_ja": False,
                "opacity_mode": "clear",
                "click_through": True,
            },
        )
        self.assertEqual(msgs[2], {"type": "close"})

    async def test_stdout_closed_event_resets_state_and_invokes_callback(self) -> None:
        import overlay_manager

        mgr = overlay_manager.NativeOverlayManager()
        fake_proc = self._make_fake_process()
        fake_proc.stdout.feed_data(b'{"type":"ready"}\n')
        received_events: list[dict] = []

        async def _on_event(ev: dict) -> None:
            received_events.append(ev)

        with (
            patch.object(mgr, "is_available", return_value=True),
            patch.object(mgr, "ensure_binary_sync", return_value=Path("/tmp/fake-overlay")),
            patch.object(overlay_manager.asyncio, "create_subprocess_exec", new=AsyncMock(return_value=fake_proc)),
        ):
            ok, err = await mgr.open(initial_state={"click_through": True}, on_event=_on_event)
            self.assertTrue(ok)
            self.assertIsNone(err)
            self.assertTrue(mgr.is_open)
            self.assertTrue(mgr.click_through)

            fake_proc.stdout.feed_data(b'{"type":"closed"}\n')
            for _ in range(30):
                if any(e.get("type") == "closed" for e in received_events):
                    break
                await asyncio.sleep(0.01)

            self.assertFalse(mgr.is_open)
            self.assertFalse(mgr.click_through)
            self.assertEqual(received_events, [{"type": "closed"}])
            fake_proc._mark_exited()
            await mgr.close()


class TestWSOverlayBridge(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import server

        self._saved_globals = {
            "overlay_manager": server.overlay_manager,
            "model_state": server.model_state,
            "llm_state": server.llm_state,
            "active_asr_model_id": server.active_asr_model_id,
            "active_llm_model_id": server.active_llm_model_id,
        }
        server.connected_clients.clear()
        server.capturing_clients.clear()

    async def asyncTearDown(self) -> None:
        import server

        server.connected_clients.clear()
        server.capturing_clients.clear()
        for name, val in self._saved_globals.items():
            setattr(server, name, val)

    def test_status_payload_includes_additive_overlay_fields(self) -> None:
        import server

        fake_mgr = SimpleNamespace(
            is_available=lambda: True,
            is_open=True,
            click_through=True,
        )
        server.overlay_manager = fake_mgr
        server.model_state = "ready"
        server.llm_state = "ready"
        payload = server._status_payload()

        self.assertTrue(payload["native_overlay_available"])
        self.assertTrue(payload["overlay_open"])
        self.assertTrue(payload["overlay_click_through"])

    async def test_ws_overlay_open_update_close_and_prefs_broadcast(self) -> None:
        import server

        class _FakeOverlayMgr:
            def __init__(self) -> None:
                self.is_open = False
                self.click_through = False
                self.open_calls: list[dict] = []
                self.update_calls: list[dict] = []
                self.close_count = 0
                self.on_event = None

            def is_available(self) -> bool:
                return True

            async def open(self, initial_state=None, on_event=None):
                self.is_open = True
                self.click_through = bool((initial_state or {}).get("click_through", False))
                self.on_event = on_event
                self.open_calls.append(dict(initial_state or {}))
                return True, None

            async def update(self, state: dict) -> bool:
                if "click_through" in state:
                    self.click_through = bool(state["click_through"])
                self.update_calls.append(dict(state))
                return True

            async def close(self) -> None:
                self.is_open = False
                self.click_through = False
                self.close_count += 1

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                return [], None

            def reset(self, reset_clock: bool = True) -> None:
                pass

            def flush(self):
                return None

        fake_mgr = _FakeOverlayMgr()
        server.overlay_manager = fake_mgr
        server.model_state = "ready"
        server.llm_state = "ready"

        ws = _FakeWS()
        with patch.object(server, "AudioSegmenter", _FakeSeg):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            for _ in range(30):
                if any(m.get("type") == "status" for m in ws.sent):
                    break
                await asyncio.sleep(0.01)

            init_status = next(m for m in ws.sent if m.get("type") == "status")
            self.assertTrue(init_status["native_overlay_available"])
            self.assertFalse(init_status["overlay_open"])
            self.assertFalse(init_status["overlay_click_through"])

            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {
                            "type": "overlay_open",
                            "lines": [{"zh": "你好", "ja": "こんにちは", "state": "current"}],
                            "font_size": 28,
                            "show_ja": True,
                            "opacity_mode": "clear",
                            "click_through": False,
                        }
                    ),
                }
            )
            for _ in range(30):
                if any(m.get("type") == "overlay_status" and m.get("open") is True for m in ws.sent):
                    break
                await asyncio.sleep(0.01)

            open_status = next(m for m in ws.sent if m.get("type") == "overlay_status" and m.get("open") is True)
            self.assertEqual(open_status["mode"], "native")
            self.assertFalse(open_status["click_through"])
            self.assertEqual(len(fake_mgr.open_calls), 1)
            self.assertIsNotNone(fake_mgr.on_event)

            # Native overlay emits prefs -> server broadcasts overlay_prefs
            await fake_mgr.on_event({"type": "prefs", "font_size": 34, "show_ja": False, "opacity_mode": "dark"})
            prefs_msgs = [m for m in ws.sent if m.get("type") == "overlay_prefs"]
            self.assertEqual(
                prefs_msgs,
                [{"type": "overlay_prefs", "font_size": 34, "show_ja": False, "opacity_mode": "dark"}],
            )

            # overlay_update forwards state
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {
                            "type": "overlay_update",
                            "lines": [{"zh": "更新", "ja": "更新", "state": "live"}],
                            "click_through": True,
                        }
                    ),
                }
            )
            for _ in range(30):
                if fake_mgr.update_calls:
                    break
                await asyncio.sleep(0.01)
            self.assertTrue(fake_mgr.update_calls[0]["click_through"])

            # Native overlay emits closed -> server broadcasts overlay_status(open=False)
            await fake_mgr.on_event({"type": "closed"})
            closed_statuses = [m for m in ws.sent if m.get("type") == "overlay_status" and m.get("open") is False]
            self.assertGreaterEqual(len(closed_statuses), 1)

            # overlay_close closes manager and broadcasts overlay_status(open=False)
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "overlay_close"})})
            for _ in range(30):
                if fake_mgr.close_count >= 1:
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(fake_mgr.close_count, 1)

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)

    async def test_ws_overlay_open_failure_sends_error_status_for_fallback(self) -> None:
        import server

        class _FailingOverlayMgr:
            is_open = False
            click_through = False

            def is_available(self) -> bool:
                return True

            async def open(self, initial_state=None, on_event=None):
                return False, "compile failed"

            async def update(self, state: dict) -> bool:
                return False

            async def close(self) -> None:
                pass

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            def update_config(self, **_kw) -> None:
                pass

            def add_pcm(self, _data: bytes):
                return [], None

            def reset(self, reset_clock: bool = True) -> None:
                pass

            def flush(self):
                return None

        server.overlay_manager = _FailingOverlayMgr()
        server.model_state = "ready"
        server.llm_state = "ready"

        ws = _FakeWS()
        with patch.object(server, "AudioSegmenter", _FakeSeg):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            await ws.in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "overlay_open"})})
            for _ in range(30):
                if any(m.get("type") == "overlay_status" for m in ws.sent):
                    break
                await asyncio.sleep(0.01)

            err_status = next(m for m in ws.sent if m.get("type") == "overlay_status")
            self.assertFalse(err_status["open"])
            self.assertEqual(err_status["mode"], "native")
            self.assertFalse(err_status["click_through"])
            self.assertEqual(err_status["error"], "compile failed")

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)


class TestMultilingualAndDomainPresets(unittest.IsolatedAsyncioTestCase):
    def _extract_fn(self, html: str, fn_name: str) -> str:
        m = re.search(rf"(    (?:async\s+)?function\s+{fn_name}\s*\([^)]*\)\s*\{{.*?\n    \}})", html, re.DOTALL)
        self.assertIsNotNone(m, f"Could not extract {fn_name} from static/index.html")
        return m.group(1)

    def _run_jsc_snippet(self, script_body: str) -> dict:
        self.assertTrue(JSC_PATH.exists(), f"jsc not found at {JSC_PATH}")
        tmp_js = Path("/tmp/jp_test.multilang_ui.js")
        try:
            tmp_js.write_text(script_body, encoding="utf-8")
            proc = subprocess.run(
                [str(JSC_PATH), str(tmp_js)],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            return json.loads(proc.stdout.strip())
        finally:
            _cleanup_jp_tmp(tmp_js)

    async def asyncSetUp(self) -> None:
        import server

        self._saved_globals = {
            "asr_backend": server.asr_backend,
            "active_asr_model_id": server.active_asr_model_id,
            "asr_model": server.asr_model,
            "_asr_load_generation": server._asr_load_generation,
            "model_state": server.model_state,
            "active_llm_model_id": server.active_llm_model_id,
            "llm_state": server.llm_state,
            "llm_model": server.llm_model,
            "llm_tokenizer": server.llm_tokenizer,
            "llm_system_cache": server.llm_system_cache,
            "llm_system_prefix_tokens": server.llm_system_prefix_tokens,
            "llm_system_prompt_key": server.llm_system_prompt_key,
            "_whisperkit_sync_client": server._whisperkit_sync_client,
        }

    async def asyncTearDown(self) -> None:
        import server

        for name, val in self._saved_globals.items():
            setattr(server, name, val)

    async def test_source_languages_and_domain_presets_catalog_and_health(self) -> None:
        import httpx
        import server

        expected_codes = [
            "ja", "auto", "en", "ko", "zh", "fr", "de",
            "es", "it", "pt", "nl", "pl", "el", "ar", "vi",
        ]
        self.assertEqual([entry["code"] for entry in server.SOURCE_LANGUAGES], expected_codes)
        self.assertEqual(server.ALLOWED_SOURCE_LANGUAGES, set(expected_codes))
        self.assertEqual(
            server.DOMAIN_PRESETS,
            [
                {"id": "casual", "label": "Casual / Livestream / Variety", "pause_sec": 0.50, "max_chunk_sec": 6.0},
                {"id": "drama", "label": "Drama / Film", "pause_sec": 0.65, "max_chunk_sec": 7.0},
                {"id": "meeting", "label": "Meeting / Lecture", "pause_sec": 0.60, "max_chunk_sec": 8.5},
            ],
        )
        self.assertEqual(server.ALLOWED_DOMAIN_PRESETS, {"casual", "drama", "meeting"})

        status = server._status_payload()
        self.assertEqual(status["source_languages"], server.SOURCE_LANGUAGES)
        self.assertEqual(status["domain_presets"], server.DOMAIN_PRESETS)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app),
            base_url="http://testserver",
        ) as client:
            health_resp = await client.get("/health")
            self.assertEqual(health_resp.status_code, 200)
            health_data = health_resp.json()
            self.assertEqual(health_data["source_languages"], server.SOURCE_LANGUAGES)
            self.assertEqual(health_data["domain_presets"], server.DOMAIN_PRESETS)

            # /memory must stay strictly 9 keys
            mem_resp = await client.get("/memory")
            self.assertEqual(mem_resp.status_code, 200)
            self.assertEqual(len(mem_resp.json()), 9)

            # CORS preflight allows localhost and chrome-extension:// origins
            cors_ext = await client.options(
                "/health",
                headers={
                    "Origin": "chrome-extension://abcdefghijklmnop",
                    "Access-Control-Request-Method": "GET",
                },
            )
            self.assertEqual(cors_ext.headers.get("access-control-allow-origin"), "chrome-extension://abcdefghijklmnop")

            cors_local = await client.options(
                "/health",
                headers={
                    "Origin": "http://127.0.0.1:8765",
                    "Access-Control-Request-Method": "GET",
                },
            )
            self.assertEqual(cors_local.headers.get("access-control-allow-origin"), "http://127.0.0.1:8765")

            cors_evil = await client.options(
                "/health",
                headers={
                    "Origin": "https://evil.example",
                    "Access-Control-Request-Method": "GET",
                },
            )
            self.assertIsNone(cors_evil.headers.get("access-control-allow-origin"))

    async def test_translation_system_prompt_multilang_and_presets(self) -> None:
        import server

        # Exact backward-compatible prompt for default ("ja", "casual")
        self.assertIs(
            server.get_translation_system_prompt("ja", "casual"),
            server.TRANSLATION_SYSTEM_PROMPT,
        )

        zh_meeting = server.get_translation_system_prompt("zh", "meeting")
        self.assertIn("繁體中文", zh_meeting)
        self.assertIn("嚴禁簡體字", zh_meeting)
        self.assertIn("meetings", zh_meeting.lower())

        en_drama = server.get_translation_system_prompt("en", "drama")
        self.assertIn("English", en_drama)
        self.assertIn("dramas", en_drama.lower())

        auto_casual = server.get_translation_system_prompt("auto", "casual")
        self.assertIn("spoken dialogue in any language", auto_casual)

        # Prompt KV cache rebuilds on (source_lang, domain_preset) change & preserves test-injected cache
        class _FakeTok:
            bos_token = None

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return f"SYS:{messages[0]['content']}|USER:{messages[-1]['content']}"

            def encode(self, text, add_special_tokens=True):
                return [ord(c) for c in text]

        server.llm_model = object()
        server.llm_tokenizer = _FakeTok()
        server.llm_state = "ready"
        server.llm_system_cache = ["injected-cache"]
        server.llm_system_prefix_tokens = [ord(c) for c in "SYS:" + server.TRANSLATION_SYSTEM_PROMPT]
        server.llm_system_prompt_key = None

        build_calls: list[str] = []

        def _fake_build_cache(_model, _tokenizer, system_prompt=None):
            build_calls.append(system_prompt)
            return [f"cache:{len(build_calls)}"], [1, 2, 3]

        with (
            patch.object(server, "_build_system_prompt_cache", side_effect=_fake_build_cache),
            patch.object(
                server.mlx_lm,
                "stream_generate",
                side_effect=lambda *_a, **_kw: iter([SimpleNamespace(text="翻譯結果")]),
            ),
            patch.object(server.mx, "get_cache_memory", return_value=0),
        ):
            # Unit-test-injected cache (llm_system_prompt_key=None) preserved for ("ja", "casual")
            out_ja = await server._translate_local_streaming("こんにちは", [], source_lang="ja", domain_preset="casual")
            self.assertEqual(out_ja, "翻譯結果")
            self.assertEqual(build_calls, [])

            # Switching to ("en", "drama") triggers cache rebuild with the English drama prompt
            out_en = await server._translate_local_streaming("Hello", [], source_lang="en", domain_preset="drama")
            self.assertEqual(out_en, "翻譯結果")
            self.assertEqual(len(build_calls), 1)
            self.assertEqual(build_calls[0], en_drama)
            self.assertEqual(server.llm_system_prompt_key, ("en", "drama"))

            # Subsequent call with ("en", "drama") reuses rebuilt cache without another rebuild
            await server._translate_local_streaming("World", [], source_lang="en", domain_preset="drama")
            self.assertEqual(len(build_calls), 1)

        # _unload_llm_sync resets llm_system_prompt_key
        with patch.object(server.mx, "clear_cache"):
            server._unload_llm_sync()
        self.assertIsNone(server.llm_system_prompt_key)

    def test_multilang_clause_detection_and_joining(self) -> None:
        import server

        # Japanese delegates to _is_incomplete_ja_clause
        self.assertTrue(server._is_incomplete_clause("今日は天気がいいので", source_lang="ja"))
        self.assertFalse(server._is_incomplete_clause("おはようございます。", source_lang="ja"))

        # Korean
        self.assertTrue(server._is_incomplete_clause("오늘 공부해서", source_lang="ko"))
        self.assertTrue(server._is_incomplete_clause("조금 어려운데", source_lang="ko"))
        self.assertTrue(server._is_incomplete_clause("어제,", source_lang="ko"))
        self.assertTrue(server._is_incomplete_clause("잠깐", source_lang="ko"))
        self.assertTrue(server._is_incomplete_clause("근데", source_lang="ko"))
        self.assertFalse(server._is_incomplete_clause("좋네", source_lang="ko"))
        self.assertFalse(server._is_incomplete_clause("좋아요", source_lang="ko"))
        self.assertFalse(server._is_incomplete_clause("오늘 날씨가 좋아요.", source_lang="ko"))

        # Chinese
        self.assertTrue(server._is_incomplete_clause("我覺得不錯但是", source_lang="zh"))
        self.assertTrue(server._is_incomplete_clause("今天天氣很好，", source_lang="zh"))
        self.assertFalse(server._is_incomplete_clause("今天天氣很好。", source_lang="zh"))

        # English / Latin / Auto
        self.assertTrue(server._is_incomplete_clause("We went to the store and", source_lang="en"))
        self.assertTrue(server._is_incomplete_clause("Actually,", source_lang="en"))
        self.assertTrue(server._is_incomplete_clause("C'est bien mais...", source_lang="fr"))
        self.assertFalse(server._is_incomplete_clause("We went to the store.", source_lang="en"))
        self.assertFalse(server._is_incomplete_clause("Sounds good to me", source_lang="en"))

        # Clause joining
        self.assertEqual(server._join_clauses("今日は", "いい天気", source_lang="ja"), "今日はいい天気")
        self.assertEqual(server._join_clauses("今天", "很好", source_lang="zh"), "今天很好")
        self.assertEqual(server._join_clauses("Hello", "world", source_lang="en"), "Hello world")
        self.assertEqual(server._join_clauses("오늘 날씨가", "좋네요", source_lang="ko"), "오늘 날씨가 좋네요")
        self.assertEqual(server._join_clauses("日本語", "です", source_lang="auto"), "日本語です")

    def test_transcribe_ja_passes_source_lang_to_cohere_and_whisper(self) -> None:
        import server

        audio_loud = np.ones(16000, dtype=np.float32) * 0.05
        audio_quiet = np.ones(16000, dtype=np.float32) * 0.008

        # 1) Cohere passes source_lang and applies multilingual hallucination filtering
        server.asr_backend = "mlx"
        server.active_asr_model_id = "mlx-community/cohere-transcribe-2.0-nano-8bit"
        fake_cohere = MagicMock()
        fake_cohere.generate.return_value = SimpleNamespace(text="Thank you for watching.")
        server.asr_model = fake_cohere

        with patch.object(server.mx, "get_cache_memory", return_value=0):
            self.assertEqual(server.transcribe_ja(audio_quiet, source_lang="en"), "")
            self.assertEqual(server.transcribe_ja(audio_loud, source_lang="en"), "Thank you for watching.")
            _, kw = fake_cohere.generate.call_args
            self.assertEqual(kw["language"], "en")
            self.assertEqual(kw["transcript_mode"], "clean")
            self.assertFalse(kw["word_timestamps"])

            server.transcribe_ja(audio_loud, source_lang="auto")
            self.assertEqual(fake_cohere.generate.call_args[1]["language"], "auto")

        # 2) MLX Whisper sets language when != "auto", omits when == "auto"
        server.active_asr_model_id = "mlx-community/whisper-large-v3-turbo"
        with patch.object(
            server.mlx_whisper,
            "transcribe",
            return_value={"segments": [{"text": "안녕하세요.", "no_speech_prob": 0.05, "avg_logprob": -0.2, "compression_ratio": 1.0}]},
        ) as mock_whisper:
            out_ko = server.transcribe_ja(audio_loud, source_lang="ko")
            self.assertEqual(out_ko, "안녕하세요.")
            self.assertEqual(mock_whisper.call_args[1]["language"], "ko")

            server.transcribe_ja(audio_loud, source_lang="auto")
            self.assertNotIn("language", mock_whisper.call_args[1])

        # 3) WhisperKit sends language != "auto" and omits "auto"
        server.asr_backend = "whisperkit"
        posted_data: list[dict] = []

        class _FakeWkClient:
            def post(self, _path, files=None, data=None):
                posted_data.append(dict(data or {}))
                return SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: {"text": "Hello", "segments": []},
                )

        server._whisperkit_sync_client = _FakeWkClient()
        self.assertEqual(server.transcribe_ja(audio_loud, source_lang="en"), "Hello")
        self.assertEqual(posted_data[-1]["language"], "en")
        self.assertEqual(server.transcribe_ja(audio_loud, source_lang="auto"), "Hello")
        self.assertNotIn("language", posted_data[-1])

        # 4) Legacy 2-arg monkeypatched transcribe_ja works safely via _transcribe_ja_for_gen
        seen_legacy: list[tuple] = []

        def _legacy_transcribe(audio, initial_prompt=None):
            seen_legacy.append((audio.size, initial_prompt))
            return "legacy"

        with patch.object(server, "transcribe_ja", side_effect=_legacy_transcribe):
            res = server._transcribe_ja_for_gen(audio_loud, "ctx", server._asr_load_generation, source_lang="en")
        self.assertEqual(res, "legacy")
        self.assertEqual(seen_legacy, [(16000, "ctx")])

    async def test_ws_config_source_lang_and_domain_preset_propagation(self) -> None:
        import server

        class _FakeWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self.in_q: asyncio.Queue = asyncio.Queue()

            async def accept(self) -> None:
                pass

            async def send_json(self, data: dict) -> None:
                self.sent.append(data)

            async def receive(self) -> dict:
                return await self.in_q.get()

        class _FakeSeg:
            def __init__(self) -> None:
                self.generation = 0
                self.calls = 0
                self.updated_configs: list[tuple] = []

            def update_config(self, pause_sec=None, max_chunk_sec=None) -> None:
                self.updated_configs.append((pause_sec, max_chunk_sec))

            def add_pcm(self, _data: bytes):
                self.generation += 1
                self.calls += 1
                return [
                    server.SegmentOutput(
                        audio=np.ones(16000, dtype=np.float32) * 0.1,
                        elapsed_sec=float(self.calls * 1.5),
                        generation=self.generation,
                        duration_sec=1.0,
                    )
                ], None

            def flush(self):
                return None

        asr_calls: list[str] = []
        asr_outputs = [
            "Hello and",
            "welcome to the stream.",
        ]

        def _fake_transcribe(_audio, initial_prompt=None, source_lang="ja"):
            asr_calls.append(source_lang)
            return asr_outputs[len(asr_calls) - 1]

        mt_calls: list[tuple[str, str, str]] = []

        async def _fake_local(text, _ctx, on_delta=None, cancel_event=None, max_turns=None, source_lang="ja", domain_preset="casual"):
            mt_calls.append((text, source_lang, domain_preset))
            return f"繁中:{text}"

        server.model_state = "ready"
        server.llm_state = "ready"
        server.llm_model = object()
        server.llm_tokenizer = object()
        server.active_llm_model_id = "mlx-community/Qwen3-4B-Instruct-2507-4bit"

        ws = _FakeWS()
        server.model_state = "ready"
        server.llm_state = "ready"
        server.llm_model = object()
        server.llm_tokenizer = object()
        server.active_llm_model_id = "mlx-community/Qwen3-14B-4bit"

        ws = _FakeWS()
        max_lag_sim_sec = 0.0
        with (
            patch.object(server, "AudioSegmenter", _FakeSeg),
            patch.object(server, "transcribe_ja", side_effect=_fake_transcribe),
            patch.object(server, "_translate_local_streaming", side_effect=_fake_local),
        ):
            ep_task = asyncio.create_task(server.websocket_endpoint(ws))
            await ws.in_q.put(
                {
                    "type": "websocket.receive",
                    "text": json.dumps(
                        {
                            "type": "config",
                            "engine": "local",
                            "source_lang": "en",
                            "domain_preset": "drama",
                            "clause_refinement": True,
                        }
                    ),
                }
            )
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.05)
            await ws.in_q.put({"type": "websocket.receive", "bytes": b"\x00\x01"})
            await asyncio.sleep(0.08)

            await ws.in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(ep_task, timeout=2.0)

        self.assertEqual(asr_calls, ["en", "en"])
        self.assertEqual(
            mt_calls,
            [
                ("Hello and", "en", "drama"),
                ("Hello and welcome to the stream.", "en", "drama"),
            ],
        )
        finals = [m for m in ws.sent if m.get("type") == "final"]
        final_jas = [m for m in ws.sent if m.get("type") == "final_ja"]
        self.assertEqual(len(finals), 2)
        self.assertEqual(len(final_jas), 2)
        self.assertTrue(all(m.get("source_lang") == "en" for m in finals + final_jas))
        self.assertEqual(finals[1]["ja"], "Hello and welcome to the stream.")
        self.assertIsNotNone(finals[1]["replaces_id"])

        # Verify UI controls & JS persistence/config serialization in static/index.html
        html = HTML_PATH.read_text(encoding="utf-8")
        self.assertIn('id="sourceLangSelect"', html)
        self.assertIn('id="domainPresetSelect"', html)

        fns = "\n".join(
            self._extract_fn(html, fn)
            for fn in (
                "shortAsrModelName",
                "shortLocalModelName",
                "clampNum",
                "syncSettingsUI",
                "loadSettings",
                "saveSettings",
                "populateSourceLanguages",
                "populateDomainPresets",
                "sendConfig",
                "onSettingChanged",
            )
        )
        js_script = f"""
        const LEGACY_SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v1";
        const PREV_SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v2";
        const SETTINGS_STORAGE_KEY = "jp_live_translator_settings_v3";
        const ALLOWED_ENGINES = new Set(["local", "gemini"]);
        const DEFAULT_ASR_MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit";
        const ALLOWED_ASR_MODELS = new Set([
          "mlx-community/cohere-transcribe-2.0-8bit",
          "mlx-community/cohere-transcribe-2.0-nano-8bit",
          "mlx-community/whisper-large-v3-turbo",
        ]);
        const DEFAULT_LOCAL_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit";
        const ALLOWED_LOCAL_MODELS = new Set([
          "mlx-community/Qwen3-4B-Instruct-2507-4bit",
          "mlx-community/Qwen3.5-9B-4bit",
          "mlx-community/Qwen3-14B-4bit",
        ]);
        const ALLOWED_GEMINI_MODELS = new Set(["gemini-2.5-flash", "gemini-2.5-flash-lite"]);
        const DEFAULT_PAUSE_SEC = 0.50;
        const DEFAULT_MAX_CHUNK_SEC = 6.0;
        const DEFAULT_SOURCE_LANG = "ja";
        const ALLOWED_SOURCE_LANGUAGES = new Set(["ja", "auto", "en", "ko", "zh"]);
        const DEFAULT_DOMAIN_PRESET = "casual";
        const DOMAIN_PRESETS = {{
          casual: {{ pause_sec: 0.50, max_chunk_sec: 6.0 }},
          drama: {{ pause_sec: 0.65, max_chunk_sec: 7.0 }},
          meeting: {{ pause_sec: 0.60, max_chunk_sec: 8.5 }},
        }};
        const ALLOWED_DOMAIN_PRESETS = new Set(Object.keys(DOMAIN_PRESETS));

        let asrBackend = "mlx";
        let hasSavedAsrModel = false;
        const store = {{}};
        const localStorage = {{
          getItem(k) {{ return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null; }},
          setItem(k, v) {{ store[k] = String(v); }}
        }};
        const sent = [];
        const WebSocket = {{ OPEN: 1 }};
        const ws = {{ readyState: 1, send(s) {{ sent.push(JSON.parse(s)); }} }};
        function updateStatusUI() {{}}

        const sourceLangSelect = {{ value: "ja" }};
        const domainPresetSelect = {{ value: "casual" }};
        const asrModelField = {{ style: {{ display: "flex" }} }};
        const asrModelSelect = {{ value: DEFAULT_ASR_MODEL }};
        const engineSelect = {{ value: "local" }};
        const localModelSelect = {{ value: DEFAULT_LOCAL_MODEL }};
        const geminiModelSelect = {{ value: "gemini-2.5-flash" }};
        const geminiKeyInput = {{ value: "" }};
        const localModelField = {{ style: {{ display: "flex" }} }};
        const geminiModelField = {{ style: {{ display: "none" }} }};
        const geminiKeyField = {{ style: {{ display: "none" }} }};
        const pauseSlider = {{ value: "0.50" }};
        const pauseVal = {{ textContent: "" }};
        const maxChunkSlider = {{ value: "6.0" }};
        const maxChunkVal = {{ textContent: "" }};
        const clauseRefinementCheck = {{ checked: true }};

        {fns}

        loadSettings();
        sourceLangSelect.value = "ko";
        domainPresetSelect.value = "meeting";
        onSettingChanged({{ target: domainPresetSelect }});
        const afterPreset = {{
          pause: pauseSlider.value,
          maxChunk: maxChunkSlider.value,
          sentCfg: sent[sent.length - 1],
          saved: JSON.parse(store[SETTINGS_STORAGE_KEY]),
        }};
        sourceLangSelect.value = "ja";
        domainPresetSelect.value = "casual";
        loadSettings();
        print(JSON.stringify({{
          afterPreset,
          reloadedLang: sourceLangSelect.value,
          reloadedPreset: domainPresetSelect.value,
        }}));
        """
        js_res = self._run_jsc_snippet(js_script)
        self.assertEqual(js_res["afterPreset"]["pause"], "0.60")
        self.assertEqual(js_res["afterPreset"]["maxChunk"], "8.5")
        self.assertEqual(js_res["afterPreset"]["sentCfg"]["source_lang"], "ko")
        self.assertEqual(js_res["afterPreset"]["sentCfg"]["domain_preset"], "meeting")
        self.assertEqual(js_res["afterPreset"]["saved"]["source_lang"], "ko")
        self.assertEqual(js_res["afterPreset"]["saved"]["domain_preset"], "meeting")
        self.assertEqual(js_res["reloadedLang"], "ko")
        self.assertEqual(js_res["reloadedPreset"], "meeting")


class TestAsrSafeguards(unittest.TestCase):
    def test_compute_asr_max_tokens_and_repetitive_vocalization(self) -> None:
        import server

        self.assertEqual(server._compute_asr_max_tokens(0), 64)
        self.assertEqual(server._compute_asr_max_tokens(server.SAMPLE_RATE), 64)
        self.assertEqual(server._compute_asr_max_tokens(6 * server.SAMPLE_RATE), 144)
        self.assertEqual(server._compute_asr_max_tokens(15 * server.SAMPLE_RATE), 256)

        for bad in (
            "ああああああああ",
            "ああああああああああ",
            "んんんんんんんん",
            "はあはあはあはあはあはあ",
            "あーあーあーあーあーあー",
        ):
            self.assertTrue(server._is_repetitive_vocalization(bad), f"Expected True for {bad!r}")

        for good in (
            "おはようございます。",
            "そうそうそう",
            "うんうん",
            "あ、なるほど",
            "えっと、そうですね。",
        ):
            self.assertFalse(server._is_repetitive_vocalization(good), f"Expected False for {good!r}")


if __name__ == "__main__":
    unittest.main()
