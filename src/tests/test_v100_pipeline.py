"""Regression tests for chunked export and the isolated transcription worker."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from unittest.mock import patch

import numpy as np

from acemusic import audio_output as out
from acemusic.cover import library
from acemusic.engine import Executor


class ExportTests(unittest.TestCase):
    def test_parallel_ranges_and_ordered_export_match_single_filter(self):
        samples = np.random.default_rng(42).normal(size=(5 * out.RATE + 37, 2)).astype(np.float32)
        gain = np.float32(0.77)
        expected = out.soft_clip(samples * gain)
        for workers in (1, 3):
            with self.subTest(workers=workers), patch.object(out, "WORKERS", workers):
                chunks = list(out._iter_processed_chunks(samples, gain))
                np.testing.assert_array_equal(np.concatenate(chunks), expected)
                np.testing.assert_array_equal(
                    out.processed_range(samples, 79, len(samples) - 101, gain), expected[79:-101]
                )

    def test_gain_invalidated_when_recording_replaced_at_same_length(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            song = root / "track"
            song.mkdir()
            recording = song / "audio.f32"
            samples = np.full((256, 2), 0.1, dtype="<f4")
            samples.tofile(recording)
            executor = Executor.__new__(Executor)
            executor.root = root
            executor._track_gain_cache = {}
            executor._track_gain_lock = Lock()
            request = {
                "id": "track",
                "file": "slice.f32",
                "samples": len(samples),
                "start": 0,
                "end": 100,
                "track": True,
            }
            with patch.object(out, "track_gain", side_effect=[0.5, 0.25]) as gain:
                executor.media("pcm", request)
                executor.media("pcm", request)
                self.assertEqual(gain.call_count, 1)
                (samples * 2).tofile(song / "new.f32")
                (song / "new.f32").replace(recording)
                executor.media("pcm", request)
                self.assertEqual(gain.call_count, 2)


class CoverWorkerTests(unittest.TestCase):
    def test_hidden_devices_cannot_enable_automatic_persistence(self):
        for visible in ("", "-1", "none"):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visible, "ACEMUSIC_SHEETSAGE2_PERSISTENT": ""}):
                self.assertFalse(library._should_persist())

    def test_worker_reuse_restart_and_close(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            runner = folder / "worker.py"
            runner.write_text(
                "import json, sys, os\n"
                "first = True\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line)\n"
                "    if req.get('op') == 'shutdown': break\n"
                "    if not first and req['audio'] == 'bad': print('[]', flush=True); continue\n"
                "    first = False\n"
                "    print(json.dumps({'abc': req['audio'], 'pid': os.getpid()}), flush=True)\n",
                encoding="utf-8",
            )
            with (
                patch.object(library, "RUNNER", runner),
                patch.object(library, "environment_python", return_value=Path(sys.executable)),
                patch.object(library, "_should_persist", return_value=True),
            ):
                worker = library.SheetSage2()
                self.addCleanup(worker.close)

                def run(song):
                    return worker.run(folder, "--audio", song, "--out", tmp)

                first = run("音楽.flac")
                self.assertEqual(first["abc"], "音楽.flac")
                self.assertEqual(first["pid"], run("two")["pid"])
                # A malformed reply from a reused worker gets one retry in a fresh process.
                broken = worker._worker_proc
                self.assertEqual(run("bad")["abc"], "bad")
                self.assertIsNotNone(broken.poll())
                old = worker._worker_proc
                old.terminate()
                old.wait(timeout=5)
                self.assertEqual(run("three")["abc"], "three")
                current = worker._worker_proc
                self.assertIsNot(current, old)
                worker.close()
                self.assertIsNotNone(current.poll())
