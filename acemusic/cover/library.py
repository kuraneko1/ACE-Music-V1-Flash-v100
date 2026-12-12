"""Covers: songs uploaded to the library, and their musical scores from SheetSage2.

SheetSage2 (``m-a-p/SheetSage2``, CC BY-NC 4.0) is not part of this package. The user
installs it into a folder of its own, with its own Python environment, and names that folder
on the page. ``sheetsage2_runner.py`` runs in a separate process in that environment, so
its dependencies never meet this package's.
"""

import atexit
from collections import deque
from fractions import Fraction
import io
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
import weakref

import numpy as np
from scipy.signal import resample_poly
import soundfile

from .. import settings
from ..host.encoding import child_environment
from ..timeline import SAMPLE_RATE

RUNNER = Path(__file__).with_name("sheetsage2_runner.py")
PERSISTENT_MIN_VRAM_GIB = 20.0
_ACTIVE_WORKERS: weakref.WeakSet = weakref.WeakSet()


def _shutdown_all_workers():
    for instance in list(_ACTIVE_WORKERS):
        try:
            instance.close()
        except Exception:
            pass


atexit.register(_shutdown_all_workers)


def _idle_timeout_sec() -> float:
    raw = os.environ.get("ACEMUSIC_SHEETSAGE2_IDLE_SEC", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return 90.0


def _gpu_vram_gib() -> float:
    """Total VRAM in GiB of the active CUDA device, or 0.0 if unavailable."""
    # Do not create a CUDA context in the coordinator just to query worker memory.
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip().lower() in ("", "-1", "none"):
        return 0.0
    try:
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            cmd = [nvidia_smi]
            if vis:
                first_id = vis.split(",")[0].strip()
                if first_id:
                    cmd.extend(["--id", first_id])
            cmd.extend(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
            if out.returncode == 0 and out.stdout.strip():
                return float(out.stdout.strip().splitlines()[0].strip()) / 1024.0
    except Exception:
        pass
    return 0.0


def _should_persist() -> bool:
    """Use a resident --serve worker when VRAM >= 20 GiB unless overridden."""
    if _idle_timeout_sec() <= 0:
        return False
    flag = os.environ.get("ACEMUSIC_SHEETSAGE2_PERSISTENT", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    if flag in ("0", "false", "no", "off"):
        return False
    return _gpu_vram_gib() >= PERSISTENT_MIN_VRAM_GIB


def _parse_transcribe_args(arguments):
    """Extract a --serve JSON request dict from CLI arguments, or None for one-shot."""
    args = [str(a) for a in arguments]
    if "--check" in args:
        return None
    audio = out = None
    melody_only = False
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--audio" and i + 1 < len(args):
            audio, i = args[i + 1], i + 2
        elif tok == "--out" and i + 1 < len(args):
            out, i = args[i + 1], i + 2
        elif tok == "--melody-only":
            melody_only, i = True, i + 1
        else:
            return None
    if audio is None or out is None:
        return None
    return {"audio": audio, "out": out, "melody_only": melody_only}


def _worker_env() -> dict:
    return {k: v for k, v in child_environment().items() if k not in ("PYTHONPATH", "PYTHONHOME")}


def read_tags(data: bytes) -> dict:
    """Title, description and lyrics written in an audio file's own tags; missing ones are empty.

    tinytag reads ID3, MP4, Vorbis/FLAC, Opus, WAV and AIFF tags from the bytes themselves, so a
    file whose extension does not match its container still works. Lyrics are the "lyrics" tag
    (MP4, Vorbis) or ID3's unsynchronised lyrics frame ("uslt"); the description is the comment.
    """
    from tinytag import TinyTag

    try:
        tag = TinyTag.get(file_obj=io.BytesIO(data))
    except Exception:
        return {"title": "", "caption": "", "lyrics": ""}

    def first(*values):
        for value in values:
            value = value[0] if isinstance(value, list) and value else value
            if isinstance(value, str) and value.strip():
                return value.replace("\r\n", "\n").replace("\r", "\n").strip()
        return ""

    other = tag.other or {}
    return {
        "title": first(tag.title),
        "caption": first(tag.comment, other.get("description")),
        "lyrics": first(other.get("lyrics"), other.get("uslt")),
    }


def decode_audio(data: bytes) -> np.ndarray:
    """An uploaded audio file as 48 kHz stereo float32, the form the player streams.

    libsndfile reads WAV, FLAC, MP3 and Ogg; other formats (M4A/AAC) go through FFmpeg.
    """
    try:
        audio, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except soundfile.LibsndfileError:
        if not shutil.which("ffmpeg"):
            raise ValueError("This audio format needs FFmpeg; install it, or upload WAV, FLAC or MP3")
        # Files, not pipes: an M4A keeps its index at the end, which FFmpeg cannot seek to in a pipe.
        with TemporaryDirectory() as temp:
            source, decoded = Path(temp) / "upload", Path(temp) / "upload.wav"
            source.write_bytes(data)
            done = subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-i", str(source), "-vn", str(decoded)], capture_output=True
            )
            if done.returncode != 0:
                raise ValueError("The file could not be read as audio")
            audio, rate = soundfile.read(str(decoded), dtype="float32", always_2d=True)
    if not len(audio):
        raise ValueError("The audio file is empty")
    audio = np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio[:, :2]
    if rate != SAMPLE_RATE:
        ratio = Fraction(SAMPLE_RATE, rate).limit_denominator(1000)
        audio = resample_poly(audio, ratio.numerator, ratio.denominator, axis=0).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


class NotInstalled(ValueError):
    """SheetSage2 has not been installed, or its folder does not work."""


def environment_python(folder: Path) -> Path:
    """The Python of the environment the install guide creates inside the folder."""
    if platform.system() == "Windows":
        return folder / ".venv" / "Scripts" / "python.exe"
    return folder / ".venv" / "bin" / "python"


class SheetSage2:
    """The user's SheetSage2 installation: where it is, whether it works, and transcription."""

    def __init__(self):
        self.lock = Lock()  # one transcription at a time
        self.checked = None  # the last check of the saved folder
        self._worker_lock = Lock()
        self._worker_proc = None
        self._worker_folder = None
        self._worker_stderr = deque(maxlen=40)
        _ACTIVE_WORKERS.add(self)

    def _stop_worker_locked(self):
        proc = self._worker_proc
        self._worker_proc = None
        self._worker_folder = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write('{"op": "shutdown"}\n')
                    proc.stdin.flush()
                except OSError:
                    pass
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def close(self):
        """Shut down the resident SheetSage2 worker, if running."""
        with self._worker_lock:
            self._stop_worker_locked()

    def _start_worker_locked(self, folder: Path, python: Path):
        self._stop_worker_locked()
        buf = deque(maxlen=40)
        self._worker_stderr = buf
        proc = subprocess.Popen(
            [str(python), str(RUNNER), "--root", str(folder), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=_worker_env(),
        )

        def _drain_stderr(stream, target):
            try:
                for line in stream:
                    text = line.strip()
                    if text:
                        target.append(text)
            except (OSError, ValueError):
                pass

        Thread(target=_drain_stderr, args=(proc.stderr, buf), daemon=True).start()
        self._worker_proc = proc
        self._worker_folder = folder.resolve()
        return proc

    def folder(self):
        value = settings.saved().get("sheetsage2")
        return Path(value) if value else None

    def _run_persistent(self, folder: Path, python: Path, request: dict):
        """Send one transcription request to a resident --serve worker, restarting if dead/timed out."""
        resolved = folder.resolve()
        payload = json.dumps(request, ensure_ascii=False) + "\n"
        with self._worker_lock:
            for _attempt in range(2):
                proc = self._worker_proc
                reused = proc is not None and proc.poll() is None and self._worker_folder == resolved
                if not reused:
                    proc = self._start_worker_locked(folder, python)
                try:
                    proc.stdin.write(payload)
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                except OSError:
                    line = ""
                if not line:
                    tail = list(self._worker_stderr)
                    self._stop_worker_locked()
                    if reused:
                        continue
                    raise RuntimeError("SheetSage2: " + " ".join(tail[-3:]) if tail else "SheetSage2 did not start")
                try:
                    response = json.loads(line)
                    if not isinstance(response, dict) or not ("abc" in response or "error" in response):
                        raise ValueError("invalid response")
                except ValueError:
                    tail = list(self._worker_stderr)
                    self._stop_worker_locked()
                    if reused:
                        continue
                    raise RuntimeError("SheetSage2: " + " ".join(tail[-3:]) if tail else "SheetSage2: invalid response")
                if "error" in response:
                    self._stop_worker_locked()
                    raise RuntimeError(f"SheetSage2: {response['error']}")
                return response
        raise RuntimeError("SheetSage2 worker failed to respond")

    def run(self, folder: Path, *arguments):
        """Run the runner in the folder's environment and return its JSON result."""
        python = environment_python(folder)
        if not python.is_file():
            raise ValueError(f"No Python environment at {python}; create it as the guide shows")
        request = _parse_transcribe_args(arguments)
        if request is not None and _should_persist():
            return self._run_persistent(folder, python, request)
        with TemporaryDirectory() as temp:
            result = Path(temp) / "result.json"
            done = subprocess.run(
                [str(python), str(RUNNER), "--root", str(folder), "--result", str(result), *arguments],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_worker_env(),
            )
            if done.returncode != 0 or not result.is_file():
                # The last lines of SheetSage2's own error are what the user needs to see.
                lines = (done.stderr or done.stdout).strip().splitlines()
                raise RuntimeError("SheetSage2: " + " ".join(lines[-3:]) if lines else "SheetSage2 did not start")
            return json.loads(result.read_text(encoding="utf-8"))

    def status(self):
        """What the page shows: the saved folder and the result of checking it."""
        folder = self.folder()
        if folder is None:
            return {"ready": False, "folder": None, "python": None}
        if self.checked is None or self.checked.get("folder") != str(folder):
            self.check(folder)
        return self.checked

    def check(self, folder: Path):
        """Check a folder by running the runner in it, and remember the folder when it works."""
        folder = folder.expanduser().resolve()
        state = {"folder": str(folder), "python": str(environment_python(folder))}
        try:
            report = self.run(folder, "--check")
            state.update(report, ready=bool(report.get("ok")))
            if not state["ready"]:
                state["error"] = "Missing " + ", ".join(report.get("missing", []))
        except (ValueError, RuntimeError, OSError) as error:
            state.update(ready=False, error=str(error))
        if state["ready"]:
            settings.update(sheetsage2=str(folder))
        self.checked = state
        return state

    def transcribe(self, audio: Path, out: Path):
        """Score of one song: ``{"abc", "seconds", "warnings", ...}``."""
        folder = self.folder()
        if folder is None or not self.status().get("ready"):
            raise NotInstalled("Install SheetSage2 first")
        with self.lock:
            result = self.run(folder, "--audio", str(audio), "--out", str(out))
        if result.get("abc_error") or not result.get("abc"):
            raise ValueError(f"SheetSage2 wrote no score: {result.get('abc_error') or 'no ABC'}")
        return result
