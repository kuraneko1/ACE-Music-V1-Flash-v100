"""Run SheetSage2 on one song for a cover, with SheetSage2's own Python.

ACE Music V1 Flash does not import SheetSage2: it runs this file with the Python of the
environment the user installed SheetSage2 into, so the two sets of dependencies never meet.
The file uses nothing from this repository.

The SheetSage2 folder holds ``SheetSage2/`` (from ``m-a-p/SheetSage2``) and, when the user
downloaded it there, ``MERT-v2-FullSong/`` (its encoder, ``m-a-p/MERT-v2-FullSong``);
otherwise SheetSage2 finds the encoder in the Hugging Face cache.

    python sheetsage2_runner.py --root FOLDER --check
    python sheetsage2_runner.py --root FOLDER --audio song.mp3 --out DIR

Both write one JSON object to ``--result`` (default: standard output).
"""

import argparse
import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path


def resolve_checkpoint(root: Path):
    """Select ``SheetSage2-merged`` when complete (unless disabled), else ``SheetSage2``."""
    model_dir = root / "SheetSage2"
    merged_dir = root / "SheetSage2-merged"
    flag = os.environ.get("ACEMUSIC_SHEETSAGE2_MERGED", "").strip().lower()
    use_merged = flag not in ("0", "false", "no", "off")
    if use_merged and (merged_dir / "config.json").is_file() and (merged_dir / "model.safetensors").is_file():
        return "SheetSage2-merged", merged_dir, True
    return "SheetSage2", model_dir, False


def device_name(torch):
    """The GPU when there is one: CUDA, then Apple's Metal; otherwise the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def enable_musa():
    """Load Moore Threads' compatibility layer before torch, when it is installed.

    SheetSage2 runs in its own environment, so this file cannot import this repository's
    helper. The two imports must precede ``import torch``: importing the layer afterwards
    no longer redirects ``torch.cuda``. Without torch_musa nothing changes.
    """
    from importlib.util import find_spec
    import os

    if find_spec("torch_musa") is None:
        return
    try:
        import torch_musa  # noqa: F401

        os.environ.setdefault("TORCHADA_FORCE_CUDA_AVAILABLE", "1")
        import torchada  # noqa: F401
    except Exception:
        return


def should_use_fp16(torch, device: str) -> bool:
    """Use native FP16 weight load on pre-Ampere CUDA (sm < 8) unless overridden."""
    if device != "cuda":
        return False
    flag = os.environ.get("ACEMUSIC_SHEETSAGE2_FP16", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    if flag in ("0", "false", "no", "off"):
        return False
    try:
        major, _minor = torch.cuda.get_device_capability()
        return major < 8
    except Exception:
        return False


def resolve_idle_timeout(cli_value) -> float:
    """Idle timeout in seconds for --serve mode (0 disables persistence)."""
    if cli_value is not None:
        return max(0.0, float(cli_value))
    raw = os.environ.get("ACEMUSIC_SHEETSAGE2_IDLE_SEC", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return 90.0


def install_dtype_guards(torch, model):
    """Ensure float inputs (e.g. mel) entering conv/linear layers match weight dtype."""
    nn = torch.nn
    guarded = (nn.Conv1d, nn.Conv2d, nn.Linear)

    def _match_input_dtype(module, inputs):
        weight = getattr(module, "weight", None)
        if weight is None or not weight.is_floating_point():
            return None
        target = weight.dtype
        changed = False
        out = []
        for item in inputs:
            if isinstance(item, torch.Tensor) and item.is_floating_point() and item.dtype != target:
                out.append(item.to(dtype=target))
                changed = True
            else:
                out.append(item)
        return tuple(out) if changed else None

    for module in model.modules():
        if isinstance(module, guarded):
            module.register_forward_pre_hook(_match_input_dtype)


def load_model(torch, AutoModel, checkpoint_dir: Path, encoder_dir: Path, is_merged: bool, device: str):
    """Load SheetSage2 model, natively in FP16 when enabled."""
    use_fp16 = should_use_fp16(torch, device)
    extra = {}
    if not is_merged and (encoder_dir / "model.safetensors").is_file():
        extra["base_model_path"] = str(encoder_dir)
    if use_fp16:
        try:
            model = AutoModel.from_pretrained(
                str(checkpoint_dir), trust_remote_code=True, torch_dtype=torch.float16, **extra
            )
        except TypeError:
            model = AutoModel.from_pretrained(str(checkpoint_dir), trust_remote_code=True, dtype=torch.float16, **extra)
        model = model.eval().to(device=device, dtype=torch.float16)
        install_dtype_guards(torch, model)
    else:
        model = AutoModel.from_pretrained(str(checkpoint_dir), trust_remote_code=True, **extra).eval().to(device)
    return model, use_fp16


def audio_seconds(path):
    """Length of the song, read the way SheetSage2 reads audio: FFmpeg through torchaudio."""
    try:
        import torchaudio

        info = torchaudio.info(str(path), backend="ffmpeg")
        return info.num_frames / info.sample_rate
    except Exception:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True,
            text=True,
        )
        return float(probe.stdout.strip())


def autocast_context(torch, device: str, use_fp16: bool):
    """Return a CUDA FP16 autocast context when running in FP16 mode."""
    if not (use_fp16 and device == "cuda"):
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return torch.cuda.amp.autocast(dtype=torch.float16)


def transcribe_one(
    torch, model, device: str, use_fp16: bool, audio: Path, out: Path, melody_only: bool, load_seconds: float
):
    """Run one transcription with safe FP16 autocast and automatic FP32 fallback on FP16 errors."""
    started = time.perf_counter()
    try:
        with torch.inference_mode(), autocast_context(torch, device, use_fp16):
            output = model.transcribe(str(audio), output_dir=str(out), melody_only=melody_only)
    except RuntimeError as exc:
        if not use_fp16:
            raise
        print(f"SheetSage2 FP16 transcription failed ({exc}); retrying in FP32", file=sys.stderr, flush=True)
        model.float()
        if device == "cuda":
            torch.cuda.empty_cache()
        use_fp16 = False
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.transcribe(str(audio), output_dir=str(out), melody_only=melody_only)
    result = {
        "abc": output.get("abc") or "",
        "abc_error": output.get("abc_error"),
        "warnings": output.get("warnings") or [],
        "device": device,
        "dtype": "float16" if use_fp16 else "float32",
        "seconds": audio_seconds(audio),
        "load_seconds": round(load_seconds, 1),
        "transcribe_seconds": round(time.perf_counter() - started, 1),
    }
    return result, use_fp16


def serve_loop(
    torch, model, device: str, use_fp16: bool, initial_load_seconds: float, idle_timeout: float, protocol_out
):
    """Serve JSON-line transcription requests on stdin/stdout until EOF or idle timeout."""
    lines: queue.Queue = queue.Queue()

    def _reader():
        try:
            # The reader can still be waiting when the idle timer fires. Keep it
            # off Python's shared stdin buffer during interpreter shutdown.
            with os.fdopen(os.dup(sys.stdin.fileno()), "r", encoding="utf-8") as pipe:
                for raw in pipe:
                    lines.put(raw)
        finally:
            lines.put(None)

    threading.Thread(target=_reader, daemon=True).start()
    first = True
    while True:
        try:
            raw = lines.get(timeout=idle_timeout if idle_timeout > 0 else None)
        except queue.Empty:
            break
        if raw is None:
            break
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            protocol_out.write(json.dumps({"error": f"invalid request JSON: {exc}"}, ensure_ascii=False) + "\n")
            protocol_out.flush()
            continue
        if not isinstance(req, dict):
            protocol_out.write(json.dumps({"error": "expected a request object"}) + "\n")
            protocol_out.flush()
            continue
        if req.get("op") == "shutdown" or req.get("shutdown"):
            break
        if req.get("op") == "ping":
            protocol_out.write(
                json.dumps({"ok": True, "device": device, "dtype": "float16" if use_fp16 else "float32"}) + "\n"
            )
            protocol_out.flush()
            continue
        try:
            audio = Path(req["audio"])
            out = Path(req["out"])
            melody_only = bool(req.get("melody_only", False))
            load_sec = initial_load_seconds if first else 0.0
            result, use_fp16 = transcribe_one(torch, model, device, use_fp16, audio, out, melody_only, load_sec)
            first = False
        except Exception as exc:
            result = {"error": str(exc)}
        if device == "cuda":
            torch.cuda.empty_cache()
        protocol_out.write(json.dumps(result, ensure_ascii=False) + "\n")
        protocol_out.flush()
        if idle_timeout <= 0:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="check the installation without transcribing")
    parser.add_argument(
        "--serve", action="store_true", help="keep model loaded and serve JSON-line requests on stdin/stdout"
    )
    parser.add_argument("--idle-timeout", type=float, default=None, help="idle timeout seconds in --serve mode")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--melody-only", action="store_true")
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    checkpoint_name, checkpoint_dir, is_merged = resolve_checkpoint(args.root)
    encoder_dir = args.root / "MERT-v2-FullSong"

    if args.serve:
        # Imports may print diagnostics before the model is loaded.
        protocol_out, sys.stdout = sys.stdout, sys.stderr
    enable_musa()
    import torch
    import transformers
    from transformers import AutoModel

    if args.check:
        required = (
            ("config.json", "model.safetensors") if is_merged else ("config.json", "model.safetensors", "infer.py")
        )
        missing = [name for name in required if not (checkpoint_dir / name).is_file()]
        result = {
            "ok": not missing,
            "missing": [f"{checkpoint_name}/{name}" for name in missing],
            "checkpoint": checkpoint_name,
            "encoder": (
                "merged"
                if is_merged
                else ("MERT-v2-FullSong" if (encoder_dir / "model.safetensors").is_file() else "huggingface cache")
            ),
            "device": device_name(torch),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": sys.version.split()[0],
        }
    elif args.serve:
        device = device_name(torch)
        started = time.perf_counter()
        model, use_fp16 = load_model(torch, AutoModel, checkpoint_dir, encoder_dir, is_merged, device)
        load_seconds = time.perf_counter() - started
        idle_timeout = resolve_idle_timeout(args.idle_timeout)
        try:
            serve_loop(torch, model, device, use_fp16, load_seconds, idle_timeout, protocol_out)
        finally:
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        return
    else:
        device = device_name(torch)
        started = time.perf_counter()
        model, use_fp16 = load_model(torch, AutoModel, checkpoint_dir, encoder_dir, is_merged, device)
        load_seconds = time.perf_counter() - started
        result, _ = transcribe_one(torch, model, device, use_fp16, args.audio, args.out, args.melody_only, load_seconds)
    text = json.dumps(result, ensure_ascii=False)
    if args.result:
        args.result.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
