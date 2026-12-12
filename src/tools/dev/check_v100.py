"""Compare CUDA DiT and decoder outputs against PyTorch for one saved song."""

import argparse
import gc
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def reference(state, models, folder):
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT
    from acemusic.lm.conditions import Condition, format_condition

    model = AceMusicFlashDiT(models / "dit", "cuda:0")
    model.model.float()
    for embed, tower in model.encoders.values():
        embed.float()
        tower.float()
    codes = np.asarray(state["music_tokens"], dtype=np.int32)
    if codes.ndim != 1 or not 1 <= len(codes) <= 768:
        raise ValueError("Use a complete single-window song of up to 768 music tokens")
    np.save(folder / "music.npy", codes)
    for name, text in zip(("prompt", "lyric"), format_condition(Condition(**state["condition"]))):
        ids = model.tokenizer(text, add_special_tokens=False).input_ids
        np.save(folder / f"{name}-ids.npy", np.asarray(ids, dtype=np.int32))
    noise = np.random.default_rng(42).standard_normal((len(codes), 128), dtype=np.float32)
    np.save(folder / "noise.npy", noise)
    result = {}
    for steps, sampler in [(1, "euler"), (15, "ab3")]:
        latent, _ = model.generate(
            codes, state["condition"], np.empty((0, 128), np.float32), steps=steps, sampler=sampler, noise=noise
        )
        data = latent.cpu().numpy()
        if steps == 1:
            result["velocity"] = noise - data
        else:
            result["latent"] = data
    np.save(folder / "reference.npy", result["latent"])
    return result


def compare(name, expected, actual):
    if expected.shape != actual.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError(f"{name} has mismatched shapes or non-finite values")
    a, b = expected.astype(np.float64), actual.astype(np.float64)
    delta = a - b
    signal, error = np.linalg.norm(a), np.linalg.norm(delta)
    if signal == 0 or np.linalg.norm(b) == 0:
        raise ValueError(f"{name} has zero norm")
    snr = 20 * np.log10(signal / error) if error else np.inf
    cosine = np.sum(a * b) / signal / np.linalg.norm(b)
    print(f"{name}  SNR {snr:.3f} dB  cosine {cosine:.10f}  max_abs {np.abs(delta).max():.7g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path, help="A compute-*.npz or state.npz with music tokens and condition")
    parser.add_argument("--models", required=True, type=Path, help="Directory containing dit/, decoder/ and gguf/")
    parser.add_argument("--bin", required=True, type=Path, help="Directory containing acemusic-dit and acemusic-decode")
    args = parser.parse_args()
    os.environ.update(ACEMUSIC_ENCODER_BITS="0", ACEMUSIC_COMPILE="0", ACEMUSIC_DECODER_HALF="0")
    import torch

    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

    with np.load(args.state, allow_pickle=False) as archive:
        state = json.loads(str(archive["metadata"]))["state"]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        expected = reference(state, args.models, folder)
        gc.collect()
        torch.cuda.empty_cache()
        command = [
            args.bin / "acemusic-dit",
            "--model",
            args.models / "gguf/dit.gguf",
            "--music-tokens",
            folder / "music.npy",
            "--prompt-ids",
            folder / "prompt-ids.npy",
            "--lyric-ids",
            folder / "lyric-ids.npy",
            "--noise",
            folder / "noise.npy",
            "--steps",
            "15",
            "--sampler",
            "ab3",
        ]
        output = folder / "latent.npy"
        subprocess.run([*command, "--out", output], check=True)
        replay = folder / "replay.npy"
        subprocess.run([*command, "--out", replay, "--dump", folder, "--profile"], check=True)
        if output.read_bytes() != replay.read_bytes():
            raise ValueError("DiT output changed with --dump --profile")
        for name, data in expected.items():
            compare(name, data, np.load(folder / f"{name}.npy"))

        # Both decoders receive the PyTorch latent, isolating decoder error from the solver.
        decoder = AceMusicFlashAudioDecoder(args.models / "decoder", "cuda:0")
        pcm = decoder.decode(expected["latent"]).cpu().numpy()
        del decoder
        torch.cuda.empty_cache()
        decode = [
            args.bin / "acemusic-decode",
            "--model",
            args.models / "gguf/decoder.gguf",
            "--latent",
            folder / "reference.npy",
            "--out",
            folder / "pcm.npy",
        ]
        subprocess.run([*decode, "--repeat", "4"], check=True)
        compare("pcm", pcm, np.load(folder / "pcm.npy"))
        subprocess.run([*decode, "--profile"], check=True)


if __name__ == "__main__":
    main()
