"""48 kHz stereo listening output shared by the CLI and web player."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import wave

import numpy as np
from scipy.signal import resample_poly, sosfilt
import soundfile

RATE = 48000
BLOCK = RATE * 4
HOP = RATE // 10
TARGET_LUFS = -16.0
# BS.1770 K-weighting, at the decoder's fixed 48 kHz sample rate.
K_WEIGHT = np.array(
    [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585],
        [1, -2, 1, 1, -1.99004745483398, 0.99007225036621],
    ]
)
# 4x Hann-windowed sinc (width 32, rolloff 0.95), the resampler of the accepted listening export.
_phase = np.arange(-135, 136) * (0.95 / 4)
FIR = (np.sinc(_phase) * np.cos(np.clip(_phase, -32, 32) * np.pi / 64) ** 2 * (0.95 / 4)).astype(np.float32)
CONTEXT = 70  # Combined lookahead of the two resamplers, in original samples.
# Download formats: media type and the libsndfile settings. All keep 48 kHz stereo. FLAC is
# lossless 24-bit; MP3 is 320 kbps constant bitrate, the highest the format has (libsndfile
# maps compression level 0 to it).
FORMATS = {
    "flac": ("audio/flac", dict(format="FLAC", subtype="PCM_24")),
    "mp3": ("audio/mpeg", dict(format="MP3", subtype="MPEG_LAYER_III", bitrate_mode="CONSTANT", compression_level=0.0)),
    "wav": ("audio/wav", None),
}


def track_gain(audio):
    """Gate overlapping 400 ms K-weighted blocks and return one stereo gain."""
    if not len(audio):
        return 1.0
    energies = []
    state = np.zeros((2, 2, 2))
    for start in range(0, len(audio), BLOCK):
        samples = audio[start : start + BLOCK]
        if not np.isfinite(samples).all():
            raise ValueError("Non-finite decoder PCM")
        filtered, state = sosfilt(K_WEIGHT, samples, axis=0, zi=state)
        power = np.square(filtered).sum(axis=1)
        if len(audio) < 4 * HOP:
            power = np.pad(power, (0, 4 * HOP - len(power)))
        hops = len(power) // HOP
        energies.extend(power[: hops * HOP].reshape(hops, HOP).mean(axis=1))
    blocks = np.convolve(energies, np.full(4, 0.25), mode="valid")
    audible = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if not audible.size:
        return 1.0
    gated = audible[audible >= audible.mean() * 0.1]
    loudness = -0.691 + 10 * np.log10(gated.mean())
    return float(10 ** ((TARGET_LUFS - loudness) / 20))


def soft_clip(audio):
    """Apply the audition's oversampled exponential knee, then bound output samples."""
    if not len(audio):
        return audio
    up = resample_poly(audio, 4, 1, axis=0, window=FIR)
    threshold = 10 ** (-0.01 / 20)
    knee = 10 ** (-2 / 20)
    room = threshold - knee
    mag = np.abs(up)
    above = mag > knee
    up[above] = np.sign(up[above]) * (threshold - room * np.exp(-(mag[above] - knee) / room))
    return resample_poly(up, 1, 4, axis=0, window=FIR).clip(-1, 1)


WORKERS = max(1, min(os.cpu_count() or 1, 16))
MIN_PARALLEL_SAMPLES = RATE


def _processed_slice(audio, start, end, gain):
    """Process one contiguous range with both filter tails."""
    left = max(0, start - CONTEXT)
    samples = audio[left : min(len(audio), end + CONTEXT)] * np.float32(gain)
    return soft_clip(samples)[start - left : end - left]


def processed_range(audio, start, end, gain):
    """Include both filter tails so separate output ranges share a continuous waveform."""
    length = end - start
    if length <= 0 or WORKERS <= 1 or length < MIN_PARALLEL_SAMPLES * 2:
        return _processed_slice(audio, start, end, gain)
    n_chunks = min(WORKERS, length // MIN_PARALLEL_SAMPLES)
    chunk = (length + n_chunks - 1) // n_chunks
    spans = [(s, min(s + chunk, end)) for s in range(start, end, chunk)]
    with ThreadPoolExecutor(max_workers=len(spans)) as pool:
        parts = list(pool.map(lambda span: _processed_slice(audio, span[0], span[1], gain), spans))
    return np.concatenate(parts, axis=0)


def _iter_processed_chunks(audio, gain):
    """Yield processed chunks in order while computing ahead across CPU cores."""
    total = len(audio)
    if not total:
        return
    block = min(BLOCK, max(MIN_PARALLEL_SAMPLES, (total + WORKERS - 1) // WORKERS))
    spans = [(start, min(start + block, total)) for start in range(0, total, block)]
    if WORKERS <= 1 or len(spans) == 1:
        for start, end in spans:
            yield _processed_slice(audio, start, end, gain)
        return
    workers = min(WORKERS, len(spans))
    max_in_flight = workers * 2
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        span_iter = iter(spans)
        for _ in range(min(max_in_flight, len(spans))):
            start, end = next(span_iter)
            pending.append(pool.submit(_processed_slice, audio, start, end, gain))
        while pending:
            yield pending.popleft().result()
            nxt = next(span_iter, None)
            if nxt is not None:
                pending.append(pool.submit(_processed_slice, audio, nxt[0], nxt[1], gain))


def write_wav(audio, destination):
    """Publish a complete 24-bit listening WAV atomically and return its applied gain."""
    gain = track_gain(audio)
    destination = Path(destination)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with wave.open(str(path), "wb") as output:
            output.setparams((2, 3, RATE, 0, "NONE", "not compressed"))
            for chunk in _iter_processed_chunks(audio, gain):
                ints = np.rint(chunk * 8388608).clip(-8388608, 8388607).astype("<i4")
                output.writeframesraw(ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)
    return gain


def write_audio(audio, destination, kind):
    """Write the listening master in one of FORMATS and return its applied gain."""
    settings = FORMATS[kind][1]
    if settings is None:
        return write_wav(audio, destination)
    gain = track_gain(audio)
    with soundfile.SoundFile(str(destination), "w", samplerate=RATE, channels=2, **settings) as output:
        for chunk in _iter_processed_chunks(audio, gain):
            output.write(chunk)
    return gain


def committed_pcm(path):
    """Open a fixed-length snapshot of the append-only interleaved float recording."""
    count = path.stat().st_size // 8
    if not count:
        return np.empty((0, 2), dtype="<f4")
    return np.memmap(path, dtype="<f4", mode="r", shape=(count, 2))
