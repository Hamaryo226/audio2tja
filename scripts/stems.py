"""Frame-aligned, local part evidence. No audio is uploaded or retained."""

import hashlib
import importlib.util
import os
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
from analysis import FPS, HOP, RATE
from scipy import ndimage, signal

PARTS = ("vocal", "kick", "snare", "bass", "lead", "fx")
MODEL = "models/hdemucs_high_trained.pt"
DIGEST = "a004b2790d73ffeaa535db458a1a79b539dfdbafbccc31f275d07e632ebd7816"


def cache_path():
    home = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    return Path(os.getenv("TORCH_HOME", home / "torch")).expanduser() / "hub" / "torchaudio" / MODEL


def backend(mode):
    if mode != "auto":
        return mode
    # Automatic mode must not initiate a large download.
    if cache_path().is_file() and all(importlib.util.find_spec(k) for k in ("torch", "torchaudio")):
        return "demucs"
    return "hpss"


@lru_cache(maxsize=1)
def model():
    try:
        import torch
        import torchaudio

        factory = torchaudio.models.hdemucs_high
    except (ImportError, OSError, AttributeError) as exc:
        raise RuntimeError("HDemucsには対応するtorchとtorchaudioが必要です") from exc
    if not cache_path().is_file():
        raise RuntimeError(
            "分離モデル未取得。初回のみ python scripts/stems.py --prepare を実行してください"
        )
    # Load exactly the verified file, without invoking any downloader at generation time.
    with cache_path().open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != DIGEST:
            raise RuntimeError("HDemucsの重みが一致しません。キャッシュを確認してください")
        stream.seek(0)
        params = torch.load(stream, weights_only=True, map_location="cpu")
    net = factory(sources=["drums", "bass", "other", "vocals"])
    net.load_state_dict(params)
    return net.eval(), 44100


def demix(audio, rate):
    """Overlap-add at the model's native rate; trim padding, including short tails."""
    import torch

    net, sr = model()
    stereo = np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio[:, :2]
    g = gcd(rate, sr)
    if rate != sr:
        stereo = signal.resample_poly(stereo, sr // g, rate // g, axis=0)
    stereo = np.ascontiguousarray(stereo.T, dtype=np.float32)
    result = np.zeros((len(net.sources), stereo.shape[1]), dtype=np.float32)
    chunk, overlap = 8 * sr, sr
    fade = np.linspace(0, 1, overlap, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, result.shape[1], chunk - overlap):
            block = stereo[:, start : start + chunk]
            n = block.shape[1]
            if n < sr:
                block = np.pad(block, ((0, 0), (0, sr - n)))
            split = net(torch.from_numpy(block)[None])[0].mean(1).numpy()[:, :n]
            if start:
                split[:, :overlap] *= fade
            if start + n < result.shape[1]:
                split[:, -overlap:] *= 1 - fade
            result[:, start : start + n] += split
            if start + n == result.shape[1]:
                break
    return dict(zip(net.sources, result)), sr


def _spectrum(y, rate):
    g = gcd(rate, RATE)
    y = signal.resample_poly(y, RATE // g, rate // g)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 256), 512)[::HOP]
    window = np.hanning(512).astype(np.float32)
    out = np.empty((len(frames), 257), dtype=np.float32)
    for i in range(0, len(out), 2048):
        out[i : i + 2048] = abs(np.fft.rfft(frames[i : i + 2048] * window))
    return out


def _flux(spec, lo, hi):
    # Scale by local energy as well as relative contrast, so a quiet, isolated
    # source cannot contribute a full-strength hit solely from normalization.
    band = spec[:, lo:hi]
    if not band.size or band.max() < 1.0e-5:
        return np.zeros(len(spec))
    mag = np.log1p(5 * band)
    change = np.maximum(0, mag[2:] - mag[:-2]).mean(1)
    change = ndimage.gaussian_filter1d(np.pad(change, (2, 0)), 1.0)
    change = np.maximum(0, change - 0.75 * ndimage.median_filter(change, 23))
    ref = max(np.percentile(change, 99), 0.04)
    loud = ndimage.maximum_filter1d(np.linalg.norm(band, axis=1), 7)
    return np.minimum(1.4, change / ref) * np.minimum(1.0, np.sqrt(loud / 1.5))


def _drums(spec):
    return _flux(spec, 1, 6), _flux(spec, 6, 130), _flux(spec, 130, 250)


def evidence(audio, rate, mode, features=None):
    if mode == "demucs":
        sources, sr = demix(audio, rate)
        if features is not None:
            import instruments

            features.details = instruments.describe(sources, sr)
        if features is not None and features.lyrics != "off":
            import vocal as singing

            features.vocals = singing.analyze(sources["vocals"], sr, features.lyrics)
        kick, snare, cym = _drums(_spectrum(sources["drums"], sr))
        vocal = _flux(_spectrum(sources["vocals"], sr), 5, 155)
        bass = _flux(_spectrum(sources["bass"], sr), 1, 14)
        other = _spectrum(sources["other"], sr)
        lead = _flux(other, 6, 90)
        fx = np.maximum(cym, _flux(other, 90, 250))
    else:
        # Median filtering separates harmonic ridges from short percussive events.
        # The middle band here is *not* an isolated voice.
        spec = _spectrum(audio.mean(axis=1), rate)
        h = ndimage.median_filter(spec, size=(17, 1)) ** 2
        p = ndimage.median_filter(spec, size=(1, 17)) ** 2
        mask = h / (h + p + 1e-8)
        kick, snare, fx = _drums(spec * (1 - mask))
        harmonic = spec * mask
        vocal = np.zeros_like(kick)
        bass = _flux(harmonic, 1, 9)
        lead = _flux(harmonic, 9, 130)
    return np.stack([vocal, kick, snare, bass, lead, fx], axis=1).astype(np.float32)


def attach(f, audio, rate, mode):
    method = backend(mode)
    if method == "off":
        return
    if method == "demucs":
        # Initialize in advance so an unavailable optional dependency produces
        # a useful error for explicit requests. Never silently replace explicit mode.
        try:
            model()
        except (RuntimeError, ImportError, OSError):
            if mode != "auto":
                raise
            method = "hpss"
    f.parts = evidence(audio, rate, method, f)
    f.separation = method


def at(f, t):
    if f.parts is None:
        return np.zeros(6)
    j = round(t * FPS) - 1
    if j < 0 or j >= len(f.parts):
        return np.zeros(6)
    return f.parts[max(0, j - 3) : j + 4].max(axis=0)


def add_onsets(f):
    """Recover attacks masked by accompaniment, leaving the mixed beat clock unchanged."""
    if f.parts is None:
        return 0
    peaks = signal.find_peaks(f.parts.max(axis=1), height=0.68, distance=9, prominence=0.23)[0]
    t = (peaks + 1) / FPS
    idx = np.searchsorted(f.times, t)
    nearest = np.minimum(
        abs(f.times[np.maximum(0, idx - 1)] - t), abs(f.times[np.minimum(idx, len(f.times) - 1)] - t)
    )
    use = (nearest > 0.035) & (t < f.duration) & (f.energy[np.minimum(peaks, len(f.energy) - 1)] > 0.05)
    if not use.any():
        return 0
    src = f.parts[peaks[use]]
    v, k, s, b, lead, fx = src.T
    bands = np.stack([np.maximum(k, b), 0.55 * lead + 0.45 * v, 0.55 * v + 0.45 * s, fx], axis=1)
    times = np.r_[f.times, t[use]]
    order = times.argsort()
    f.times = times[order]
    f.strength = np.r_[f.strength, 0.55 * src.max(axis=1)][order]
    f.bands = np.vstack([f.bands, bands])[order]
    return len(src)


def salience(parts, role):
    voice, kick, snare, bass, lead, fx = parts
    if role == "drums":
        return max(kick, snare, 0.63 * fx, 0.50 * bass)
    if role == "bass":
        return max(bass, 0.6 * kick)
    if role == "vocal":
        return max(voice, 0.40 * lead)
    if role == "fx":
        return max(fx, 0.60 * snare, 0.55 * lead)
    return max(lead, 0.8 * voice)


if __name__ == "__main__":
    import argparse

    arg = argparse.ArgumentParser(description="Download the official HDemucs weights once.")
    arg.add_argument("--prepare", action="store_true", required=True)
    arg.parse_args()
    import torchaudio

    cache_path().parent.mkdir(parents=True, exist_ok=True)
    print(torchaudio.utils.download_asset(MODEL, hash=DIGEST, path=cache_path()))
