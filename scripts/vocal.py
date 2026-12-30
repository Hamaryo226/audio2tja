"""Find sung attacks, voiced holds and breathing spaces locally. Never export lyrics."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, signal
from analysis import FPS


def model_folder():
    root = (
        Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface"))
        / "hub"
        / "models--Systran--faster-whisper-base"
    )
    model = os.environ.get("TJA_WHISPER_MODEL")
    if not model and (root / "refs/main").is_file():
        rev = (root / "refs/main").read_text().strip()
        if rev.isalnum():
            model = str(root / "snapshots" / rev)
    return model


def words(audio, rate, mode):
    # The optional interpreter permits a dedicated CPU ASR environment.
    python = os.environ.get("TJA_WHISPER_PYTHON", sys.executable)
    model = model_folder()
    if not model or not (Path(model) / "model.bin").is_file():
        if mode == "whisper":
            raise RuntimeError("ローカルの音声認識モデルを指定してください")
        return [], "acoustic"
    if python == sys.executable:
        import importlib.util

        if not importlib.util.find_spec("faster_whisper") and mode == "auto":
            return [], "acoustic"
    gcd = int(np.gcd(rate, 16000))
    y = signal.resample_poly(audio, 16000 // gcd, rate // gcd).astype("<f4")
    try:
        p = subprocess.run(
            [
                python,
                "-I",
                "-B",
                str(Path(__file__).with_name("word_times.py")),
                str(Path(model).resolve()),
            ],
            input=y.tobytes(),
            capture_output=True,
            timeout=max(120, len(y) / 16000 * 3),
            env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"},
        )
        if p.returncode:
            raise RuntimeError(f"認識処理を実行できませんでした（終了コード {p.returncode}）")
        return json.loads(p.stdout), "whisper"
    except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
        if mode == "whisper":
            raise RuntimeError("音声認識用Pythonとモデルを確認してください") from exc
        return [], "acoustic-fallback"


def analyze(audio, rate, mode="auto", timings=None):
    """Detect syllable-like energy rises; an ASR boundary needs acoustic support."""
    if mode == "off":
        return None
    source, source_rate = audio, rate
    gcd = int(np.gcd(rate, 8000))
    audio = signal.resample_poly(audio, 8000 // gcd, rate // gcd)
    rate = 8000
    step = rate // FPS
    n = len(audio) // step
    if n < 12:
        return None
    power = np.sqrt(np.mean(audio[: n * step].reshape(n, step) ** 2, axis=1))
    env = ndimage.gaussian_filter1d(power, 2.0)
    scale = max(0.003, float(np.percentile(env, 95)))
    env = np.minimum(env / scale, 1.5)
    active = ndimage.binary_closing(env > 0.10, structure=np.ones(16))
    runs = np.diff(np.r_[0, active, 0])
    sections = [
        (int(a), int(b))
        for a, b in zip(np.flatnonzero(runs == 1), np.flatnonzero(runs == -1))
        if b - a >= 20
    ]
    rise = np.maximum(0, env - np.pad(env[:-7], (7, 0)))
    peaks = signal.find_peaks(rise, distance=13, prominence=0.07, height=0.10)[0]
    strength = np.zeros(n)
    strength[peaks] = np.minimum(1, rise[peaks] * 1.8)
    for a, b in sections:
        strength[a] = max(0.6, strength[a])
    tokens, backend = (
        ([], "acoustic")
        if mode == "acoustic"
        else (words(source, source_rate, mode) if timings is None else (timings, "whisper"))
    )
    confirmed = 0
    echoes = []
    for t, repeat in tokens:
        k = round(t * FPS)
        if not 0 <= k < n:
            continue
        left = max(0, k - 17)
        best = left + int(np.argmax(strength[left : k + 18]))
        if strength[best] < 0.18:
            continue
        confirmed += 1
        strength[best] = max(strength[best], 0.90 if repeat else 0.77)
        if repeat:
            echoes.append(round(best / FPS, 3))
    # Let the nearest rhythmic subdivision claim a supported attack.
    attacks = ndimage.maximum_filter1d(strength, 13)
    holds = (env > 0.24) & (ndimage.maximum_filter1d(strength, 42) < 0.16)
    breath = np.zeros(n, dtype=bool)
    for (_, end), (start, _) in zip(sections, sections[1:]):
        if 30 <= start - end <= FPS:
            breath[end:start] = True
    return dict(
        attack=attacks,
        spectrum=spectrum(audio),
        hold=holds,
        breath=breath,
        report=dict(
            method=backend,
            syllable_candidates=len(peaks),
            confirmed_words=confirmed,
            repeated_words=len(echoes),
            phrases=len(sections),
            hold_seconds=round(float(holds.sum() / FPS), 2),
            breath_seconds=round(float(breath.sum() / FPS), 2),
        ),
    )


def at(f, t):
    data = f.vocals
    frame = round(t * FPS)
    if data is None or not 0 <= frame < len(data["attack"]):
        return 0.0, False, False
    return float(data["attack"][frame]), bool(data["hold"][frame]), bool(data["breath"][frame])


def spectrum(audio):
    """Short-time harmonic envelope, kept only for the current song."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, 256), 512)[::160]
    return np.log1p(abs(np.fft.rfft(frames * np.hanning(512)))[:, 5:95]).astype("float32")


def returns(f, bars):
    """Find the same sung phrase over changed accompaniment, including an initial pickup."""
    if not f.vocals or "spectrum" not in f.vocals or len(bars) < 3:
        return {}
    spec = f.vocals["spectrum"]
    positions = np.array([b.start + b.length * np.arange(64) / 64 for b in bars])
    frames = np.rint(positions * 50).astype(int).clip(0, len(spec) - 1)
    x = spec[frames]
    active = x.mean(axis=(1, 2)) > 0.08
    delta = np.diff(x, axis=1).reshape(len(bars), -1)
    delta /= np.maximum(1e-7, np.linalg.norm(delta, axis=1, keepdims=True))
    sim = delta @ delta.T
    pairs = {}
    for i in range(2, len(bars)):
        if not active[i]:
            continue
        candidates = []
        for j in np.flatnonzero((sim[i, : i - 1] > 0.18) & active[: i - 1]):
            if bars[i].division != bars[j].division:
                continue
            near = max(
                (sim[i + k, j + k] for k in (-1, 1) if 0 <= j + k and i + k < len(bars)), default=0
            )
            score = float(sim[i, j] + 0.40 * near)
            if score > 0.33:
                candidates.append((score, int(j)))
        if candidates:
            pairs[i] = max(candidates)[1]
    return pairs
