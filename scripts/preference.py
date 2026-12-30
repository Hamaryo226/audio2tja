"""Small local statistical model for candidate ordering. Training is an explicit offline step."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from analysis import FPS

DEFAULT = Path(__file__).resolve().parents[1] / "references" / "preferences.json"
FIELDS = (
    "bias",
    "level",
    "bpm",
    "edit",
    "edit_level",
    "bar_head",
    "beat_head",
    "half",
    "backbeat",
    "upbeat",
    "hot",
    "energy",
    "attack",
    "low",
    "middle",
    "high",
    "air",
    "earlier",
    "later",
    "contrast",
)
REPEAT = ("bias", "level", "bpm", "edit", "hot", "distance", "similarity", "nearby", "contrast")


@lru_cache(maxsize=4)
def load(path=DEFAULT):
    if path is None:
        return None
    data = json.loads(Path(path).read_text("utf8"))
    if not isinstance(data, dict) or not isinstance(data.get("weights"), dict):
        raise ValueError("学習データが読み込めません")
    if data.get("features") != list(FIELDS) or data.get("repeat_features") != list(REPEAT):
        raise ValueError("譜面の学習データと特徴量の形式が一致しません")
    for label in ("play", "don", "burst", "repeat"):
        try:
            v = np.asarray(data["weights"].get(label), dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("学習係数が不正です") from exc
        if (
            v.shape != (len(REPEAT if label == "repeat" else FIELDS),)
            or not np.isfinite(v).all()
            or max(abs(v)) > 100
        ):
            raise ValueError("学習係数が不正です")
    return data["weights"]


def design(f, times, bpm, level, edit, hot):
    """One row per candidate. These describe only the mix, grid and requested difficulty."""
    period = 60 / np.asarray(bpm)[:, None]
    beat = np.arange(times.shape[1])[None, :] / 4

    def strength(t):
        idx = np.searchsorted(f.times, t)
        left = np.maximum(0, idx - 1)
        right = np.minimum(len(f.times) - 1, idx)
        j = np.where(abs(f.times[left] - t) < abs(f.times[right] - t), left, right)
        gain = np.maximum(0, 1 - abs(f.times[j] - t) / np.minimum(0.055, period * 0.14))
        return j, gain

    j, gain = strength(times)
    q = f.strength[j] * gain
    earlier, after = (strength(times + s * period / 4) for s in (-1, 1))
    energy = f.energy[np.clip(np.rint(times * FPS).astype(int), 0, len(f.energy) - 1)]
    scale = level - 8
    bands = (np.minimum(2, x * gain) for x in np.moveaxis(f.bands[j], -1, 0))
    return np.stack(
        np.broadcast_arrays(
            1.0,
            scale,
            (np.asarray(bpm)[:, None] - 160) / 50,
            float(edit),
            float(edit) * scale,
            beat == 0,
            beat % 1 == 0,
            beat % 1 == 0.5,
            (beat == 1) | (beat == 3),
            beat % 1 == 0.75,
            np.asarray(hot)[:, None],
            energy,
            q,
            *bands,
            f.strength[earlier[0]] * earlier[1],
            f.strength[after[0]] * after[1],
            q - q.mean(axis=1, keepdims=True),
        ),
        axis=-1,
    )


def recurrence(matrix):
    """Compare each bar with its strongest recent acoustic match."""
    n = len(matrix)
    desc = matrix[:, :, 11:17].reshape(n, -1)
    desc = desc / np.maximum(1e-7, np.linalg.norm(desc, axis=1, keepdims=True))
    ix = np.arange(n)
    lags = np.arange(1, 17)
    prev = ix[:, None] - lags
    similarities = (desc[:, None, :] * desc[prev.clip(0)]).sum(axis=2)
    similarities[prev < 0] = -1
    ref = np.maximum(0, ix - lags[np.argmax(similarities, axis=1)])
    score = similarities.max(axis=1)
    power = matrix[:, :, 12].mean(axis=1)
    near = (desc[np.maximum(ix - 1, 0)] * desc[np.maximum(ref - 1, 0)]).sum(axis=1)
    return ref, np.column_stack(
        (matrix[:, 0, [0, 1, 2, 3, 10]], (ix - ref) / 16, score, near, abs(power - power[ref]))
    )


def predict(matrix, coef):
    z = matrix @ np.asarray(coef)
    return 1 / (1 + np.exp(-np.clip(z, -25, 25)))


def evaluate(f, bars, level, edit, hot, meter, weights):
    if weights is None or meter != 4 or level < 6:
        return None
    lengths = np.asarray([b.length for b in bars])
    times = np.asarray([b.start for b in bars])[:, None] + lengths[:, None] * np.arange(16) / 16
    x = design(f, times, 240 / lengths, level, edit, hot)
    sources, rep = recurrence(x)
    return dict(
        play=predict(x, weights["play"]),
        don=predict(x, weights["don"]),
        burst=predict(x, weights["burst"]),
        repeat=predict(rep, weights["repeat"]),
        sources=sources,
    )
