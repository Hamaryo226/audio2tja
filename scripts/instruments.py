"""Frame-aligned subband cues from local stems, not isolated instrument tracks."""

import numpy as np
from scipy import ndimage
import stems
from analysis import FPS

NAMES = (
    "kick",
    "snare",
    "hat",
    "tom",
    "crash",
    "bass_attack",
    "bass_change",
    "pluck",
    "sustain",
    "chord",
    "unison",
)


def describe(sources, rate):
    drum = stems._spectrum(sources["drums"], rate)
    kick, snare, air = stems._drums(drum)
    tom = stems._flux(drum, 4, 15) * np.clip(1 - 0.5 * air, 0.2, 1)
    # Separate short metallic attacks from a sustained cymbal tail.
    loud = np.linalg.norm(drum[:, 105:245], axis=1)
    tail = ndimage.uniform_filter1d(loud, 23, origin=-11) / np.maximum(
        1e-5, ndimage.maximum_filter1d(loud, 9)
    )
    crash = air * np.clip(tail, 0, 1)
    hat = air * np.clip(1 - 0.9 * tail, 0, 1)
    bass = stems._spectrum(sources["bass"], rate)
    low = stems._flux(bass, 1, 14)
    centroid = (bass[:, 1:11] @ np.arange(1, 11)) / np.maximum(bass[:, 1:11].sum(1), 1e-5)
    delta = np.minimum(1, np.abs(centroid - np.r_[centroid[:1].repeat(8), centroid[:-8]]))
    change = delta * np.minimum(1, bass[:, 1:11].sum(1) / 6)
    other = stems._spectrum(sources["other"], rate)
    transient = stems._flux(other, 6, 100)
    energy = np.linalg.norm(other[:, 5:70], axis=1)
    ringing = np.clip(
        ndimage.uniform_filter1d(energy, 29, origin=-14) / max(0.001, np.percentile(energy, 85)), 0, 1
    )
    pluck = transient * (1 - 0.48 * ringing)
    spread = other[:, 5:70].mean(1) / np.maximum(other[:, 5:70].max(1), 1e-5)
    chord = transient * np.minimum(1, spread * 5)
    vocal = stems._flux(stems._spectrum(sources["vocals"], rate), 5, 155)
    parts = np.stack([kick, low, transient, vocal], axis=1)
    simultaneous = np.sort(ndimage.maximum_filter1d(parts, 7, axis=0), axis=1)[:, 1]
    return np.stack(
        (kick, snare, hat, tom, crash, low, change, pluck, ringing, chord, simultaneous), axis=1
    ).astype("float32")


def at(f, t):
    if f.details is None:
        return np.zeros(len(NAMES))
    i = round(t * FPS) - 1
    if not 0 <= i < len(f.details):
        return np.zeros(len(NAMES))
    return f.details[max(i - 3, 0) : i + 4].max(axis=0)
