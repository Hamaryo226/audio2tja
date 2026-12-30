"""Local audio features and beat grid. All times are seconds from the decoded audio."""

from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy import ndimage, signal

RATE = 16000
FPS = 200
HOP = RATE // FPS


@dataclass
class Features:
    times: np.ndarray
    strength: np.ndarray
    bands: np.ndarray
    energy: np.ndarray
    duration: float
    parts: np.ndarray | None = None
    separation: str = "off"
    pitch: np.ndarray | None = None
    vocals: dict | None = None
    lyrics: str = "auto"
    details: np.ndarray | None = None


PITCH_FPS = 50


def pitch_track(audio, rate):
    """Conservative predominant pitch, in semitones. Leave noisy frames undefined."""
    sr = 8000
    divisor = gcd(sr, rate)
    y = signal.resample_poly(audio.mean(axis=1), sr // divisor, rate // divisor)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 256), 512)[:: sr // PITCH_FPS]
    result = np.full(len(frames), np.nan)
    window = np.hanning(512).astype(np.float32)
    # Score a fundamental and two harmonics. A competing pitch, low energy,
    # or a broadband attack makes the frame unsuitable for choosing a color.
    bins = np.arange(16, 128)
    for first in range(0, len(frames), 512):
        m = abs(np.fft.rfft(frames[first : first + 512] * window, n=1024))
        score = m[:, bins] + 0.43 * m[:, 2 * bins] + 0.25 * m[:, 3 * bins]
        best = score.argmax(axis=1)
        ix = np.arange(len(best))
        f0 = bins[best]
        top = score[ix, best]
        other = np.max(np.where(abs(bins[None, :] - f0[:, None]) > 3, score, 0), axis=1)
        clear = (
            (top > other * 1.18)
            & (m[ix, f0] > 0.55 * top)
            & (top > m[:, 10:400].mean(axis=1) * 8)
            & (top > 0.10)
        )
        result[first + ix[clear]] = 69 + 12 * np.log2(f0[clear] * sr / (1024 * 440))
    return result


def extract(audio, rate):
    mono = audio.mean(axis=1)
    if np.std(mono) < np.std(audio[:, 0]) * 0.1:
        mono = audio[:, 0]  # avoid phase cancellation
    if not np.isfinite(mono).all() or np.std(mono) < 1e-6:
        raise ValueError("無音または不正な音源です")
    if len(mono) < 4 * rate:
        raise ValueError("拍の推定には4秒以上の音源が必要です")
    divisor = gcd(RATE, rate)
    y = signal.resample_poly(mono, RATE // divisor, rate // divisor)
    y /= max(abs(y).max(), 1e-6)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 256), 512)[::HOP]
    window = np.hanning(512).astype("float32")
    flux = np.zeros((len(frames), 4))
    energy = np.zeros(len(frames))
    # Limit the size of the temporary STFT. Preserve two frames across chunk boundaries.
    for i in range(0, len(frames), 2048):
        block = frames[max(0, i - 2) : i + 2048]
        spec = np.log1p(4 * abs(np.fft.rfft(block * window)))
        diff = np.maximum(spec[2:] - spec[:-2], 0)
        start = max(2, i)
        for k, (a, b) in enumerate([(1, 6), (6, 26), (26, 95), (95, 245)]):
            flux[start : i + 2048, k] = diff[:, a:b].mean(axis=1)
        energy[i : i + 2048] = np.sqrt(np.mean(frames[i : i + 2048] ** 2, axis=1))
    energy /= max(np.quantile(energy, 0.95), 1e-6)
    flux /= np.maximum(np.quantile(flux, 0.99, axis=0), 0.035)
    flux = ndimage.gaussian_filter1d(flux, 1, axis=0)
    novelty = flux @ [1.25, 0.9, 1, 0.75]
    floor = ndimage.median_filter(novelty, size=33)
    peaks = signal.find_peaks(
        novelty,
        distance=9,
        height=floor * 1.25 + 0.06,
        prominence=max(0.04, np.quantile(novelty, 0.95) * 0.09),
    )[0]
    peaks = peaks[energy[peaks] > 0.012]
    if len(peaks) < 5:
        raise ValueError("明瞭な発音が少なく、拍を推定できません")
    # Recover amplitude contrast lost to per-band normalization (quiet offbeat hats).
    loudness = ndimage.maximum_filter1d(energy, size=9)[peaks]
    strength = novelty[peaks] * (0.3 + 0.7 * np.sqrt(loudness))
    strength = np.minimum(strength / np.quantile(strength, 0.9), 1.6)
    return Features((peaks + 1) / FPS, strength, flux[peaks], energy, len(audio) / rate)


def estimate_tempo(f, start, end):
    keep = (f.times >= start) & (f.times < end)
    if keep.sum() < 5:
        return None
    # Match repeated accents over several beats. Short windows also track tempo changes.
    env = np.zeros(int((end - start) * FPS) + 2)
    env[np.rint((f.times[keep] - start) * FPS).astype(int)] = f.strength[keep]
    env = ndimage.gaussian_filter1d(env, 2)
    ac = signal.correlate(env, env, mode="full", method="fft")[len(env) - 1 :]
    ac /= np.maximum(1 - np.arange(len(ac)) / len(ac), 0.5)
    bpm = np.arange(65, 221, 0.1)
    scores = np.zeros_like(bpm)
    for multiple, weight in [(1, 1), (2, 0.65), (3, 0.35), (4, 0.45), (8, 0.23)]:
        scores += weight * np.interp(60 * FPS * multiple / bpm, np.arange(len(ac)), ac, right=0)
    scores *= np.exp(-0.22 * np.log(bpm / 128) ** 2)
    main = float(bpm[scores.argmax()])
    if end - start <= 8:
        return main
    # The loudest pulse can be every other beat, or every third eighth.
    # A faster clock needs supporting attacks on its *own* offbeats.
    t, w = f.times[keep], f.strength[keep]

    def pulse(tempo):
        origin, period = fit(f, start, end, tempo)
        ticks = (t - origin) / period

        def support(div):
            distance = abs(ticks * div - np.rint(ticks * div)) * period / div
            return np.average(np.maximum(0, 1 - distance / 0.032), weights=w)

        return support(1), support(2)

    beat, eighth = pulse(main)
    for factor in (2, 1.5):
        faster = main * factor
        if faster > 240:
            continue
        strong, both = pulse(faster)
        if (
            strong > max(0.18, beat * 0.93)
            and both - strong > 0.14
            and both > eighth + 0.12
            and (factor == 2 or strong > beat * 1.25)
        ):
            return faster
    return main


def fit(f, start, end, bpm, fixed=False):
    """Find a beat phase by voting, then refine its period on nearby transients."""
    mask = (f.times >= start) & (f.times < end)
    t, w = f.times[mask], f.strength[mask]
    period = 60 / bpm
    size = round(period * FPS)
    phase = np.rint(t % period / period * size).astype(int) % size
    votes = np.bincount(phase, weights=w, minlength=size)
    origin = (
        start // period * period
        + ndimage.gaussian_filter1d(votes, 3, mode="wrap").argmax() * period / size
    )
    for tol in (0.065, 0.042, 0.028):
        indices = np.rint((t - origin) / period)
        valid = abs(t - origin - indices * period) <= tol
        if valid.sum() < 4:
            break
        x, y, weights = indices[valid], t[valid], w[valid]
        if not fixed and np.ptp(x) >= 6:
            slope, _ = np.polyfit(x, y, 1, w=weights)
            if abs(60 / slope - bpm) < 1.5:
                period = slope
        origin = np.average(y - x * period, weights=weights)
    if not fixed:
        # Snap only if the change stays below 12 ms over the entire passage.
        rounded = round(60 / period, 1)
        if abs(rounded * period / 60 - 1) * (end - start) < 0.012:
            origin += (start + (end - start) / 2 - origin) / period * (period - 60 / rounded)
            period = 60 / rounded
    return origin, period


def passages(f, bpm):
    if bpm:
        return [fit(f, 0, f.duration, bpm, True)], [0, f.duration]
    main = estimate_tempo(f, 0, f.duration)
    if main is None:
        raise ValueError("テンポを推定できません。BPMを指定してください")
    windows = []
    for start in np.arange(0, f.duration - 7.99, 2):
        local = estimate_tempo(f, start, start + 8)
        if local:
            windows.append((start + 4, local))
    # Require consecutive votes to avoid following drum fills or isolated breaks.
    groups = []
    for center, local in windows:
        if not groups or abs(local / groups[-1][-1][1] - 1) > 0.018:
            groups.append([])
        groups[-1].append((center, local))
    regions = []
    for group in groups:
        if len(group) < 3:
            continue
        tempo = np.median([v for _, v in group])
        ref = regions[-1][2] if regions else main
        tempo = min(
            [v for v in (tempo / 2, tempo, tempo * 2) if 64 <= v <= 240],
            key=lambda v: abs(np.log(v / ref)),
        )
        if regions and abs(tempo / ref - 1) < 0.02:
            regions[-1][1] = group[-1][0]
        else:
            regions.append([group[0][0], group[-1][0], tempo])
    if len(regions) <= 1:
        return [fit(f, 0, f.duration, main)], [0, f.duration]
    cuts = [0] + [(a[1] + b[0]) / 2 for a, b in zip(regions, regions[1:])] + [f.duration]

    # A repeating dotted rhythm can look like a new tempo for several windows.
    # Require it to explain more attacks than the global pulse, accounting for
    # the higher chance of a match on faster grids.
    def support(start, end, tempo, division=2):
        phase, period = fit(f, start, end, tempo)
        mask = (f.times >= start) & (f.times < end)
        if not mask.any():
            return 0.0
        spacing = period / division
        delta = abs((f.times[mask] - phase + spacing / 2) % spacing - spacing / 2)
        return np.average(np.maximum(0, 1 - delta / 0.055), weights=f.strength[mask]) - 0.055 / spacing

    selected = []
    for start, end, (_, _, local) in zip(cuts, cuts[1:], regions):
        # A switch from straight eighths to triplets can look like a 3:4
        # tempo change. Keep the pulse if the triplet lattice explains it.
        ternary = min(abs(local / main - r) for r in (0.75, 4 / 3, 1.5, 2 / 3)) < 0.018
        if (
            abs(local / main - 1) < 0.015
            or support(start, end, local) < support(start, end, main) + 0.07
            or (ternary and support(start, end, local) < support(start, end, main, 3) + 0.07)
        ):
            local = main
        if not selected or abs(local / selected[-1][1] - 1) > 0.015:
            selected.append((start, local))
    cuts = [start for start, _ in selected] + [f.duration]
    return [fit(f, start, end, tempo) for (start, tempo), end in zip(selected, cuts[1:])], cuts


def grid(f, bpm=None, meter=None, offset=None):
    regions, cuts = passages(f, bpm)
    origin, period = regions[0]
    n = np.rint((f.times - origin) / period).astype(int)
    keep = (abs(f.times - origin - n * period) < 0.055) & (f.times < cuts[1])
    # Choose the most consistently accented beat. Prefer common time when ambiguous.
    accents = f.strength[keep] + 0.8 * f.bands[keep, 0]

    def accent(m):
        sums = np.bincount(n[keep] % m, weights=accents, minlength=m)
        # Missing beats carry no accent. Dividing by the number of detected
        # beats would let a single isolated transient win a whole song.
        score = sums
        return score.max() / max(score.mean(), 1e-6), int(score.argmax())

    if meter is None:
        meter = 3 if keep.sum() >= 12 and accent(3)[0] > 1.14 * accent(4)[0] else 4
    bar = period * meter
    start = origin + accent(meter)[1] * period
    first = f.times[f.strength >= 0.18][0]
    start += np.floor((first + 0.055 - start) / bar) * bar
    if offset is not None:
        start = -offset
    elif abs(start) < 0.012:
        start = 0.0
    if start >= f.duration or start < -bar - 1:
        raise ValueError("OFFSET が音源の範囲外です")
    edges = [float(start)]
    for i, (phase, step) in enumerate(regions):
        if i:
            # Join on a bar line. Spread small phase corrections over the preceding bar.
            correction = (phase - edges[-1] + step / 2) % step - step / 2
            if len(edges) > 1 and abs(correction) > 0.012:
                edges[-1] += correction
        count = (cuts[i + 1] - edges[-1]) / (meter * step)
        length = round(count) if i + 1 < len(regions) else int(np.ceil(count - 0.012 / (meter * step)))
        base = edges[-1]
        edges.extend(base + meter * step * k for k in range(1, length + 1))
    if len(edges) < 2:
        raise ValueError("有効な小節が見つかりません")
    return np.array(edges), meter
