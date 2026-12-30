"""Music-aware groups of bars and recovery before a landing."""

import numpy as np


def phrases(bars, hot, links):
    """Prefer a change of sound, break or reprise near a 4/8-bar boundary."""
    power = np.array([b.power for b in bars])

    def change(i):
        gap = abs(power[i - 2 : i].mean() - power[i : i + 2].mean())
        return gap + 0.28 * (i in links and i - 1 not in links) + 0.3 * (power[i - 1] < 0.22)

    bounds = [0] + [i for i in range(1, len(bars)) if hot[i] != hot[i - 1]] + [len(bars)]
    result = []
    for start, stop in zip(bounds, bounds[1:]):
        while stop - start > 8:
            choices = [start + k for k in range(4, 9) if stop - start - k >= 4]
            end = max(
                choices,
                key=lambda i: change(i) + 0.30 * ((i - start) % 4 == 0) + 0.08 * (i - start == 8),
            )
            result.append((start, end))
            start = end
        result.append((start, stop))
    return result


def arc(bars, spans, hot):
    """Derive relative energy and the approach to each peak from this performance."""
    means = np.array([np.mean([b.power for b in bars[a:z]]) for a, z in spans])
    reference = max(0.1, float(np.percentile(means, 75)))
    relative = means / reference
    result = []
    for j, (a, z) in enumerate(spans):
        r = relative[j]
        next_level = relative[j + 1] if j + 1 < len(spans) else r
        into_peak = z < len(bars) and hot[z] and not hot[a]
        if r < 0.45:
            label = "break"
        elif hot[a]:
            label = "peak" if r >= 0.8 else "chorus"
        elif into_peak or next_level - r > 0.18:
            label = "build"
        elif j == len(spans) - 1 and r < 0.85:
            label = "outro"
        elif j == 0:
            label = "intro"
        elif j and relative[j - 1] - r > 0.19:
            label = "release"
        else:
            label = "verse"
        result.append(dict(section=label, energy=round(float(r), 3)))
    return result


def shape_arc(bars, spans, arc, budget, lower):
    """Shift optional strikes towards supported peaks. Never fill a break to repay a deficit."""
    result = budget.copy()
    spare = []
    lifts = []
    for (a, z), entry in zip(spans, arc):
        label = entry["section"]
        for i in range(a, z):
            b = bars[i]
            if result[i] <= 0 or not b.hits:
                continue
            pos = (i - a + 0.5) / (z - a)
            if label in ("release", "break", "outro") or (label == "build" and pos < 0.4):
                if result[i] > max(2, lower[i]) and (label != "break" or result[i] >= 4):
                    spare.append((b.power, i))
            if label == "peak" or (label == "build" and 0.55 < pos < 0.93):
                strong = sum(q > 0.24 for q, j in b.hits.values())
                if strong > result[i] and b.power > 0.45:
                    lifts.append((b.power + 0.09 * (label == "build"), i))
    for (_, a), (_, b) in zip(sorted(spare), sorted(lifts, reverse=True)):
        result[a] -= 1
        result[b] += 1
    return result


def dynamics(bars, spans, hot, budgets, lower):
    """Move optional notes from quiet phrase tails to audible lifts."""
    result = budgets.copy()
    for start, end in spans:
        if end - start < 3:
            continue
        last = bars[end - 1]
        lift = end < len(bars) and (hot[end] != hot[end - 1] or bars[end].power > last.power * 1.15)
        if not lift and last.power >= bars[start].power * 0.87:
            continue
        shift = min(int(max(0, result[end - 1] - lower[end - 1])), 1 + int(lift))
        result[end - 1] -= shift
        for _ in range(shift):
            choices = [i for i in range(start, end - 1) if len(bars[i].hits) > result[i]]
            if not choices:
                break
            result[max(choices, key=lambda i: bars[i].power)] += 1
    return result


def runs(keys, bars, meter):
    groups = []
    for i, k in keys:
        beat = i * meter + k * meter / bars[i].division
        if not groups or beat - groups[-1][-1][0] > 0.50001:
            groups.append([])
        groups[-1].append((beat, bars[i].time(k), i, k))
    return groups


def breathe(chosen, bars, meter, spans, previous, level, endurance=False):
    """Break a prolonged stream before a strong pulse, keeping both end hits."""
    threshold = {6: 5.0, 7: 6.0, 8: 7.5, 9: 11.0, 10: 16.0}[level]
    if endurance:
        threshold *= 1.65
    ends = {end for _, end in spans}
    keys = [(i, k) for i, slots in enumerate(chosen) for k in sorted(slots)]
    for group in runs(keys, bars, meter):
        start = 0
        while group[-1][1] - group[start][1] > threshold * 1.15:
            choices = []
            for j in range(start + 3, len(group)):
                beat, t, i, k = group[j]
                elapsed = t - group[start][1]
                if elapsed < threshold * 0.52 or group[-1][1] - t < 1:
                    continue
                if elapsed > threshold * 1.32:
                    break
                if abs(beat - round(beat)) > 0.001:
                    continue
                edge = k == 0 and i in ends
                strength = bars[i].hits.get(k, (0.0,))[0]
                if strength < 0.48 and not (edge and strength > 0.32):
                    continue
                a = j - 1
                while a > start and beat - group[a - 1][0] <= 0.50001:
                    a -= 1
                if j - a > 2 or a <= start:
                    continue
                costs = [
                    bars[bi].hits.get(bk, (0.0,))[0] + 0.32 * ((bi, bk) in previous)
                    for _, _, bi, bk in group[a:j]
                ]
                if max(costs) > strength + 0.15:
                    continue
                score = (
                    strength
                    + 0.56 * edge
                    + 0.16 * (k == 0)
                    - sum(costs) * 0.65
                    - abs(elapsed / threshold - 0.9)
                )
                if score > 0.10:
                    choices.append((score, a, j))
            if not choices:
                break
            _, a, j = max(choices)
            for _, _, bi, bk in group[a:j]:
                chosen[bi].remove(bk)
            start = j


def continuous(events, bars, meter):
    """Longest stretch at eighth-note spacing or closer, across bar lines."""
    span = max(runs(events, bars, meter), key=lambda g: g[-1][1] - g[0][1])
    return dict(
        seconds=round(float(span[-1][1] - span[0][1]), 3),
        hits=len(span),
        bars=[span[0][2] + 1, span[-1][2] + 1],
    )
