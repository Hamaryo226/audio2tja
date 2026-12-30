"""Find returns in this recording and develop gestures from its own attacks."""

from collections import Counter

import numpy as np
import stems


def similarity(f, bars, meter):
    """Bar self-similarity independent of binary/ternary quantization and small timing errors."""
    size = meter * 12
    vectors = np.zeros((len(bars), size, 5))
    for i, b in enumerate(bars):
        a, z = np.searchsorted(f.times, [b.start - 0.024, b.start + b.length - 0.024])
        for j in range(a, z):
            at = (f.times[j] - b.start) * size / b.length
            slot = round(at)
            if not 0 <= slot < size:
                continue
            band = f.bands[j]
            value = np.r_[1.0, band / (np.linalg.norm(band) + 0.001)] * np.sqrt(f.strength[j])
            vectors[i, slot] = np.maximum(vectors[i, slot], value)
    # Permit a shifted consonant, but distinguish neighboring sixteenths.
    vectors[:, 1:] += vectors[:, :-1] * 0.40
    vectors[:, :-1] += vectors[:, 1:] * 0.40
    flat = vectors.reshape(len(bars), -1)
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-8)
    return flat @ flat.T


def grid_choice(i, evidence, sim):
    """A matching pair of bars may resolve a near tie, never overrule a clear beat."""
    tri, straight = evidence[i][:2]
    if tri > 1.23 * straight + 0.36:
        return 3, None
    if tri < 0.65 or tri < 0.93 * straight:
        return 4, None
    best = 0.79
    source = None
    for other in np.flatnonzero(sim[i] > 0.74):
        j = int(other)
        a, b = evidence[j][:2]
        if i == j or a <= 1.23 * b + 0.36:
            continue
        context = max(
            (sim[i + d, j + d] for d in (-1, 1) if 0 <= i + d < len(sim) and 0 <= j + d < len(sim)),
            default=0.0,
        )
        score = (sim[i, j] + context) / 2
        if score > best:
            source, best = j, score
    return (3, source) if source is not None else (4, None)


def returns(bars, similarity):
    """Non-overlapping destinations, each referring to an earlier 2–8 bar phrase."""
    n = len(bars)
    candidates = []
    for gap in range(2, n):
        match = similarity.diagonal(gap)
        for j in np.flatnonzero(match > 0.73):
            j = int(j)
            i = j + gap
            if min(len(bars[i].hits), len(bars[j].hits)) < 3:
                continue
            for width in (8, 6, 4, 3, 2):
                if width > min(n - i, gap):
                    continue
                seq = match[j : j + width]
                if min(seq) < 0.58 or seq.mean() < 0.76:
                    continue
                score = (
                    float(seq.mean()) + 0.016 * width + 0.025 * (gap % 2 == 0) + 0.015 * (gap % 4 == 0)
                )
                candidates.append((score, i, j, width))
                break
    covered = set()
    spans = []
    for score, i, j, width in sorted(candidates, key=lambda p: (-p[0], p[1], p[2])):
        dest = set(range(i, i + width))
        if not dest & covered:
            spans.append((i, j, width))
            covered.update(dest)
    return sorted(spans)


def local_links(bars, links, spans, similarity):
    """Prefer the same instrument's recent answer to a distant copy of the chorus."""
    linked = dict(links)
    for first, source, width in spans:
        for d in range(width):
            i, j = first + d, source + d
            if bars[i].division == bars[j].division and similarity[i, j] >= 0.76:
                linked[i] = (j, float(similarity[i, j]))
    for i, b in enumerate(bars):
        if len(b.hits) < 4:
            continue
        recent = [
            (float(similarity[i, j]), j)
            for j in range(max(0, i - 16), i)
            if bars[j].division == b.division and len(bars[j].hits) >= 4
        ]
        if not recent:
            continue
        score, j = max(recent)
        if score >= 0.76 and score + 0.065 >= linked.get(i, (None, 0))[1]:
            linked[i] = (j, score)
    return dict(sorted(linked.items()))


def single_returns(events, bars, predictions, echoes):
    bybar = [[] for _ in bars]
    for i, k in sorted(events):
        bybar[i].append((k, events[i, k] in "13"))
    eligible = [i for i, row in enumerate(bybar) if i and len(row) >= 4]
    count = sum(bybar[i] in bybar[max(0, i - 16) : i] for i in eligible)
    if not eligible or count >= 0.16 * len(eligible):
        return []
    taken = {entry["bar"] - 1 for entry in echoes if entry["beats"] == 4}
    candidates = []
    for i in eligible:
        j = int(predictions["sources"][i])
        score = predictions["repeat"][i]
        if i in taken or j >= i or score < 0.19 or len(bybar[j]) < 4 or bybar[i] == bybar[j]:
            continue
        if bybar[max(0, i - 12) : i].count(bybar[j]) >= 2:
            continue
        candidates.append((score, i, j))
    return sorted(
        (i, j, 1) for _, i, j in sorted(candidates, reverse=True)[: max(1, len(eligible) // 6)]
    )


def reuse(events, bars, f, meter, spans, similarity, blocked, prior, level, locked):
    """Prefer an earlier realization where the attacks still agree, vary the answering beat."""
    bybar = [{} for _ in bars]
    for (i, k), c in events.items():
        bybar[i][k] = c
    changed = []
    limit = {6: 4, 7: 5, 8: 9, 9: 16, 10: 25}[level]
    for first, source, width in spans:
        confidence = np.mean([similarity[first + t, source + t] for t in range(width)])
        for offset in range(width):
            i, j = first + offset, source + offset
            b = bars[i]
            if i in locked or b.division != bars[j].division or similarity[i, j] < 0.70:
                continue
            src, dst = bybar[j], bybar[i]
            if min(len(src), len(dst)) < 3 or abs(len(src) - len(dst)) > 3:
                continue
            # Never repeat across silence, a roll, or the ends of the audio.
            if any((i, k) in blocked or (j, k) in blocked for k in range(b.division)):
                continue
            strong = {k for k, (q, _) in b.hits.items() if q >= 0.82}
            close = similarity[i, j] > 0.77 and abs(b.power - bars[j].power) < 0.18
            echo_pair = (
                confidence > 0.78 and similarity[i, j] > 0.75 and len(src.keys() ^ dst.keys()) <= 3
            )
            shared_sound = {
                k
                for k, (q, _) in b.hits.items()
                if k in bars[j].hits and abs(q - bars[j].hits[k][0]) < 0.25 and (close or echo_pair)
            }
            sub = b.division // meter
            copies = sum(src.keys() == other.keys() for other in bybar[max(0, i - 12) : i])
            cadence = width >= 4 and offset == width - 1
            literal = confidence > 0.94 and similarity[i, j] > 0.94
            stops = (b.division, b.division - sub, sub * 2)
            if not literal and (copies >= 3 or cadence):
                stops = stops[2:] if copies >= 3 else stops[1:]
            for stop in stops:
                ref = {k for k in src if k < stop}
                here = {k for k in dst if k < stop}
                if len(ref) < 3 or len(ref ^ here) > max(3, len(ref | here) * 0.44):
                    continue
                if abs(len(ref) - len(here)) > 2 or (strong & here) - ref:
                    continue
                # A quieter earlier response is a poor template for a denser return.
                if (
                    len(ref) < len(here)
                    and b.power > bars[j].power * 0.98
                    and any(b.hits.get(k, (0,))[0] > 0.35 for k in here - ref - shared_sound)
                ):
                    continue
                if any(
                    dst[k] in "34"
                    or (
                        (i, k) in prior
                        and (
                            f.parts is None
                            or k % sub == 0
                            or (k not in shared_sound and b.hits.get(k, (0,))[0] > 0.42)
                        )
                    )
                    for k in here - ref
                ):
                    continue
                if any(
                    not 0 <= b.time(k) < f.duration
                    or (
                        (
                            k not in b.hits
                            or b.hits[k][0] < 0.15
                            or abs(f.times[b.hits[k][1]] - b.time(k)) > 0.030
                        )
                        and not (echo_pair and max(stems.at(f, b.time(k))) > 0.45)
                    )
                    for k in ref - here
                ):
                    continue
                if stop == b.division and similarity[i, j] < 0.75 and ref != here:
                    continue
                proposal = {k: c for k, c in dst.items() if k >= stop}
                for k in ref:
                    # Keep a contrasting strong accent or a new big-note gesture.
                    if k in dst and (
                        (dst[k] in "34" and k not in shared_sound and not echo_pair)
                        or (k in strong and k not in bars[j].hits)
                        or (k == 0 and dst[k] != src[k] and not echo_pair and similarity[i, j] < 0.83)
                    ):
                        proposal[k] = dst[k]
                    else:
                        proposal[k] = str(1 + (src[k] in "24") + 2 * (dst.get(k, "0") in "34"))
                if sub == 4 and ref != here:
                    neighbors = [
                        a * 4 * meter + k
                        for a in range(max(0, i - 1), min(i + 2, len(bars)))
                        if bars[a].division == 4 * meter
                        for k in (proposal if a == i else bybar[a])
                    ]
                    ticks = set(neighbors)
                    if any(
                        all(start + x in ticks for x in range(limit + 1))
                        for start in ticks
                        if start < i * b.division + b.division and start + limit >= i * b.division
                    ):
                        continue
                for k in here:
                    del events[i, k]
                bybar[i] = proposal
                events.update({(i, k): v for k, v in proposal.items()})
                changed.append(
                    dict(bar=i + 1, source=j + 1, beats=stop // sub, answer=bool(stop < b.division))
                )
                break
    return changed


def develop(events, bars, meter, hot, locked):
    """Introduce a short figure from the opening half, then recognize it in a longer fill."""
    groups = []
    group = []
    last = None
    for i, k in sorted(events):
        tick = i * meter + k * meter / bars[i].division
        if last is not None and abs(tick - last - 0.25) > 1e-6:
            if len(group) >= 3:
                groups.append(group)
            group = []
        group.append((i, k))
        last = tick
    if len(group) >= 3:
        groups.append(group)

    def colors(keys):
        return "".join("1" if events[key] in "13" else "2" for key in keys)

    examples = {}
    per_bar = Counter(g[0][0] for g in groups)
    for g in groups:
        if len(g) not in (3, 4) or len(set(colors(g))) < 2:
            continue
        i, k = g[0]
        beat = round(k * meter * 12 / bars[i].division) % 12
        key = (colors(g), beat)
        examples.setdefault(key, []).append(g)
    candidates = []
    for (pattern, phase), instances in examples.items():
        intro = instances[0]
        if len(instances) < 2 or intro[0][0] >= len(bars) * 0.55:
            continue
        for group in groups:
            i, k = group[0]
            if i <= intro[0][0] + 2 or len(group) < len(pattern):
                continue
            if len(group) == len(pattern) and (not hot[i] or per_bar[i] < 2):
                continue
            practice = next((g for g in instances if intro[0][0] < g[0][0] < i), None)
            if practice is None:
                continue
            if round(k * meter * 12 / bars[i].division) % 12 != phase:
                continue
            prefix = group[: len(pattern)]
            diff = [key for key, c, d in zip(prefix, colors(prefix), pattern) if c != d]
            if len(diff) > 1 or any(
                a in locked or x == 0 or events[a, x] in "34" or bars[a].hits.get(x, (0,))[0] > 0.58
                for a, x in diff
            ):
                continue
            score = (
                min(len(instances), 8) * 0.18
                + 1.1 * hot[i]
                + i / len(bars)
                + 0.12 * min(12, len(group))
                + 1.0 * (len(group) > len(pattern))
            )
            candidates.append((score - len(diff) * 0.18, pattern, intro, practice, prefix))
    if not candidates:
        return None, set()
    _, pattern, intro, practice, peak = max(candidates)
    for key, c in zip(peak, pattern):
        events[key] = c
    return dict(
        figure=pattern,
        introduction=intro[0][0] + 1,
        practice=practice[0][0] + 1,
        development=peak[0][0] + 1,
    ), set(intro + practice + peak)


def cycle(pattern):
    """Recognize at least three mixed repeats, aligned to the start of a run."""
    for width in (3, 4, 5, 6):
        if len(pattern) < 3 * width or pattern[width:] != pattern[:-width]:
            continue
        cell = pattern[:width]
        if len(set(cell)) == 2 and any(a != b for a, b in zip(cell[::2], cell[1::2])):
            return True
    return False


def intentional(rows, bars, meter):
    """Repeated cross-hand gestures have their own musical function."""
    held = set()
    stream = []
    previous = None
    for i, (row, b) in enumerate(zip(rows, bars)):
        for k, c in enumerate(row):
            if c == "0":
                continue
            beat = i * meter + k * meter / b.division
            if c not in "12" or previous is None or abs(beat - previous - 0.25) > 0.0001:
                stream = []
            previous = beat
            if c in "12":
                stream.append((i, k, c))
            for width in (3, 4, 5, 6):
                if len(stream) >= 3 * width and len(stream) % width == 0:
                    phrase = stream[-3 * width :]
                    if cycle("".join(x[2] for x in phrase)):
                        held.update((a, x) for a, x, _ in phrase)
                        break
    return held
