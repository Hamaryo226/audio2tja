"""Verify phrase decisions against the audio and the final alternating hand order."""

from bisect import bisect_left

import motifs
import numpy as np
import stems
from analysis import FPS


def quiet_edges(f, bars):
    """Ignore weak pre-roll noise and trailing reverberation, never an interior rest."""
    hits = [(i, k, q, j) for i, b in enumerate(bars) for k, (q, j) in sorted(b.hits.items())]
    if len(hits) < 8:
        return set()
    reject = set()
    for tail in (False, True):
        for i, k, q, j in reversed(hits) if tail else hits:
            t = bars[i].time(k)
            a = max(0, round(t * FPS))
            window = f.energy[max(0, a - 6) : a + 12]
            if not len(window) or q > 0.29 or f.strength[j] >= 0.34:
                break
            release = (
                tail
                and q < 0.21
                and len(window) >= 10
                and np.mean(window[-5:]) < 0.73 * np.mean(window[:5])
                and abs(t - f.times[j]) > 0.024
            )
            if (np.max(window) > 0.31 and not release) or np.max(stems.at(f, t)) > 0.47:
                break
            # A weak but distinct pickup after silence deserves its own attack.
            if max(window) > 0.16 and f.strength[j] > 0.20 and window[-1] > window[0] * 1.5:
                break
            reject.add((i, k))
    return reject if len(hits) - len(reject) >= 4 else set()


def relieve_bridges(events, bars, meter, level, prior, locked):
    """Separate a long joined run at an inferred filler, keeping the sounded strokes."""
    groups = []
    last = -1.0
    for i, k in sorted(events):
        beat = i * meter + k * meter / bars[i].division
        if abs(beat - last - 0.25) > 0.0001:
            groups.append([])
        groups[-1].append((i, k))
        last = beat
    removed = []
    limit = {6: 4, 7: 5, 8: 9, 9: 17, 10: 25}[level]
    while groups:
        group = groups.pop()
        if len(group) <= limit:
            continue
        if motifs.cycle("".join(events[key] for key in group)):
            continue
        options = []
        for index, (i, k) in enumerate(group[2:-2], 2):
            if k == 0 or i in locked or k in bars[i].hits or events[i, k] in "34":
                continue
            cost = abs(index - (len(group) - 1) / 2) + 0.8 * ((i, k) in prior)
            options.append((cost, index))
        if options:
            _, at = min(options)
            i, k = group[at]
            del events[i, k]
            removed.append([i + 1, k])
            groups.extend((group[:at], group[at + 1 :]))
    return sorted(removed)


def parts_under_roll(f, bars, rolls, blocked, edit):
    """Give a drum response its own notes. Keep real sustains and long open rolls."""
    if f.separation != "demucs" or not rolls:
        return rolls, blocked, []
    keep, changes = [], []
    avoid = blocked.copy()
    for start, end, code, dur in rolls:
        slots = [
            (i, k)
            for i in range(start[0], end[0] + 1)
            for k in range(bars[i].division)
            if start <= (i, k) <= end
        ]
        time = np.array([bars[i].time(k) for i, k in slots])
        parts = np.stack([stems.at(f, t) for t in time])
        drums = parts[:, 1:3].max(axis=1)
        accents = np.flatnonzero((drums >= 0.54) & (time - time[0] >= 0.12))
        clear = sum(bars[i].hits.get(k, (0,))[0] > 0.25 for i, k in slots[1:])
        # Look for an articulated rhythm, not merely a loud crash at the end.
        response = len(accents) >= 3 and clear >= 4
        # A steady backing beat under a melodic hold can remain a roll on Oni.
        if not edit and response and (np.all(np.diff(accents) == 2) or len(accents) >= 6):
            response = False
        crowded = clear >= len(slots) * 0.56 and (len(accents) >= 2 or (parts[1:, 4] > 0.5).sum() >= 3)
        # Preserve the opening gesture, especially a sung or percussive pickup.
        opening = start[0] == 0 and clear >= 4 and (parts[0, 0] > 0.35 or parts[0, 1] > 0.75)
        if dur > 1.65 or not (opening or response or (edit and crowded)):
            keep.append((start, end, code, dur))
            continue
        avoid.difference_update(slots)
        # When there is room to play both, release before the first response.
        z = int(np.searchsorted(time, time[accents[0]] - 0.145, side="right") - 1) if response else -1
        if not edit and not opening and z > 0 and time[z] - time[0] >= 0.54:
            length = float(time[z] - time[0])
            keep.append((start, slots[z], code, length))
            avoid.update(slots[: z + 1])
            action = "shortened"
        else:
            action = "rhythm"
        changes.append(dict(bar=start[0] + 1, slot=start[1], action=action))
    return keep, avoid, changes


def uncertain_attacks(f, bars):
    """Do not inherit a weak, poorly timed onset from a lower course in a quiet break."""
    if f.parts is None:
        return set()
    return {
        (i, k)
        for i, b in enumerate(bars)
        if b.power < 0.55 and any(q > 0.33 for q, j in b.hits.values())
        for k, (q, j) in b.hits.items()
        if q < 0.23 and abs(f.times[j] - b.time(k)) > 0.033 and max(stems.at(f, b.time(k))) < 0.46
    }


def restore_attacks(events, bars, f, roles, excluded, target, meter, level):
    """Spend a density shortfall only on well-timed, audible internal subdivisions."""
    if level < 8 or not events or f.parts is None:
        return []
    by_time = sorted((bars[i].time(k), c) for (i, k), c in events.items())
    times = [t for t, _ in by_time]
    span = times[-1] - times[0]
    if span < 12 or (len(events) - 1) / span >= target["low"]:
        return []
    need = min(round(0.04 * len(events)), int(np.ceil(span * target["density"])) + 1 - len(events))
    candidates = []
    for i, b in enumerate(bars):
        if b.division != 4 * meter or b.power < 0.35:
            continue
        for k, (q, j) in b.hits.items():
            if (i, k) in events or (i, k) in excluded or q < 0.26:
                continue
            t = b.time(k)
            if abs(f.times[j] - t) > min(0.028, 0.3 * b.length / b.division):
                continue
            parts = stems.at(f, t)
            salience = stems.salience(parts, roles[i])
            evidence = q + 0.45 * salience + 0.20 * max(parts)
            if max(parts) < 0.36 or evidence < 0.57:
                continue
            if q < 0.3 and max(parts) < 0.62:
                continue
            # Stay within one beat between real notes. Recheck the joined stream
            # with breathe() before accepting any additional attack.
            p = bisect_left(times, t)
            if p == 0 or p == len(times):
                continue
            step = b.length / b.division
            neighbors = by_time[p - 1 : p + 1]
            if times[p] - times[p - 1] > 4.01 * step or not all(
                0.99 * step <= abs(other - t) and (c in "12" or abs(other - t) >= 0.128)
                for other, c in neighbors
            ):
                continue
            kick, snare, bass = parts[1:4]
            color = "1" if kick + 0.6 * bass > snare + 0.35 * parts[5] else "2"
            candidates.append((float(evidence), i, k, color))
    restored = []
    used = {}
    for _, i, k, color in sorted(candidates, reverse=True):
        if len(restored) >= need:
            break
        if i in used and (level < 10 or len(used[i]) == 2 or min(abs(k - x) for x in used[i]) < 4):
            continue
        step = bars[i].length / bars[i].division
        t = bars[i].time(k)
        # Check all windows containing this addition, including bar lines.
        nearby = np.array([s for s in times if abs(s - t) < 4])
        local = np.sort(np.append(nearby, t))
        if max(np.searchsorted(local, local + 3.999999) - np.arange(len(local))) > 4 * target["peak"]:
            continue
        run = 1
        for direction in (-1, 1):
            for gap in np.diff(np.r_[0, np.sort((local - t)[(local - t) * direction > 0] * direction)]):
                if gap > step + 0.0001:
                    break
                run += 1
        if run > max(5, round(target["run16"])):
            continue
        events[i, k] = color
        times.append(t)
        used.setdefault(i, []).append(k)
        restored.append([i + 1, k])
    return restored


def ornaments(rolls, bars, f, hot, meter, showcase):
    """A timed balloon needs a clear landing. Leave a sustained phrase open."""
    result = []
    for start, end, kind, length in rolls:
        i, k = start
        j, z = end
        t = bars[j].time(z)
        beat = bars[j].length / meter
        strong = any(
            q > 0.63 and 0.14 <= b.time(x) - t <= max(0.5, beat)
            for b in bars[j : j + 2]
            for x, (q, _) in b.hits.items()
        )
        lift = j + 1 < len(bars) and not hot[j] and hot[j + 1]
        phrase = f.energy[max(0, round(bars[i].time(k) * FPS)) : round(t * FPS)]
        held = len(phrase) > 10 and np.std(phrase) < 0.13 * np.mean(phrase)
        if kind == "7" and (length < 0.52 or not strong or (held and not lift)):
            kind = "5"
        elif showcase and lift and strong and length >= 0.78 and not held:
            kind = "7"
        elif kind == "5" and showcase and length > 0.72 and bars[i].hits.get(k, (0,))[0] > 0.78:
            kind = "6"
        result.append((start, end, kind, length))
    return result


def hook_groups(f, bars, ranges, meter):
    """Match returning two-bar openings by voice or by melodic and bass attacks."""
    if f.separation != "demucs":
        return []
    descriptors = {}
    groups = []
    starts = {a: b for a, b in ranges}
    # An opening vocal pickup can precede the first Go-Go by many measures.
    # Only compare a sung introduction with the already selected choruses.
    if f.vocals is not None and starts and min(starts) >= 2:
        for i, b in enumerate(bars[: min(4, min(starts) - 1)]):
            if sum(_voice_peak(f, b, k) > 0.42 for k in b.hits) >= 3:
                starts[i] = i + 2
                break
    for a, b in sorted(starts.items()):
        if b - a < 2 or any(bar.division != 4 * meter for bar in bars[a : a + 2]):
            continue
        trace = np.stack(
            [
                stems.at(f, bar.start + bar.length * k / (meter * 8))
                for bar in bars[a : a + 2]
                for k in range(meter * 8)
            ]
        )
        # Reject a constant backing texture. A matching kick alone isn't a hook.
        descriptors[a] = trace
        for group in groups:
            if a - group[-1] < 2:
                continue
            old = descriptors[group[0]]
            var = np.minimum(trace.std(axis=0), old.std(axis=0))
            both = np.minimum(trace.mean(axis=0), old.mean(axis=0))
            sim = (trace * old).sum(axis=0) / np.maximum(
                np.linalg.norm(trace, axis=0) * np.linalg.norm(old, axis=0), 1e-6
            )
            vocal = var[0] > 0.10 and both[0] > 0.09 and sim[0] > 0.89
            instrumental = (
                var[4] > 0.10
                and both[4] > 0.13
                and sim[4] > 0.93
                and sim[3] > 0.85
                and max(trace[:, 0].mean(), old[:, 0].mean()) < 0.14
            )
            if vocal or instrumental:
                group.append(a)
                break
        else:
            groups.append([a])
    return [group for group in groups if len(group) > 1]


def align_hooks(f, bars, groups, events, excluded, meter, level):
    """Compare existing two-beat gestures. Keep the second half free for a response."""
    locked = set()
    for group in groups:
        for delta in (0, 1):
            opening = [a + delta for a in group]
            if any(
                (i, k) in excluded or not 0 <= bars[i].time(k) < f.duration
                for i in opening
                for k in range(8)
            ):
                continue
            patterns = [tuple(events.get((i, k), "0") for k in range(8)) for i in opening]
            sizes = [sum(c != "0" for c in row) for row in patterns]
            if min(sizes) < 2 or max(sizes) - min(sizes) > 3:
                continue
            parts = np.array([[stems.at(f, bars[i].time(k)) for k in range(8)] for i in opening])
            attack = np.maximum(parts[:, :, 0], 0.70 * parts[:, :, 4])
            support = np.maximum(attack, 0.65 * parts[:, :, 1:4].max(axis=2))
            heard = np.maximum(
                support, [[bars[i].hits.get(k, (0,))[0] for k in range(8)] for i in opening]
            )
            # If both beats articulate the same syllabic rhythm, also audition a
            # repeated gesture from a single beat. Allow small vocal timing offsets.
            alternatives = list(patterns)
            if level >= 7 and all(bars[i].division == 4 * meter for i in opening):
                voice = np.array([[_voice_peak(f, bars[i], k) for k in range(8)] for i in opening])
                paired = np.median(voice.reshape(-1, 2, 4), axis=0)
                common = paired.min(axis=0)
                if sum(common > 0.36) >= 2 and np.mean(abs(paired[0] - paired[1])) < 0.28:
                    attack = np.maximum(attack, voice)
                    heard = np.maximum(heard, voice)
                    for row in patterns:
                        for beat in (row[:4], row[4:]):
                            slots = np.array([c != "0" for c in beat])
                            if 2 <= sum(slots) <= 3 and np.min(common[slots]) > 0.33:
                                alternatives.append(beat * 2)
            candidates = []
            for pattern in alternatives:
                positions = np.array([c != "0" for c in pattern])
                if not positions.any() or np.any(heard[:, positions] < 0.14):
                    continue
                # Do not replace a new emphatic attack or create a longer rush across a seam.
                if np.any(heard[:, ~positions] > 1.05):
                    continue
                if any(any(c in "34" and not pos for c, pos in zip(row, positions)) for row in patterns):
                    continue
                left = next((j for j, c in enumerate(pattern) if c == "0"), 8)
                right = next((j for j, c in enumerate(reversed(pattern)) if c == "0"), 8)
                limit = {6: 4, 7: 5, 8: 9, 9: 16, 10: 24}[level]
                if any(_joined_run(events, bars, i, left, right) > limit for i in opening):
                    continue
                shared = sum(sum(x == y for x, y in zip(pattern, row)) for row in patterns) / len(
                    patterns
                )
                score = (
                    (attack[:, positions] - 0.3).sum() / len(opening)
                    + 0.2 * shared
                    - 0.18 * abs(sum(positions) - np.median(sizes))
                    + 0.7 * (pattern not in patterns)
                )
                candidates.append((score, pattern))
            if not candidates:
                continue
            best = max(candidates, key=lambda pair: pair[0])[1]
            for i in opening:
                locked.add(i)
                for k, c in enumerate(best):
                    if c == "0":
                        events.pop((i, k), None)
                    else:
                        big = events.get((i, k)) in ("3", "4")
                        events[i, k] = str(1 + (int(c) - 1) % 2 + 2 * big)
    return locked


def landings(f, bars, events, excluded, level, meter):
    """Keep the last audible hit and syncopated drum returns after a break."""
    if not events or f.separation != "demucs":
        return []
    chosen = []

    def place(i, k):
        b = bars[i]
        if (i, k) in excluded or not 0 <= b.time(k) < f.duration:
            return
        if (i, k) not in events:
            events[i, k] = "1"
            chosen.append([i + 1, k])

    for i, b in enumerate(bars):
        if not i or bars[i - 1].power > 0.35 or b.power < 0.55 or b.division != meter * 4 or level < 8:
            continue
        # A repeated dotted-eighth pulse is easy to lose when the previous bar
        # is quiet and levels are estimated over a smoothed envelope.
        kicks = {k for k, (q, j) in b.hits.items() if q >= 0.27 and stems.at(f, b.time(k))[1] >= 0.65}
        for k in sorted(kicks):
            if {k + 3, k + 6} <= kicks:
                for slot in (k, k + 3, k + 6):
                    if not any((i, slot + x) in events for x in (-1, 1)) or level >= 9:
                        place(i, slot)
    final = max(events)
    tail = sorted(
        (i, k)
        for i, b in enumerate(bars)
        if b.start + b.length >= f.duration - 12
        for k, (q, _) in b.hits.items()
        if (i, k) >= final
        and (i, k) not in excluded
        and q >= 0.56
        and max(stems.at(f, b.time(k))[1:3]) >= 0.60
    )
    for i, k in tail[-2:]:
        t = bars[i].time(k)
        last, slot = tail[-1]
        if bars[last].time(slot) - t > 0.51 * bars[i].length / meter:
            continue
        if (i, k) not in events and all(
            abs(bars[a].time(x) - t) >= 0.46 * bars[i].length / meter for a, x in events
        ):
            place(i, k)
    return chosen


def _voice_peak(f, b, k):
    mid = round(b.time(k) * FPS) - 1
    radius = min(8, round(0.36 * b.length / b.division * FPS))
    return np.max(f.parts[max(0, mid - radius) : mid + radius + 1, 0], initial=0.0)


def _joined_run(events, bars, i, left, right):
    prev = _edge(events, i - 1, bars[i - 1].division - 1, -1) if left and i else 0
    following = _edge(events, i, 8, 1) if right else 0
    return prev + 8 + following if left == 8 else max(prev + left, right + following)


def _edge(events, i, start, step):
    n = 0
    while (i, start + n * step) in events:
        n += 1
    return n


def downbeat_share(events):
    heads = [c for (i, k), c in events.items() if k == 0]
    return round(100 * sum(c in "13" for c in heads) / len(heads), 2) if heads else None


def _contrast(rows, hits, color, protected, f):
    """Keep an even stream unless the separated percussion changes timbre."""
    accents = {}
    start = 0
    for p, (_, _, t) in enumerate(hits):
        if p + 1 < len(hits) and color[p] == color[p + 1] and hits[p + 1][2] - t < 0.12:
            continue
        if p - start >= 5:
            options = []
            for j in range(start + 1, p):
                a, x, time = hits[j]
                if a in protected or (a, x) in protected or rows[a][x] in "34":
                    continue
                _, kick, snare, bass, _, fx = stems.at(f, time)
                contrast = max(kick, bass) - max(snare, 0.85 * fx)
                strength = contrast if color[j] == 0 else -contrast
                if strength > 0.5:
                    options.append((strength - 0.04 * abs(2 * j - p - start), j))
            if options:
                _, j = max(options)
                a, x, _ = hits[j]
                color[j] = 1 - color[j]
                rows[a] = rows[a][:x] + str(2 - color[j]) + rows[a][x + 1 :]
                accents[j] = [a + 1, x]
        start = p + 1
    return accents


def movement(rows, bars, level, protected=(), adjust=False, f=None, marked=(), meter=4):
    """Limit repeated same-hand switches after joining phrases and fitting tuplets."""
    hits = [
        (i, k, b.time(k))
        for i, (b, row) in enumerate(zip(bars, rows))
        for k, c in enumerate(row)
        if c in "1234"
    ]
    color = [int(rows[i][k]) % 2 for i, k, t in hits]
    limit = 3 if level <= 8 else 4
    edits = []
    deliberate = motifs.intentional(rows, bars, meter)
    protected = set(protected) | set(marked) | deliberate
    accents = {}
    if adjust and level >= 9 and f is not None and f.separation == "demucs":
        accents = _contrast(rows, hits, color, protected, f)

    def streaks():
        for side in (0, 1):
            for j in range(side + 2 * limit, len(hits), 2):
                if all(
                    hits[k][2] - hits[k - 2][2] < 0.23 and color[k] != color[k - 2]
                    for k in range(j, j - 2 * limit, -2)
                ):
                    yield j

    if adjust:
        for j in streaks():
            options = []
            # Revoice an interior stroke only. This removes two moves for one hand
            # without changing either endpoint, the other hand, or the rhythm.
            for p in range(j - 2, j - 2 * limit, -2):
                i, k, t = hits[p]
                if (
                    p in accents
                    or i in protected
                    or (i, k) in protected
                    or rows[i][k] in "34"
                    or color[p] == color[p - 2]
                    or color[p] == color[p + 2]
                ):
                    continue
                q = bars[i].hits.get(k, (0,))[0]
                if q > 0.72 or (
                    p >= 2 and p + 2 < len(hits) and color[p - 1] == color[p + 1] == color[p - 2]
                ):
                    continue
                options.append((q, p))
            if options:
                _, p = min(options)
                i, k, _ = hits[p]
                color[p] = 1 - color[p]
                rows[i] = rows[i][:k] + str(2 - color[p]) + rows[i][k + 1 :]
                edits.append([i + 1, k])
    return dict(
        changes=edits,
        deliberate_hits=len(deliberate),
        contrast_accents=list(accents.values()),
        rapid_switch_windows=sum(1 for _ in streaks()),
    )
