"""Resolve pickups, natural breaks and vocal sustains in seconds across measure lines."""

import numpy as np
import vocal
import stems
from analysis import FPS


def pickups(events, bars, meter, excluded, f, roles, level):
    """Join a weak-beat pair to its landing only when all attacks can be heard."""
    if level < 7:
        return []
    changed = []
    for i, b in enumerate(bars[:-1]):
        nxt = bars[i + 1]
        if b.division != 4 * meter or nxt.division != b.division:
            continue
        head = (i + 1, 0)
        tail = (i, b.division - 1)
        before = (i, b.division - 2)
        if head not in events or before not in events or tail in excluded:
            continue
        if events[head] in "34" or events[before] in "34":
            continue
        if (i, b.division - 3) in events or (i + 1, 1) in events:
            continue
        q, j = b.hits.get(tail[1], (0, 0))
        t = b.time(tail[1])
        if q < 0.36 or not 0 < t < f.duration or abs(f.times[j] - t) > 0.024:
            continue
        if nxt.hits.get(0, (0,))[0] < 0.56 or b.length / b.division < 0.065:
            continue
        stress, hold, breath = vocal.at(f, t)
        if roles[i] == "vocal" and (hold or breath or stress < 0.32):
            continue
        if q < 0.52 and stress < 0.4:
            continue
        if tail in events:
            changed.append(i + 1)
            continue
        events[tail] = events[before]
        changed.append(i + 1)
    return changed


def times(events, bars, rolls):
    hits = [(bars[i].time(k), (i, k)) for i, k in events]
    for (i, k), (j, z), _, _ in rolls:
        a, b = bars[i].time(k), bars[j].time(z)
        # A sustained roll is exertion. It cannot pay for a rest by itself.
        hits.extend((t, None) for t in np.linspace(a, b, 2 + int((b - a) / 0.21)))
    return sorted(hits, key=lambda x: x[0])


def recovery(
    events, bars, roles, f, level, rolls, spans, endurance, prior, locked, meter=4, *, early=False
):
    """Create real room for the next entrance, including at tempos above 160."""
    threshold = {6: 9, 7: 11, 8: 13, 9: 16, 10: 20}[level] * (1.55 if endurance else 1)
    if early:
        threshold *= 0.84
    edges = {i for i, _ in spans}
    played = times(events, bars, rolls)
    gaps = []
    start = 0
    for end in range(len(played)):
        if end + 1 < len(played) and played[end + 1][0] - played[end][0] < 0.375:
            continue
        while played[end][0] - played[start][0] > threshold:
            options = []
            for j in range(start + 4, end):
                t, key = played[j]
                if key is None or t - played[start][0] < threshold * 0.53:
                    continue
                if options and t - played[start][0] > threshold * 1.35:
                    break
                i, k = key
                if key not in events:
                    continue
                q = bars[i].hits.get(k, (0,))[0]
                attack = vocal.at(f, t)[0]
                sub = bars[i].division // meter
                if k % sub and not (2 * k % sub == 0 and (attack > 0.62 or q > 0.85)):
                    continue
                if q < 0.42 and attack < 0.60:
                    continue
                a = j
                while a > start and t - played[a - 1][0] < 0.375:
                    a -= 1
                if not 1 <= j - a <= 3 or a <= start:
                    continue
                cost = 0
                breathing = False
                for when, slot in played[a:j]:
                    if slot is None:
                        break
                    u, x = slot
                    strength = bars[u].hits.get(x, (0,))[0]
                    emphasis, held, breath = vocal.at(f, when)
                    if (
                        slot not in events
                        or u in locked
                        or x == 0
                        or events[slot] in "34"
                        or strength >= 0.90
                        or (roles[u] == "vocal" and emphasis > 0.7)
                    ):
                        break
                    breathing |= breath or held
                    cost += 0.12 + 0.70 * strength + 0.16 * (slot in prior)
                else:
                    cue = (
                        0.72 * (k == 0 and i in edges)
                        + 0.27 * (k == 0)
                        + 0.36 * breathing
                        + 0.18 * attack
                    )
                    score = (
                        q
                        + cue
                        - cost / np.sqrt(j - a)
                        - 0.36 * min(1, abs((t - played[start][0]) / threshold - 1))
                    )
                    if early:
                        score -= 1.6 * max(0, (t - played[start][0]) / threshold - 1)
                    if score > 0.04 or (score > -0.25 and t - played[start][0] > threshold and k == 0):
                        options.append((score, a, j))
            if not options:
                break
            _, a, j = max(options)
            for t, slot in played[a:j]:
                del events[slot]
            gaps.append(dict(before=round(played[j][0], 4), removed=j - a, bar=played[j][1][0] + 1))
            start = j
        start = end + 1
    return gaps


def review_breaks(events, bars, roles, f, level, rolls, spans, endurance, prior, locked, meter):
    """Retry an earlier breath only when the first pass leaves a long continuous run."""

    def plan(early):
        proposal = events.copy()
        gaps = recovery(
            proposal, bars, roles, f, level, rolls, spans, endurance, prior, locked, meter, early=early
        )
        duration = real_time(proposal, bars, rolls)["seconds"]
        return proposal, gaps, duration

    best, pauses, seconds = plan(False)
    report = dict(first=seconds, accepted=False)
    if not endurance and seconds > {6: 9, 7: 11, 8: 13, 9: 16, 10: 20}[level]:
        other, gaps, shorter = plan(True)
        report["retry"] = shorter
        lost = best.keys() - other.keys()
        if (
            shorter < seconds - 0.5
            and len(lost) <= max(2, len(events) // 80)
            and all(bars[i].hits.get(k, (0,))[0] < 0.65 and (i, k) not in prior for i, k in lost)
        ):
            best, pauses = other, gaps
            report["accepted"] = True
    events.clear()
    events.update(best)
    return pauses, report


def alternate(events, front, roles, front_roles, bars, f, meter, excluded, locked, mode):
    """Replace a weak echo of the lead with a nearby instrumental answer."""
    if mode not in ("alternate", "technical", "reinterpret") or not front_roles or f.parts is None:
        return []
    result = []
    for i, b in enumerate(bars):
        if i in locked or b.division != 4 * meter:
            continue
        old = []
        new = []
        for k, (q, j) in b.hits.items():
            key = i, k
            t = b.time(k)
            if k == 0 or key in excluded or not 0 < t < f.duration:
                continue
            part = stems.at(f, t)
            role = roles[i]
            own = stems.salience(part, role)
            main = stems.salience(part, front_roles[i])
            if key in events and key in front and events[key] in "12" and q < 0.7 and k % 4:
                if own < 0.46 and (main > own + 0.08 or q < 0.36):
                    old.append((own + 0.45 * q, k))
            elif (
                key not in events
                and key not in front
                and q > 0.25
                and own > 0.35
                and abs(f.times[j] - t) < 0.028
            ):
                if k == b.division - 1 or any(events.get((i, k + d)) in ("3", "4") for d in (-1, 1)):
                    continue
                new.append(
                    (own + 0.55 * q, k, "1" if max(part[1], part[3]) >= max(part[2], part[5]) else "2")
                )
        if not old:
            continue
        if not new:
            # Let an isolated syllable stay on the front chart if the other
            # instrument stops there. Preserve contiguous instrumental runs.
            if mode == "alternate" and front_roles[i] != roles[i]:
                for value, x in sorted(old):
                    if value > 0.40 or stems.salience(stems.at(f, b.time(x)), front_roles[i]) < 0.63:
                        continue
                    if (i, x - 1) in events or (i, x + 1) in events:
                        continue
                    if sum((i, k) in events for k in range(b.division)) < 6:
                        continue
                    del events[i, x]
                    result.append([i + 1, x, None])
                    break
            continue
        value, k, color = max(new)
        pair = [p for p in old if abs(k - p[1]) <= 4]
        if not pair:
            continue
        weak, x = min(pair)
        if value > weak + 0.24:
            del events[i, x]
            events[i, k] = color
            result.append([i + 1, x, k])
    return result


def real_time(events, bars, rolls):
    played = times(events, bars, rolls)
    if not played:
        return dict(seconds=0.0, gaps=0)
    t = np.array([v for v, _ in played])
    runs = np.split(t, np.flatnonzero(np.diff(t) >= 0.375) + 1)
    longest = max(runs, key=lambda r: r[-1] - r[0])
    return dict(
        seconds=round(float(longest[-1] - longest[0]), 3),
        gaps=len(runs) - 1,
        start=round(float(longest[0]), 3),
        end=round(float(longest[-1]), 3),
    )


def held_notes(f, bars, rolls, blocked, hot, edit, showcase):
    """Place one response on a long held tone, ending before the next articulation."""
    if f.vocals is None or (edit and not showcase):
        return rolls, blocked, []
    held = f.vocals["hold"]
    candidates = []
    for i, b in enumerate(bars[:-1]):
        if not b.hits or b.start < 0:
            continue
        for k, (q, _) in b.hits.items():
            start = b.time(k)
            if q < 0.42 or vocal.at(f, start)[0] < 0.4 or start + 0.9 > f.duration:
                continue
            if any(abs(bars[x].time(y) - start) < 9 for (x, y), _, _, _ in rolls):
                continue
            a = round((start + 0.14) * FPS)
            window = held[a : a + round(1.55 * FPS)]
            edges = np.flatnonzero(window < 0.5)
            duration = (edges[0] if len(edges) else len(window)) / FPS + 0.14
            if duration < 0.75:
                continue
            stop = min(start + duration - 0.12, f.duration - 0.21)
            slots = [
                (j, z)
                for j in range(i, min(i + 3, len(bars)))
                for z in range(bars[j].division)
                if start <= bars[j].time(z) <= stop
            ]
            if len(slots) < 3 or set(slots) & blocked:
                continue
            j, z = slots[-1]
            seconds = bars[j].time(z) - start
            if seconds < 0.58 or sum(bars[u].hits.get(x, (0,))[0] > 0.62 for u, x in slots[1:]) >= 3:
                continue
            if any(
                bars[u].hits[k2][0] > 0.54
                for u in range(j, min(len(bars), j + 2))
                for k2 in bars[u].hits
                if 0 < bars[u].time(k2) - bars[j].time(z) < 0.15
            ):
                continue
            kind = (
                "7"
                if showcase and seconds > 0.82 and not hot[i] and j + 1 < len(hot) and hot[j + 1]
                else "5"
            )
            candidates.append((seconds + q, slots, seconds, kind))
    if not candidates:
        return rolls, blocked, []
    _, slots, length, kind = max(candidates, key=lambda c: c[0])
    result = sorted(rolls + [(slots[0], slots[-1], kind, length)])
    return (
        result,
        blocked | set(slots),
        [dict(bar=slots[0][0] + 1, slot=slots[0][1], action="held_voice")],
    )
