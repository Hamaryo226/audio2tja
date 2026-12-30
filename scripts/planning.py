"""Build a connected draft from the voiced alternatives before chart finishing."""

from collections import Counter, defaultdict

import hands
import numpy as np


def calls(events, bars, similarity):
    """Identify matching openings independently of which source won the link search."""
    openings = [[] for _ in bars]
    for (i, k), c in events.items():
        if k * 2 < bars[i].division:
            openings[i].append((k * 48 // bars[i].division, c in "13"))
    return {
        (j, i)
        for i, head in enumerate(openings)
        if len(head) >= 2
        for j in range(max(0, i - 16), i)
        if openings[j] == head and similarity[i, j] >= 0.8
    }


def phrases(events, bars, links, blocks, roles, similarity):
    """Keep both sides of a recurring call. A different ending is not an echo."""
    starts = defaultdict(list)
    locked = {
        (i, beat) for pair in calls(events, bars, similarity) for i in pair for beat in (0, 1)
    }
    sources = {}
    pairs = dict(links)
    for block in blocks:
        if block["source"] is None:
            continue
        first = block["first"] - 1
        for i in range(first, block["last"]):
            j = block["source"] - 1 + i - first
            if block["kind"] == "answer" and i == block["last"] - 1:
                pairs.pop(i, None)
            elif i not in pairs or pairs[i][1] < block["similarity"]:
                pairs[i] = j, block["similarity"]
    for (i, k), c in events.items():
        starts[i].append((k, c in "13"))
    for i, (j, confidence) in pairs.items():
        if confidence < 0.8 or roles[i] != roles[j] or bars[i].division != bars[j].division:
            continue
        if starts[i] == starts[j] and len(starts[i]) >= 4:
            locked.update((n, b) for n in (i, j) for b in range(4))
            continue
        width = bars[i].division // 2
        a, b = ([(k, c) for k, c in starts[n] if k < width] for n in (i, j))
        if len(a) < 2 or len(b) < 2:
            continue
        if a == b:
            locked.update((n, beat) for n in (i, j) for beat in (0, 1))
        elif confidence >= 0.88 and [k for k, _ in a] == [k for k, _ in b]:
            sources[i] = j
            locked.update(((j, 0), (j, 1)))
    return locked, sources


def effort(notes, bars):
    """Use actual hand resets, including the entry and exit of a candidate."""
    result = []
    for reset in (False, True):
        moves = set()
        cost = 0.0
        for key, _, prev, gap in hands.strokes(notes, bars, 4, reset):
            if prev is None or gap >= 0.27:
                continue
            cost += max(0.0, (0.19 - gap) / 0.09)
            if (notes[key] in "13") != (notes[prev] in "13"):
                moves.add(key)
                cost += hands.switch_cost(gap)
        result.append((moves, cost))
    return result


def shape(notes, bars):
    groups = []
    last = -10
    for (i, k), c in notes.items():
        tick = i * 48 + k * 48 // bars[i].division
        if tick - last != 3:
            groups.append("")
        groups[-1] += "1" if c in "13" else "2"
        last = tick
    return max(map(len, groups), default=0), Counter(g for g in groups if len(g) == 3)


def assess(before, after, bars):
    """A cheaper lead-hand pattern cannot pay for a harder alternating one."""
    score = 0.0
    for (old, a), (new, b) in zip(effort(before, bars), effort(after, bars)):
        if not new <= old or b > a + 1e-6:
            return None
        score += (len(old) - len(new)) * 0.13 + (a - b) * 0.12
    limit, old = shape(before, bars)
    longest, new = shape(after, bars)
    if longest > limit or any(new[p] > old[p] for p in ("112", "212", "222")):
        return None
    return score


def alternatives(cell, options, echo, proof, anchors):
    """Propose one weak-color change or exchange an optional hit within the beat."""
    for key, old in cell.items():
        i, k = key
        if not k % 4 or old in "34" or key in anchors:
            continue
        e = proof.at(i, k)
        if e["voice"] >= 0.55 or e["pitch_change"] or e["held"] or e["strength"] >= 0.75:
            continue
        color = "2" if old == "1" else "1"
        if echo.get(key) == color:
            yield key, key, color, "return", 0.38
        elif key not in echo and options[key][color] >= 2 and e["strength"] < 0.58:
            yield key, key, color, "travel", -0.1
        if key in echo or (e["onset"] and e["strength"] >= 0.46):
            continue
        for dest, colors in options.items():
            if dest in cell or abs(dest[1] - k) > 2:
                continue
            n = proof.at(*dest)
            if (
                not n["onset"]
                or n["strength"] < 0.80
                or n["breath"]
                or abs(n["offset_ms"]) > 22
                or n["strength"] - e["strength"] < 0.34
            ):
                continue
            for color in colors:
                yield key, dest, color, "attack", n["strength"] - e["strength"]


def palette(drafts):
    """Only consider alternatives actually voiced for this beat of this recording."""
    choices = defaultdict(lambda: defaultdict(Counter))
    for draft in drafts:
        for (i, k), c in draft.items():
            if c in "12":
                choices[i, k // 4][i, k][c] += 1
    return choices


def context(cells, bars, i):
    """Keep the entry hand across bar lines and include the exit into the next bar."""

    def notes(j):
        for beat in range(4):
            yield from cells.get((j, beat), {})

    start = max(0, i - 1)
    while start:
        first = min((k for _, k in notes(start)), default=None)
        last = max((k for _, k in notes(start - 1)), default=None)
        if first is None or last is None:
            break
        # A gap larger than an eighth resets even the strict alternating hand.
        if 1 + first / bars[start].division - last / bars[start - 1].division > 0.125:
            break
        start -= 1
    return {
        key: cells[j, key[1] // 4][key]
        for j in range(start, min(i + 2, len(bars)))
        for key in sorted(notes(j))
    }


def compose(
    seed,
    choices,
    bars,
    roles,
    prior,
    proof,
    links,
    blocks,
    protected,
    spans,
    similarity,
    openings=(),
):
    """Choose voiced beat variants with unchanged counts, on the way to a whole draft."""
    cells = defaultdict(dict)
    ordered = dict(sorted(seed.items()))
    for (i, k), c in ordered.items():
        cells[i, k // 4][i, k] = c
    locked, sources = phrases(ordered, bars, links, blocks, roles, similarity)
    locked.update((i, beat) for pair in openings for i in pair for beat in (0, 1))
    changes = []
    tested = 0
    ends = {z - 1 for _, z in spans} | {b["last"] - 1 for b in blocks}
    for (i, beat), cell in sorted(cells.items()):
        if (
            bars[i].division != 16
            or i in protected
            or (i, beat) in locked
            or any(c in "34" for c in cell.values())
        ):
            continue
        echo = {}
        if i in sources and beat < 2:
            echo = {(i, k): c for (_, k), c in cells[sources[i], beat].items()}
        candidates = list(alternatives(cell, choices[i, beat], echo, proof, prior))
        if not candidates:
            continue
        baseline = context(cells, bars, i)
        best = 0.0
        winner = None
        for key, dest, color, reason, value in candidates:
            if key != dest:
                if i in ends and beat == 3:
                    continue
                t = bars[i].time(dest[1])
                if any(
                    c in "34" and abs(bars[j].time(k) - t) < 0.128 for (j, k), c in baseline.items()
                ):
                    continue
            tested += 1
            after = baseline.copy()
            del after[key]
            after[dest] = color
            gain = assess(baseline, dict(sorted(after.items())), bars)
            if gain is not None and value + gain > best:
                best = value + gain
                winner = key, dest, color, reason
        if winner:
            key, dest, color, reason = winner
            del cell[key]
            cell[dest] = color
            changes.append(dict(bar=i + 1, slot=key[1], destination=dest[1], reason=reason))
    events = dict(sorted((k, c) for cell in cells.values() for k, c in cell.items()))
    return events, dict(tested=tested, changes=changes, locked_beats=len(locked))


def seam(left, right, drafts, bars):
    """Charge only strain that crosses this phrase transition."""
    if not left or not right:
        return 0.0
    i, k = right[0]
    a, b = left[-1]
    if bars[i].time(k) - bars[a].time(b) >= 0.27:
        return 0.0
    notes = {key: drafts[0][key] for key in left}
    notes.update({key: drafts[1][key] for key in right[:3]})
    penalty = 0.0
    for reset in (False, True):
        for key, _, prev, gap in hands.strokes(notes, bars, 4, reset):
            if prev is not None and gap < 0.27 and prev < right[0] <= key:
                switch = (notes[key] in "13") != (notes[prev] in "13")
                penalty += 0.025 * max(0.0, (0.19 - gap) / 0.09)
                if switch:
                    penalty += 0.025 + 0.045 * hands.switch_cost(gap)
    return penalty


def crossings(left, right, drafts, bars):
    """Charge extra movement introduced by a splice, not an existing figure."""
    costs = np.array(
        [
            [seam(a, b, (drafts[i], drafts[j]), bars) for j, b in enumerate(right)]
            for i, a in enumerate(left)
        ]
    )
    alone = costs.diagonal()
    return np.maximum(0.0, costs - np.maximum(alone[:, None], alone[None, :]))
