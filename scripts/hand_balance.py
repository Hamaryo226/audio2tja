"""Final color-only decisions for excess DDK and quick hand changes on Edit."""

from collections import Counter, defaultdict
from math import ceil, log, sqrt

import hands
import triple_color


def gains(score, keys):
    """Exact change in the color-dependent part of hands.evaluate, positive is easier.

    Both ends of an edge may flip together. In that case the switch stays as it was.
    """
    result = []
    for neighbors in score.sticking:
        pressure = 0.0
        moves = 0
        for key in sorted(keys):
            for other, weight in neighbors[key]:
                if other in keys:
                    continue
                direction = 1 if score.ink[key] != score.ink[other] else -1
                pressure += weight * direction
                moves += direction
        if pressure < -1e-9 or moves < 0:
            return None
        result.append((max(0.0, pressure), moves))
    return result


def keep_calls(score, similarity, returns):
    """Also preserve established patterns within 64 beats, including repeated endings."""
    linked = triple_color.agreements(score, similarity, returns)
    previous = {}
    for i in range(len(score.bars)):
        sig = score.signature(i)
        if len(sig) < 4:
            continue
        j = previous.get(sig)
        if j is not None and i - j <= 16:
            for t, k in score.rowkeys[i].items():
                other = score.rowkeys[j][t]
                linked[k].add(other)
                linked[other].add(k)
        previous[sig] = i
    return linked


def choice_cost(score, keys):
    costs = []
    for k in sorted(keys):
        cost = triple_color.change_cost(score, k)
        if cost is None:
            return None
        q, tone, voice = triple_color.evidence(score, k)
        aligned = tone if score.ink[k] == "2" else -tone
        i, z = k
        if aligned > 0.30 or (q > 0.76 and aligned > 0.08) or (q > 0.7 and voice > 0.7):
            return None
        # A strong metrical landing needs clear evidence to change its color.
        if z * 4 % score.bars[i].division == 0 and q >= 0.62 and aligned > -0.12:
            return None
        costs.append(cost)
    return 0.5 * max(costs) + 0.5 * sum(costs) / len(costs)


def adjust_ddk(score, guide, hot, linked, similarity):
    """Spend only a local surplus. A DDK with a real rim accent may remain intact."""
    wanted = guide.triple_share
    triples = list(score.triples.values())
    counts = Counter(map(score.code, triples))
    n = len(triples)
    rate = wanted.get("112")
    before = counts["112"]
    report = dict(
        total=n,
        before=before,
        after=before,
        reference_pct=round(rate * 100, 2) if rate else None,
        changes=[],
        strokes=[],
    )
    if not rate or before < 3 or n < 6:
        return report
    spare = before - round(n * rate)
    if spare <= 0:
        return report
    ticks = {i * 48 + t for i, row in enumerate(score.rowkeys) for t in row}
    families = defaultdict(list)
    by_bar = defaultdict(list)
    for r in triples:
        by_bar[r[0][0]].append(r)
        if score.code(r) != "112":
            continue
        i, k = r[0]
        start = k * 48 // score.bars[i].division
        stop = 24 if start + 6 < 24 else 48
        families[start, score.signature(i, stop)].append(r)
    items = []
    for runs in triple_color.recurring_groups(families, linked, similarity):
        if len(runs) > spare or any(k in score.frozen for r in runs for k in r):
            continue
        contexts = [
            guide.triple_context.get(triple_color.context(score, r, hot, ticks), {}) for r in runs
        ]
        near = {i for r in runs for i in range(r[0][0] - 3, r[0][0] + 4)}
        window = [r for i in sorted(near) for r in by_bar.get(i, ()) if r not in runs]
        for code in ("111", "122", "211", "121"):
            share = wanted.get(code, 0)
            if not share:
                continue
            changes = {k for r in runs for k, v in zip(r, code) if score.ink[k] != v}
            if any(linked[k] - changes for k in changes):
                continue
            cost = choice_cost(score, changes)
            if cost is None or cost > 0.70:
                continue
            if len(changes) > len(runs) and cost > 0.44:
                continue
            context = sum(log((row.get(code, share) + 0.01) / (share + 0.01)) for row in contexts) / len(
                runs
            )
            price = cost + 0.17 * (len(changes) > len(runs)) - 0.12 * min(1.0, max(-1.0, context))
            items.append((runs, code, changes, price, window))
    seen = set()
    while items and spare > 0:
        best = None
        for runs, code, keys, price, window in items:
            if len(runs) > spare or seen.intersection(runs):
                continue
            count = counts[code] + len(runs)
            expected = n * wanted[code]
            # Allow ordinary chart-to-chart variation without simply diverting
            # all of the surplus into the next-most-common color.
            if count > ceil(expected + sqrt(expected * (1 - wanted[code]))):
                continue
            gain = gains(score, keys)
            if gain is None:
                continue
            alt, lead = gain
            local = Counter(map(score.code, window))
            repeat, width = local["112"], len(window)
            other = local[code]
            if other >= max(3, width * 0.50):
                continue
            relief = (alt[0] + 0.25 * lead[0]) / len(runs)
            crowd = (repeat + 1) / (width + 3)
            # Prefer underused answers, then evaluate the exact boundary after every edit.
            rank = 0.50 + 0.25 * crowd + 0.40 * relief - price - 0.32 * log((count + 1) / (expected + 1))
            if rank <= 0 or (not alt[1] and price > 0.39):
                continue
            if best is None or rank > best[0]:
                best = rank, runs, code, keys
        if best is None:
            break
        _, runs, code, keys = best
        score.flip(keys)
        counts[code] += len(runs)
        counts["112"] -= len(runs)
        spare -= len(runs)
        seen.update(runs)
        for r in runs:
            changed = [[i + 1, k] for i, k in r if (i, k) in keys]
            report["changes"].append([*changed[0], code])
            report["strokes"].append(changed)
    report["after"] = before - len(seen)
    return report


def keeps_shape(old, pos):
    """Compare overlapping windows, including every possible entrance into a long run."""
    new = old[:pos] + ("1" if old[pos] == "2" else "2") + old[pos + 1 :]
    if len(set(new)) < 2:
        return False
    for token in ("11111", "222", "212", "112"):
        width = len(token)
        starts = range(max(0, pos - width + 1), min(pos + 1, len(old) - width + 1))
        if sum(new.startswith(token, i) for i in starts) > sum(old.startswith(token, i) for i in starts):
            return False
    return True


def ease_streams(score, linked):
    """Relieve an isolated reach in a fast run while preserving its contour."""
    index = {}
    for run in score.runs:
        if len(run) < 4:
            continue
        for p, k in enumerate(run[1:-1], 1):
            index[k] = run, p
    used = set()
    edits = []
    candidates = []
    budget = len(score.ink) // 85
    for key in index:
        if key in used:
            continue
        group = {key}
        todo = [key]
        while todo:
            for k in linked[todo.pop()] - group:
                group.add(k)
                todo.append(k)
        used.update(group)
        if len(group) > budget or any(k not in index or k in score.frozen for k in group):
            continue
        if len({index[k][0][0] for k in group}) != len(group):
            continue
        if any(k[1] * 4 % score.bars[k[0]].division == 0 for k in group):
            continue
        cost = choice_cost(score, group)
        if cost is None or cost > 0.48:
            continue
        delta = gains(score, group)
        if delta is None or delta[0][1] < len(group) or delta[0][0] < 0.55 * len(group):
            continue
        if not all(keeps_shape(score.code(index[k][0]), index[k][1]) for k in group):
            continue
        rank = (delta[0][0] + 0.25 * delta[1][0]) / len(group) - cost
        candidates.append((rank, group))
    # Protect the beginning and ending of each run. Choose its best interior hit
    # instead of consuming a global edit budget in the first part of the song.
    committed = set()
    for _, group in sorted(candidates, key=lambda x: -x[0]):
        if len(group) > budget or group & committed:
            continue
        delta = gains(score, group)
        if delta is None or delta[0][1] < len(group) or delta[0][0] < 0.55 * len(group):
            continue
        for i, k in sorted(group):
            edits.append([i + 1, k, score.ink[i, k]])
            committed.update(index[i, k][0])
        score.flip(group)
        budget -= len(group)
    return sorted(edits)


def metrics(score):
    return {
        name: dict(pressure=x["pressure"], moves=sum(x["rapid_moves"]))
        for name, x in hands.compare(score.ink, score.bars, 4).items()
    }


def refine(score, guide, hot, similarity, result):
    before = metrics(score)
    linked = keep_calls(score, similarity, result["returns"])
    result["ddk"] = adjust_ddk(score, guide, hot, linked, similarity)
    changed = ease_streams(score, linked)
    result["hands"] = dict(before=before, after=metrics(score), changes=changed)
