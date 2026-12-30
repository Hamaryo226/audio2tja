"""Joint voicing of isolated sixteenth-note triples on Edit charts."""

from collections import Counter, defaultdict
from math import log
import instruments

# The first and last stroke of these two gestures use the same hand on the rim.
RIM_ENDS = ("212", "222")


def context(score, run, hot, ticks):
    i, k = run[0]
    start = i * 48 + k * 48 // score.bars[i].division
    phase = {0: 0, 6: 1}.get(start % 12, 2)
    flags = (i != run[-1][0], hot[i], start - 6 in ticks, start + 12 in ticks)
    return str(phase) + "".join(str(int(flag)) for flag in flags)


def evidence(score, key):
    """A bright sustained layer is less decisive than a clean snare attack."""
    q, contrast, voice = score.sound(key)
    i, k = key
    if getattr(score.f, "details", None) is not None:
        kick, snare, hat, tom, crash, bass = map(
            float, instruments.at(score.f, score.bars[i].time(k))[:6]
        )
        low = max(kick, 0.75 * bass, 0.65 * tom)
        high = max(snare, 0.80 * hat, 0.40 * crash)
        # A strong simultaneous kick and snare give less evidence for either color.
        contrast = 0.35 * contrast + 0.65 * (high - low) / (1 + min(high, low))
    return q, contrast, voice


def change_cost(score, key):
    if key in score.frozen:
        return None
    i, k = key
    q, contrast, voice = evidence(score, key)
    support = contrast if score.ink[key] == "2" else -contrast
    if (k == 0 and q >= 0.55) or support > 0.70 or (support > 0.40 and q > 0.50):
        return None
    beat = k * 4 % score.bars[i].division == 0
    return 0.16 + 0.26 * q + (0.75 + 0.4 * q) * support + 0.10 * voice + 0.09 * beat


def bright_middle(score, key):
    """Compare the separated drum with the actual attack in the original mix."""
    if evidence(score, key)[1] >= 0.12:
        return True
    i, k = key
    q, j = score.bars[i].hits.get(k, (0, None))
    if j is not None and q >= 0.25:
        bass, _, high, air = score.f.bands[j]
        if max(high, air) >= max(0.4, 1.2 * bass) and evidence(score, key)[1] > -0.22:
            return True
    if getattr(score.f, "details", None) is None:
        return False
    kick, snare, hat, _, _, bass = instruments.at(score.f, score.bars[i].time(k))[:6]
    flash = max(snare, 0.8 * hat)
    return flash >= 0.36 and flash >= 0.92 * max(kick, 0.75 * bass)


def offers(score, runs, wanted, contexts, linked):
    """Price one family consistently. Consider two changes only when both are weak."""
    costs = {k: change_cost(score, k) for run in runs for k in run}
    sources = {score.code(run) for run in runs}
    for code, share in sorted(wanted.items()):
        if not share or code in sources or code == "212":
            continue
        # Retain a three-rim option only for an independently audible middle rim.
        # A missing/neutral center hit is not positive evidence for a third rim.
        if code == "222" and any(not bright_middle(score, run[1]) for run in runs):
            continue
        width = max(sum(x != y for x, y in zip(code, src)) for src in sources)
        if width > 2:
            continue
        keys = {key for run in runs for key, ink in zip(run, code) if score.ink[key] != ink}
        if any(linked[key] - keys for key in keys):
            continue
        values = [costs[k] for k in keys]
        if None in values or max(values) > 0.94:
            continue
        if width == 2 and (max(values) > 0.70 or sum(values) / len(values) > 0.53):
            continue
        burden = score.travel(keys) / len(runs)
        if burden > 2.55:
            continue
        price = 0.5 * max(values) + 0.5 * sum(values) / len(values)
        if width == 2:
            price += 0.12
        # Measure position, bar crossing, gogo and both adjacent eighth connections.
        fit = sum(log((dist.get(code, share) + 0.01) / (share + 0.01)) for dist in contexts) / len(
            contexts
        )
        price -= 0.15 * min(1.5, max(-1.5, fit))
        if price < 0.98:
            yield price, code, keys


def agreements(score, similarity, returns):
    """A change to a repeated pickup must also be valid in the other bar."""
    linked = defaultdict(set)
    pairs = {(r["bar"] - 1, r["source"] - 1): 12 * r["beats"] for r in returns}
    for r in returns:
        score.frozen.update((r["bar"] - 1, k) for k in r["slots"])
    if similarity is not None:
        shapes = [score.signature(i) for i in range(len(score.bars))]
        for i, shape in enumerate(shapes):
            if len(shape) < 4:
                continue
            for j in range(max(0, i - 16), i):
                if similarity[i, j] < 0.80 or len(shapes[j]) < 4:
                    continue
                if shapes[j] == shape:
                    pairs[i, j] = 48
                elif len(score.signature(i, 24)) >= 2 and score.signature(i, 24) == score.signature(
                    j, 24
                ):
                    pairs[i, j] = max(24, pairs.get((i, j), 0))
    for (i, j), end in pairs.items():
        for t, k in score.rowkeys[i].items():
            if t < end:
                other = score.rowkeys[j][t]
                linked[k].add(other)
                linked[other].add(k)
    return linked


def recurring_groups(families, linked, similarity):
    """Keep matching calls together without binding unrelated verses to one choice."""
    for runs in families.values():
        if similarity is None or len(runs) == 1:
            yield runs
            continue
        groups = []
        for run in runs:
            i = run[0][0]
            matches = []
            for group in groups:
                if any(
                    peer[0] in linked[run[0]]
                    or (abs(i - peer[0][0]) <= 16 and similarity[i, peer[0][0]] >= 0.80)
                    for peer in group
                ):
                    matches.append(group)
            joined = [run]
            for group in matches:
                joined.extend(group)
                groups.remove(group)
            groups.append(joined)
        yield from groups


def balance(score, guide, hot=None, similarity=None, returns=()):
    wanted = guide.triple_share
    counts = Counter(score.code(run) for run in score.triples.values())
    n = counts.total()
    hot = hot if hot is not None else [False] * len(score.bars)
    report = {}
    for key in RIM_ENDS:
        rate = wanted.get(key)
        report[key] = dict(
            total=n, before=counts[key], reference_pct=round(100 * rate, 2) if rate else None, changes=[]
        )
    if guide.population_weight < 0.18 or not n:
        return report
    ticks = {i * 48 + t for i, row in enumerate(score.rowkeys) for t in row}
    families = defaultdict(list)
    for run in score.triples.values():
        code = score.code(run)
        if code not in RIM_ENDS or not wanted.get(code) or counts[code] < 2:
            continue
        i, k = run[0]
        z = run[-1][0]
        t = k * 48 // score.bars[i].division
        end = 24 if t + 6 < 24 else 48
        sig = score.signature(i, end)
        # The middle stroke can differ in otherwise identical KDK/KKK calls.
        if similarity is not None and i == z:
            sig = tuple((x, "*" if x == t + 3 else ink) for x, ink in sig)
        families[t, sig, score.signature(z) if i != z else ()].append(run)
    linked = agreements(score, similarity, returns)
    pending = []
    for runs in recurring_groups(families, linked, similarity):
        code = max((score.code(r) for r in runs), key=lambda k: counts[k] / wanted[k])
        if any(k in score.frozen for run in runs for k in run):
            continue
        contexts = [guide.triple_context.get(context(score, r, hot, ticks), {}) for r in runs]
        options = list(offers(score, runs, wanted, contexts, linked))
        if options:
            pending.append((min(x[0] for x in options), code, runs, options))
    # A KKK excess must not create a new KDK. Any newly voiced KKK has a real
    # center attack in its favor and must fit below the empirical share.
    for _, code, runs, options in sorted(pending, key=lambda row: row[0]):
        expected = n * wanted[code]
        originals = [score.code(r) for r in runs]
        remove = originals.count(code)
        if counts[code] <= max(1, round(expected)) or counts[code] - remove < round(expected) - 1:
            continue

        def price(offer):
            cost, other, keys = offer
            occupancy = (counts[other] + len(runs) + 1) / (n * wanted[other] + 1)
            # Earlier edits can change which neighbors are on the same surface.
            travel = score.travel(keys) / len(runs)
            return cost + 0.84 * log(occupancy) + 0.23 * travel

        feasible = [
            a
            for a in options
            if score.travel(a[2]) <= 2.55 * len(runs)
            and (a[1] != "222" or counts["222"] + len(runs) <= round(n * wanted["222"]))
        ]
        if not feasible:
            continue
        best = min(feasible, key=price)
        cost, pick, keys = best
        excess = log((counts[code] + 1) / (expected + 1))
        risk = cost + 0.15 * score.travel(keys) / len(runs)
        if risk > 0.83 + 0.36 * excess or (counts[code] == remove and cost > 0.4):
            continue
        score.flip(keys)
        counts.subtract(originals)
        counts[pick] += len(runs)
        for run, src in zip(runs, originals):
            changed = [[i + 1, k] for i, k in run if (i, k) in keys]
            report[src]["changes"].append([*changed[0], pick])
            report[src].setdefault("strokes", []).append(changed)
            score.frozen.update(run)
    return report
