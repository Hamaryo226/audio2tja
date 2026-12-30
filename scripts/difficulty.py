"""Course targets and measurements derived from the local difficulty study."""

import csv
from itertools import groupby
from pathlib import Path

import numpy as np

COURSES = ("Easy", "Normal", "Hard", "Oni")
LIMITS = dict(Easy=5, Normal=7, Hard=8, Oni=10, Edit=10)
TABLE = {}
with (Path(__file__).resolve().parents[1] / "references" / "levels.csv").open(encoding="utf8") as src:
    for row in csv.DictReader(src):
        name = row.pop("course")
        level = int(row.pop("level"))
        TABLE[name, level] = {k: float(v) for k, v in row.items()}


def profile(name, level, bpm):
    ref = TABLE[name, level]
    target = ref.copy()
    # Small cohorts have non-monotonic estimates. Interpolate only the planning
    # targets, preserving the original observations in levels.csv.
    if ref["sample"] < 20:
        target["density"] = {
            "Hard": {1: 1.55, 2: 1.85},
            "Oni": {1: 1.95, 2: 2.3, 3: 2.6, 4: 2.9},
            "Edit": {6: 4.1, 7: 4.85},
        }[name][level]
    if name in ("Oni", "Edit"):
        # Same star, different challenges. At high tempos prefer short
        # single-color runs. Keep the distinction between 8ths and 16ths.
        factor = np.interp(bpm, [125, 160, 200], [1.14, 1.0, 0.69])
        target["mixed"] *= factor
        target["sixteenth"] *= factor
        target["run16"] *= factor if level < 10 else 1
    return target


def plan_levels(bars, meter, overrides):
    for name, level in overrides.items():
        if not isinstance(level, int) or (name, level) not in TABLE:
            raise ValueError(f"コース・★指定が不正です — {name}={level}")
    active = [b for b in bars if b.hits]
    if not active:
        raise ValueError("拍に合う発音がありません。BPMとOFFSETを確認してください")
    seconds = sum(b.length for b in active)
    rate = sum(q >= 0.23 for b in active for q, _ in b.hits.values()) / seconds
    bpm = float(np.median([60 * meter / b.length for b in active]))
    fine = np.mean([k % 2 for b in active if b.division == 4 * meter for k in b.hits] or [0])
    # A busy recording is a source of candidates, not an obligation to take all hits.
    strong = sum(q >= 0.45 for b in active for q, _ in b.hits.values()) / seconds
    difficulty = np.clip(0.35 * rate + 0.46 * strong + 0.53 + 1.7 * fine + (bpm - 160) / 130, 1.95, 6.5)
    if fine < 0.07:
        difficulty = min(difficulty, 4.5)
    levels = {}
    for name, scale in zip((*COURSES, "Edit"), (0.233, 0.37, 0.65, 1.0, 1.22)):
        candidates = [level for course, level in TABLE if course == name]
        levels[name] = overrides.get(
            name,
            min(
                candidates,
                key=lambda n: abs(profile(name, n, bpm)["density"] - min(rate, scale * difficulty)),
            ),
        )
    # Lower an automatic prerequisite if an explicit upper target is light.
    for low, high, fraction in [
        ("Oni", "Edit", 0.82),
        ("Hard", "Oni", 0.78),
        ("Normal", "Hard", 0.75),
        ("Easy", "Normal", 0.81),
    ]:
        if low in overrides or high == "Edit" and high not in overrides:
            continue
        ceiling = profile(high, levels[high], bpm)["density"] * fraction
        while levels[low] > 1 and profile(low, levels[low], bpm)["density"] > ceiling:
            levels[low] -= 1
    if "Edit" not in overrides:
        # With no explicit stars request a distinct second interpretation,
        # leaving the main course's level independent of whether Edit is exported.
        levels["Edit"] = min(10, max(levels["Oni"] + 1, levels["Edit"]))
    return levels, bpm


def statistics(events, previous, meter, bars, level, target, rolls):
    # events contain the final judged positions, after spacing and accent edits
    if not events:
        raise ValueError("このコースには置ける発音がありません")
    times = np.array([bars[i].time(k) for i, k in events])
    gaps = np.diff(times)
    n = len(events)
    beats = np.array([i * meter + k * meter / bars[i].division for i, k in events])
    rim = np.array([c in "24" for c in events.values()])
    step16 = np.isclose(np.diff(beats), 0.25)

    def longest(mask):
        return max((1 + len(list(g)) for yes, g in groupby(mask) if yes), default=0)

    # Fraction of all judged notes that belong to a mixed 16th-note group.
    edges = np.diff(np.r_[0, step16, 0])
    mixed = sum(
        b - a + 1
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
        if rim[a : b + 1].any() and not rim[a : b + 1].all()
    )
    moves = (times[2:] - times[:-2] < 0.36) & (rim[2:] != rim[:-2])
    shared = events.keys() & previous.keys()
    same = sum((events[k] in "24") == (previous[k] in "24") for k in shared)
    return dict(
        level=level,
        notes=n,
        rolls=bool(rolls),
        roll_count=len(rolls),
        balloons=sum(r[2] == "7" for r in rolls),
        shortest_ms=round(float(min(gaps)) * 1000, 2) if n > 1 else None,
        fast_run=longest(gaps < 0.16) or 1,
        fast_hand_changes=int(moves.sum()),
        density=round((n - 1) / max(0.001, float(times[-1] - times[0])), 3),
        target_density=target["density"],
        reference_iqr=[target["low"], target["high"]],
        peak4=float(max(np.searchsorted(times, times + 4 - 1e-7) - np.arange(n))) / 4,
        max16=longest(step16),
        mixed16_pct=round(100 * int(mixed) / n, 2),
        eighth_pct=round(100 * int(np.isclose(np.diff(beats), 0.5).sum()) / max(n - 1, 1), 2),
        sixteenth_pct=round(100 * int(step16.sum()) / max(n - 1, 1), 2),
        rim_pct=round(100 * float(rim.mean()), 2),
        big_pct=round(100 * sum(c in "34" for c in events.values()) / n, 2),
        shared_pct=round(100 * len(shared) / len(previous), 2) if previous else None,
        same_color_pct=round(100 * same / len(shared), 2) if shared else None,
    )


def workload(events, bars, meter, stats):
    """Seven transparent proxies in their own units. Avoid combining them into a spurious star."""
    keys = list(events)
    beats = np.array([i * meter + k * meter / bars[i].division for i, k in keys])
    gaps = np.diff(beats)
    times = np.array([bars[i].time(k) for i, k in keys])
    sec = np.diff(times)
    change = (~np.isclose(gaps[1:], gaps[:-1])) & (gaps[1:] <= 1) & (gaps[:-1] <= 1)
    # Reading load counts color changes within the same notional preview window.
    colors = np.array([c in "24" for c in events.values()])
    switches = times[1:][colors[:-1] != colors[1:]]
    reading = max(np.searchsorted(switches, switches + 2 - 1e-6) - np.arange(len(switches)), default=0)
    uneven = np.minimum(abs(gaps * 4 - np.rint(gaps * 4)), 0.5)
    return dict(
        stamina_s=stats["without_rest"]["seconds"],
        technique_moves_100=round(100 * stats["fast_hand_changes"] / len(keys), 2),
        rhythm_changes_pct=round(100 * float(change.sum()) / max(1, len(change)), 2),
        speed_p95=round(float(np.percentile(1 / sec, 95)), 2) if len(sec) else 0.0,
        reading_changes_2s=int(reading),
        precision_offgrid_pct=round(100 * int((uneven > 0.01).sum()) / max(1, len(gaps)), 2),
        burst_ratio=round(stats["peak4"] / max(0.01, stats["density"]), 2) if len(keys) > 1 else 0.0,
    )


def estimate(name, stats, bpm):
    """Distance from per-course medians. Never use the assigned star as a predictor."""
    scores = {}
    for course, level in TABLE:
        if course != name:
            continue
        ref = profile(name, level, bpm)
        delta = dict(
            density=(stats["density"] - ref["density"]) / max(0.60, ref["high"] - ref["low"]),
            burst=(stats["peak4"] - ref["peak"]) / 1.8,
            runs=float(np.log2((stats["max16"] + 3) / (ref["run16"] + 3))),
            fine=(stats["sixteenth_pct"] - ref["sixteenth"]) / 17,
            mixed=(stats["mixed16_pct"] - ref["mixed"]) / 24,
        )
        weights = dict(density=0.46, burst=0.24, runs=0.12, fine=0.10, mixed=0.08)
        scores[level] = (
            sum(weights[k] * min(4, abs(x)) for k, x in delta.items()),
            delta,
            int(ref["sample"]),
        )
    closest = min(scores, key=lambda k: scores[k][0])
    distance, values, samples = scores[closest]
    near = [i for i, (d, _, _) in scores.items() if d <= distance + 0.22]
    return dict(
        level=closest,
        range=[min(near), max(near)],
        sample=samples,
        uncertain=bool(samples < 20 or len(near) > 1 or distance > 0.9),
        differences={k: round(float(x), 3) for k, x in values.items()},
    )


def vocabulary(events, bars, meter):
    from collections import Counter

    seq = "".join("1" if c in "13" else "2" for c in events.values())
    beats = np.array([i * meter + k * meter / bars[i].division for i, k in events])
    counts = Counter()
    sizes = Counter()
    a = 0
    for z in np.r_[np.flatnonzero(~np.isclose(np.diff(beats), 0.25)) + 1, len(seq)]:
        if z - a >= 2:
            sizes[str(z - a)] += 1
            if z - a <= 5:
                counts[seq[a:z]] += 1
        a = z
    return dict(lengths=dict(sizes), short_patterns=dict(counts))
