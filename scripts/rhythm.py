"""Recover locally better timing from a proposal rejected at song level.

Only copy the timing differences. The stable arrangement owns all shared
colors, sustains, accents, marked regions and playback grids.
"""

from collections import Counter, defaultdict
from types import SimpleNamespace

import hands
import expression
import peaks
import listening
import hand_balance
from arrange import measure
from planning import calls, shape


def events(rows):
    return {
        (i, k): c
        for i, row in enumerate(rows)
        for k, c in enumerate(row)
        if c in "1234"
    }


def performance(notes, bars):
    score = SimpleNamespace(
        ink={key: "1" if c in "13" else "2" for key, c in notes.items()}, bars=bars
    )
    grid = peaks.Windows(score)
    counts, load = grid.measure(score)
    moves = {}
    for style, reset in (("alternate", False), ("lead", True)):
        moves[style] = {
            key
            for key, _, other, gap in hands.strokes(notes, bars, 4, reset)
            if other is not None and gap < 0.27 and score.ink[key] != score.ink[other]
        }
    return (
        grid.summary(counts, load, grid.switches(score)),
        hands.compare(notes, bars, 4),
        moves,
    )


def risk(notes, bars, baseline):
    summary, styles, moves = performance(notes, bars)
    old, original, prior_moves = baseline
    for width in ("2", "1", "4"):
        if summary["moves"][width] > old["moves"][width]:
            return "peak_" + width
    if summary["busy_seconds"] > old["busy_seconds"] + 0.001:
        return "sustained"
    if any(summary["strain"][s] > old["strain"][s] + 0.0001 for s in ("1", "2", "4")):
        return "peak_effort"
    for name, s in styles.items():
        if (
            s["pressure"] > original[name]["pressure"] + 0.004
            or not moves[name] <= prior_moves[name]
        ):
            return name
    return None


def protected_bars(rows, stats):
    """Protect both ends of an established return, even across distant choruses."""
    guide = stats.get("knowledge") or {}
    frozen = set(stats["hook_bars"]) | set(guide.get("kept_bars", []))
    theme = stats.get("theme") or {}
    frozen.update(
        theme[k] for k in ("practice", "introduction", "development") if k in theme
    )
    for record in (guide.get("phrase_color") or {}).get("returns", []):
        frozen.update((record["bar"], record["source"]))
    seen = defaultdict(list)
    for number, row in enumerate(rows, 1):
        shape = tuple(
            (k * 48 // len(row), c in "13") for k, c in enumerate(row) if c in "1234"
        )
        if len(shape) < 4:
            continue
        for j in reversed(seen[shape]):
            if number - j > 16:
                break
            frozen.update((number, j))
        seen[shape].append(number)
    return frozen


def passage(number, row, other, proof, held, shared):
    """Require a strictly better attack or a weak, unsupported interpolation."""
    if len(row) != len(other):
        return "grid"
    if any(a != b and (a in "3456789" or b in "3456789") for a, b in zip(row, other)):
        return "special"
    if any(c in "56789" for c in row):
        return "sustain"
    lost = [k for k, c in enumerate(row) if c in "12" and other[k] == "0"]
    added = [k for k, c in enumerate(other) if c in "12" and row[k] == "0"]
    if not lost and not added:
        return "same_rhythm"
    if max(len(lost), len(added)) > 3 or abs(len(lost) - len(added)) > 1:
        return "density"
    if any(k in held for k in lost + added):
        return "protected"
    if any(k in shared for k in lost):
        return "shared"
    if 0 in lost:
        return "boundary"
    removed = [proof(k) for k in lost]
    new = [proof(k) for k in added]
    if any(
        e["strength"] >= 0.75 or e["voice"] >= 0.55 or e["pitch_change"] or e["held"]
        for e in removed
    ):
        return "accent"
    if any(
        not e["onset"]
        or abs(e["offset_ms"]) > 24
        or e["strength"] < 0.48
        or e["breath"]
        for e in new
    ):
        return "unsupported"
    if len(new) > len(removed) and not any(
        e["strength"] >= 0.85
        or (e["part"] >= 0.6 and e["strength"] >= 0.7 and abs(e["offset_ms"]) <= 15)
        for e in new
    ):
        return "weak_addition"
    if len(removed) > len(new) and not any(
        not e["onset"] and e["part"] < 0.45 for e in removed
    ):
        return "thinning"

    def value(e):
        if not e["onset"]:
            return -0.30 if e["part"] < 0.45 else e["part"] * 0.5
        return e["strength"] - 0.004 * abs(e["offset_ms"])

    gain = sum(map(value, new)) - sum(map(value, removed))
    if gain < 0.16:
        return "support"
    changed = list(row)
    for k in lost + added:
        changed[k] = other[k]
    return dict(
        bar=number, added=added, removed=lost, gain=round(gain, 4), row="".join(changed)
    )


def proposals(a, b):
    """Adjacent displacements travel together. Independent beats can be rescued separately."""
    if len(a) != len(b) or any(c in "56789" for c in a + b):
        yield b
        return
    positions = [k for k, (x, y) in enumerate(zip(a, b)) if (x == "0") != (y == "0")]
    groups = []
    for k in positions:
        if not groups or (k - groups[-1][-1]) * 8 > len(a):
            groups.append([])
        groups[-1].append(k)
    for group in groups:
        trial = list(a)
        for k in group:
            trial[k] = b[k]
        yield "".join(trial)


def recover(
    rows,
    other,
    stats,
    bars,
    proof,
    shared,
    marked,
    rolls,
    similarity=None,
    protected=(),
):
    """Evaluate candidates against the unchanged full chart, not an accumulating allowance."""
    locked = protected_bars(rows, stats)
    locked.update(i + 1 for i in protected)
    masks = defaultdict(set)
    for i, k in marked:
        masks[i].add(k)
    # Keep matching openings of calls with different endings on the same grid.
    if similarity is not None:
        for pair in calls(events(rows), bars, similarity):
            for m in pair:
                masks[m].update(range(len(rows[m]) // 2))
    for field in ("changes", "contrast_accents"):
        for i, k in stats.get("movement", {}).get(field, []):
            masks[i - 1].add(k)
    for i, k in stats.get("link_review", {}).get("kept", []):
        masks[i - 1].add(k)
    for edit in stats.get("timing_edits", []):
        masks[edit["bar"] - 1].update((edit["slot"], edit["destination"]))
    for e in stats["evidence"]:
        if e["protected"] or e["reason"] not in ("attack", "support"):
            masks[e["bar"] - 1].add(e["slot"])
    for (a, _), (b, _), _, _ in rolls:
        locked.update(range(a + 1, b + 2))
    # Check spacing across bar lines, including roll endpoints.
    boundaries = [
        (bars[i].time(k), 0.128 if c in "34" else 0.135)
        for i, row in enumerate(rows)
        for k, c in enumerate(row)
        if c in "3456789"
    ]
    pending = []
    reasons = Counter()
    rejected = []

    def reject(bar, why):
        reasons[why] += 1
        rejected.append(dict(bar=bar, reason=why))

    for i, (a, b) in enumerate(zip(rows, other, strict=True)):
        if a == b:
            continue
        if len(a) == len(b) and all(
            (x in "1234") == (y in "1234") for x, y in zip(a, b)
        ):
            continue
        if i + 1 in locked:
            reject(i + 1, "protected")
            continue
        for partial in proposals(a, b):
            test = passage(
                i + 1, a, partial, lambda k: proof.at(i, k), masks[i], shared[i]
            )
            if isinstance(test, str):
                reject(i + 1, test)
            elif any(
                abs(bars[i].time(k) - t) < room - 1e-6
                for k in test["added"]
                for t, room in boundaries
            ):
                reject(i + 1, "spacing")
            else:
                pending.append(test)
    accepted = []
    original = events(rows)
    if pending and original:
        baseline = performance(original, bars)
        longest_play = expression.real_time(original, bars, rolls)["seconds"]
        limit, counts = shape(original, bars)
        for candidate in sorted(pending, key=lambda x: -x["gain"]):
            i = candidate["bar"] - 1
            after = rows.copy()
            line = list(after[i])
            for k in candidate["added"] + candidate["removed"]:
                line[k] = candidate["row"][k]
            after[i] = "".join(line)
            notes = events(after)
            if len(notes) < 2:
                reject(i + 1, "empty")
                continue
            if (
                expression.real_time(notes, bars, rolls)["seconds"]
                > longest_play + 0.375
            ):
                reject(i + 1, "rest")
                continue
            longest, dist = shape(notes, bars)
            if longest > limit or any(
                dist[k] > counts[k] for k in ("112", "212", "222")
            ):
                reject(i + 1, "run")
                continue
            banned = risk(notes, bars, baseline)
            if banned:
                reject(i + 1, banned)
                continue
            rows[i] = after[i]
            candidate.pop("row")
            candidate["evidence"] = [
                dict(
                    slot=k,
                    source=proof.at(i, k)["source"],
                    strength=proof.at(i, k)["strength"],
                    offset_ms=proof.at(i, k)["offset_ms"],
                )
                for k in candidate["added"] + candidate["removed"]
            ]
            accepted.append(candidate)
    return dict(
        accepted=sorted(accepted, key=lambda x: x["bar"]),
        rejected=dict(reasons),
        skipped=sorted(rejected, key=lambda x: x["bar"]),
    )


def refresh_history(notes, bars, stats):
    """Replay the logged color flips on the final timing grid, not on the old time axis."""
    report = stats["knowledge"]["phrase_color"]
    if "kdk" not in report:
        return
    ink = {k: "1" if v in "13" else "2" for k, v in notes.items()}
    score = SimpleNamespace(bars=bars, ink=ink)
    if "peaks" in report:
        report["hands"]["after"] = hand_balance.metrics(score)
        snap = report["peaks"]
        grid = peaks.Windows(score)
        current, load = grid.measure(score)
        snap["after"] = grid.summary(current, load, grid.switches(score))
        for i, k, v in snap["changes"]:
            ink[i - 1, k] = v
        base, strain = grid.measure(score)
        snap.update(
            before=grid.summary(base, strain, grid.switches(score)),
            clips=grid.clips(base, strain, current, load),
            timeline=grid.timeline(base, current),
        )
        for i, k, v in report["hands"]["changes"]:
            ink[i - 1, k] = v
        for slots in report["ddk"]["strokes"]:
            for i, k in slots:
                ink[i - 1, k] = "1" if ink[i - 1, k] == "2" else "2"
        report["hands"]["before"] = hand_balance.metrics(score)
    # Counts in the finishing report refer to successive stages. Reconstruct
    # each of those stages, since inserting one hit may join two shorter runs.
    _, final_counts = shape(notes, bars)
    _, before_ddk = shape(ink, bars)
    for key in ("kdk", "kkk"):
        for slots in report[key].get("strokes", []):
            for i, k in slots:
                ink[i - 1, k] = "1" if ink[i - 1, k] == "2" else "2"
    _, before_balance = shape(ink, bars)
    for key, code in (("ddk", "112"), ("kdk", "212"), ("kkk", "222")):
        if key not in report:
            continue
        entry = report[key]
        entry["total"] = sum(final_counts.values())
        entry["before"] = (before_ddk if key == "ddk" else before_balance)[code]
        entry["after"] = final_counts[code]


def changed_bars(left, right):
    """Separate timing changes from voicing-only edits on equivalent grids."""

    def attacks(row):
        return {k * 48 // len(row): c for k, c in enumerate(row) if c in "1234"}

    timing, colors = [], []
    for i, (a, b) in enumerate(zip(left, right, strict=True), 1):
        x, y = attacks(a), attacks(b)
        if x.keys() != y.keys():
            timing.append(i)
        elif x != y:
            colors.append(i)
    return timing, colors


def evaluate_plan(stable, fresh, original, trial, bars, fresh_bars, similarity):
    """Compare both finished outputs, including anything the local pass recovered."""
    reasons = list(trial["reasons"])
    if trial["final"] >= original["final"]:
        reasons.append("no_gain")
    details = {}
    for course in trial["courses"]:
        a, b = stable[course][2], fresh[course][2]
        pool = b["arrangements"].get("planning", {})
        timing, colors = changed_bars(stable[course][0], fresh[course][0])
        details[course] = dict(
            timing_bars=timing,
            voicing_bars=colors,
            tested=sum(x["tested"] for x in pool.values()),
            changes=dict(
                Counter(r["reason"] for x in pool.values() for r in x["changes"])
            ),
            locked_beats=sum(x["locked_beats"] for x in pool.values()),
        )

        def check(violation, key):
            if violation:
                reasons.append(course + " " + key)

        for key in ("weak", "missed"):
            check(b["alignment"][key] > a["alignment"][key], key)
        for key in ("bridges", "max16", "peak4"):
            check(b[key] > a[key], key)
        check(
            b["without_rest"]["seconds"] > a["without_rest"]["seconds"] + 0.375, "rest"
        )
        check((b["repeated_bar_pct"] or 0) < (a["repeated_bar_pct"] or 0), "return")
        for kind, old in a["sticking"].items():
            new = b["sticking"][kind]
            check(
                new["pressure"] > old["pressure"]
                or sum(new["rapid_moves"]) > sum(old["rapid_moves"]),
                kind,
            )
        for pattern in ("112", "212", "222"):
            counts = [s["vocabulary"]["short_patterns"].get(pattern, 0) for s in (a, b)]
            check(counts[1] > counts[0], pattern)
        if stable[course][0] != fresh[course][0]:
            before, after = events(stable[course][0]), events(fresh[course][0])
            check(
                not calls(before, bars, similarity)
                <= calls(after, fresh_bars, similarity),
                "opening",
            )
            old = performance(before, bars)[0]
            new = performance(after, fresh_bars)[0]
            for width in ("1", "2", "4"):
                check(new["moves"][width] > old["moves"][width], "peak_" + width)
            check(new["busy_seconds"] > old["busy_seconds"], "sustained")
    return dict(
        selected=not reasons,
        reasons=list(dict.fromkeys(reasons)),
        classic=original["final"],
        classic_reasons=original["reasons"],
        classic_choice=original["choice"],
        phrase=trial["final"],
        courses=details,
    )


def combine(stable, proposed, contexts, bars, bpm, similarity, verdict):
    """Pick independent musical changes on the stable grid. Keep the pair coherent."""
    current = {name: events(chart[0]) for name, chart in stable.items()}
    changed = False
    local = {}
    for name, ctx in contexts.items():
        rows, _, stats = stable[name]
        shared = defaultdict(set)
        for c, notes in current.items():
            if c != name:
                for i, k in notes:
                    shared[i].add(k)
        result = recover(
            rows,
            proposed[name][0],
            stats,
            bars,
            ctx.proof,
            shared,
            ctx.marked,
            ctx.rolls,
            similarity,
            ctx.protected,
        )
        local[name] = result
        if not result["accepted"]:
            continue
        changed = True
        current[name] = events(rows)
        ctx.proof.annotate(rows, ctx.voices, ctx.protected, ctx.marked, stats)
        new_keys = {
            (item["bar"], k) for item in result["accepted"] for k in item["added"]
        }
        for note in stats["evidence"]:
            if (note["bar"], note["slot"]) in new_keys:
                note["reason"] = "reconstructed"
        refresh_history(current[name], bars, stats)
    if changed:
        previous = {}
        for name, (_, _, stats) in stable.items():
            if name in contexts:
                ctx = contexts[name]
                measure(
                    name,
                    stats,
                    current[name],
                    previous,
                    4,
                    bars,
                    bpm,
                    ctx.target,
                    ctx.rolls,
                )
            previous = current[name]
        verdict["choice"] = "hybrid"
    verdict["local"] = local
    verdict["final"] = round(
        sum(
            sum(listening.course_cost(stable[c][2]).values())
            for c in ("Oni", "Edit")
            if c in stable
        ),
        3,
    )
