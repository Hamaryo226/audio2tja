"""Score complete arrangements, recognize transitions and polish isolated accents."""

from collections import Counter
import numpy as np
import coach
import hands
import instruments
import revisions
import stems
import vocal

DIRECTIONS = ("motif", "syncopation", "space", "sung", "percussion", "reference")


def structure(bars, spans, hot, arc, parts, sim, f):
    result = []
    for j, (a, z) in enumerate(spans):
        v = parts[a:z, 0].mean()
        energy = arc[j]["energy"]
        repeated = any(
            np.mean([sim[i, i - gap] for i in range(a, z)]) > 0.79 for gap in range(z - a, a + 1)
        )
        if hot[a]:
            kind = "chorus" if v > 0.08 else "drop"
        elif j == 0 and v < 0.08:
            kind = "intro"
        elif j == len(spans) - 1 and (energy < 0.85 or v < 0.06):
            kind = "outro"
        elif energy < 0.48:
            kind = "break"
        elif z < len(bars) and hot[z]:
            kind = "pre_chorus"
        elif v < 0.07 and parts[a:z].max() > 0.02:
            kind = "instrumental"
        elif repeated and v > 0.08:
            kind = "return"
        else:
            kind = "verse"
        salient = {}
        if f.details is not None:
            samples = np.array([instruments.at(f, b.time(k)) for b in bars[a:z] for k in b.hits])
            if len(samples):
                salient = {
                    key: int(n)
                    for key, n in zip(instruments.NAMES, np.sum(samples >= 0.55, axis=0))
                    if n
                }
        result.append(
            dict(
                function=kind,
                recurring=bool(repeated),
                voice=round(float(v), 3),
                instrument_hits=salient,
            )
        )
    return result


def section_roles(roles, parts, spans, functions, focus):
    if focus != "auto":
        return
    for (a, b), form in zip(spans, functions):
        kind = form["function"]
        if kind in ("intro", "instrumental", "drop", "outro") and form["voice"] < 0.06:
            for i in range(a, b):
                if roles[i] == "vocal":
                    v, k, s, low, lead, fx = parts[i]
                    roles[i] = (
                        "lead" if lead >= max(k, s, low) else "bass" if low > max(k, s) else "drums"
                    )
        if kind == "pre_chorus" and b - a > 2 and max(parts[b - 1, 1:3]) > 0.20:
            roles[b - 1] = "drums"


def cues(f, bars, meter, roles, style):
    out = {}
    if f.details is None:
        return out
    for i, b in enumerate(bars):
        for k in b.hits:
            kick, snare, hat, tom, crash, bass, change, pluck, ring, chord, unison = instruments.at(
                f, b.time(k)
            )
            if roles[i] == "drums":
                value = max(kick, snare, 0.85 * tom, 0.52 * hat, 0.68 * crash)
            elif roles[i] == "bass":
                value = bass + 0.4 * change
            elif roles[i] == "lead":
                value = max(pluck, chord, 0.45 * ring)
            elif roles[i] == "fx":
                value = max(hat, crash, pluck)
            else:
                value = vocal.at(f, b.time(k))[0]
            out[i, k] = float(0.24 * value + 0.25 * unison)
    return out


def candidate(name, roles, target, focus, f):
    variant = DIRECTIONS.index(name) % 3
    t = target.copy()
    if name == "sung":
        variant = 2
        t["sixteenth"] -= 5
        if focus == "auto" and target.get("edit_mode") != "reinforce":
            roles = ["vocal" if f.separation == "demucs" else "lead"] * len(roles)
    elif name == "percussion":
        variant = 1
        if focus == "auto" and target.get("edit_mode") != "reinforce":
            roles = ["drums"] * len(roles)
        t["sixteenth"] += 4
    elif name == "reference":
        variant = 0
        t["imitation"] = True
    return variant, roles, t


def transitions(events, bars, meter):
    """Track maximal runs and the following hand across commas, including 2-1-2."""
    keys = sorted(events)
    groups = []
    cross = 0
    hand = 0
    last = None
    for i, k in keys:
        beat = i * meter + k * meter / bars[i].division
        if last is None or beat - last > 0.50001:
            hand = 0
        if last is None or abs(beat - last - 0.25) > 0.0001:
            groups.append([beat, beat, 0, i, hand])
        elif groups[-1][3] != i:
            cross += 1
            groups[-1][3] = i
        groups[-1][1] = beat
        groups[-1][2] += 1
        last = beat
        hand = 1 - hand
    counts = Counter()
    for a, b in zip(groups, groups[1:]):
        if b[0] - a[1] <= 0.50001 and max(a[2], b[2]) > 1:
            counts[f"{a[2]}-{b[2]}"] += 1
    triplets = [
        b[3] + 1
        for a, b, c in zip(groups, groups[1:], groups[2:])
        if (a[2], b[2], c[2]) == (2, 1, 2) and max(b[0] - a[1], c[0] - b[1]) <= 0.50001
    ]
    return dict(
        across_bars=cross,
        connections=dict(counts),
        two_one_two=triplets,
        reverse_entries=sum(int(g[4]) for g in groups if g[2] >= 3),
    )


def visual(events, bars, meter):
    groups = transitions(events, bars, meter)
    keys = sorted(events)
    if not keys:
        return dict(crowded=0, abrupt=0, peak_switches=0, cost=0.0)
    t = np.array([bars[i].time(k) for i, k in keys])
    rim = np.array([events[key] in "24" for key in keys])
    big = np.array([events[key] in "34" for key in keys])
    packed = int(np.sum((np.diff(t) < 0.128 - 1e-5) & (big[1:] | big[:-1])))
    changes = t[1:][rim[1:] != rim[:-1]]
    peak = int(max(np.searchsorted(changes, changes + 1.5) - np.arange(len(changes)), default=0))
    # Abrupt changes in spacing pose a recognition cost even without color changes.
    gaps = np.diff(t)
    abrupt = int(sum((gaps[1:] < 0.12) & (gaps[:-1] > gaps[1:] * 2.6)))
    cost = (packed * 0.35 + abrupt * 0.08 + len(groups["two_one_two"]) * 0.06) / len(t) + 0.012 * max(
        0, peak - 12
    )
    return dict(crowded=packed, abrupt=abrupt, peak_switches=peak, cost=round(float(cost), 5))


def judge(events, bars, meter, roles, target, budget, personal):
    if not events:
        return -100.0
    v = visual(events, bars, meter)
    joined = transitions(events, bars, meter)
    labels = joined["connections"]
    total = sum(labels.values())
    dominant = max(labels.values(), default=0) / max(total, 1)
    traits = coach.traits(events, bars, meter, roles)
    taste = float(personal @ traits)
    load = abs(len(events) - sum(budget)) / max(1, len(events))
    return float(taste - 0.60 * load - 0.85 * v["cost"] - 0.22 * max(0, dominant - 0.55) * (total > 8))


def transitions_cost(left, right, events, bars, meter, level):
    if not left or not right:
        return 0.0
    if bars[right[0][0]].time(right[0][1]) - bars[left[-1][0]].time(left[-1][1]) > 0.30:
        return 0.0
    both = {k: events[0][k] for k in left[-9:]}
    both.update({k: events[1][k] for k in right[:9]})
    links = transitions(both, bars, meter)
    return 0.045 * len(links["two_one_two"]) + (0.03 if level <= 8 else 0.012) * links["reverse_entries"]


def retry_links(rows, bars, meter, protected, marked, level):
    """Re-test quick changes on the same hand near a boundary after tuplets and movement edits."""
    events = {(i, k): c for i, row in enumerate(rows) for k, c in enumerate(row) if c in "1234"}
    order = list(events)
    changed = []
    tried = 0
    seen = set()
    for j in range(2, len(order) - 2):
        i, k = key = order[j]
        if (
            i in protected
            or key in marked
            or i in seen
            or events[key] in "34"
            or k * meter % bars[i].division == 0
            or bars[i].hits.get(k, (0,))[0] > 0.40
        ):
            continue
        a, b = order[j - 2], order[j + 2]
        if a[0] == b[0] or bars[b[0]].time(b[1]) - bars[a[0]].time(a[1]) > (
            0.52 if level <= 8 else 0.44
        ):
            continue
        if events[a] != events[b] or events[a] in "34" or events[a] == events[key]:
            continue
        # Changing the weak interior color must help one playing style and hurt neither.
        first = max(0, j - 12)
        section = {p: events[p] for p in order[first : j + 13]}
        before = hands.compare(section, bars, meter)
        section[key] = events[a]
        after = hands.compare(section, bars, meter)
        tried += 1
        gains = [before[k]["pressure"] - after[k]["pressure"] for k in before]
        if min(gains) < 0 or max(gains) < 0.005:
            continue
        events[key] = events[a]
        rows[i] = rows[i][:k] + events[key] + rows[i][k + 1 :]
        changed.append([i + 1, k])
        seen.add(i)
    return dict(tried=tried, kept=changed)


def refine_edges(events, bars, f, meter, excluded, hot, protected, level, edit, model, mix=None):
    """Bound correction strength and require an audible attack before changing note placement."""
    edits = []
    if not events:
        return edits
    original = sorted(events)
    if model is not None and meter == 4:
        keys, x = revisions.features(mix or f, bars, events, level, edit, hot)
        votes = x @ model.T
        options = []
        for (i, k), (keep, don, large) in zip(keys, votes):
            b = bars[i]
            key = i, k
            if key in excluded or i in protected or k not in b.hits:
                continue
            q, j = b.hits[k]
            if key not in events:
                if keep < 0.20 or q < 0.54 or abs(f.times[j] - b.time(k)) > 0.022:
                    continue
                if not (
                    k % 4 == 0
                    and 1 <= k <= 13
                    and all(events.get((i, k + d)) in ("1", "2") for d in (-2, 2))
                    and not any((i, k + d) in events for d in (-1, 1))
                ):
                    continue
                options.append((keep, key, "1" if don >= 0 else "2", "recover"))
            elif key != original[0] and key != original[-1]:
                c = events[key]
                if c in "34" and large < -0.31 and q < 0.68:
                    options.append((-large, key, str(int(c) - 2), "soften"))
                elif (
                    c in "12"
                    and k % 4 != 0
                    and keep < -0.13
                    and q < 0.23
                    and (i, k - 1) not in events
                    and (i, k + 1) not in events
                ):
                    options.append((-keep, key, "0", "omit"))
                elif (
                    c in "12" and q < 0.6 and abs(don) > 0.19 and (don > 0) == (c == "2") and k % 4 != 0
                ):
                    options.append((abs(don), key, "1" if don > 0 else "2", "color"))
        used = set()
        for _, key, c, reason in sorted(options, reverse=True):
            if len(used) >= max(1, len(events) // 40) or key[0] in used:
                continue
            if c == "0":
                del events[key]
            else:
                events[key] = c
            used.add(key[0])
            edits.append([key[0] + 1, key[1], reason])
    for end in (False, True):
        seq = sorted(events, reverse=end)
        i, k = key = seq[0]
        b = bars[i]
        t = b.time(k)
        q = b.hits.get(k, (0,))[0]
        part = stems.at(f, t)
        strong = max(part[1], part[2], part[3], instruments.at(f, t)[-1])
        if len(seq) > 2 and end:
            j, x = seq[1]
            gap = t - bars[j].time(x)
            other = bars[j].hits.get(x, (0,))[0]
            # A quiet tail after a clear syllable is not a second accent.
            before = bars[j].time(x)
            accent = stems.at(f, before)[0]
            syllable, hold, _ = vocal.at(f, t)
            sung_tail = (
                strong < 0.24
                and part[4] < 0.33
                and accent > 0.52
                and x * meter % bars[j].division == 0
                and vocal.at(f, before)[0] > 0.5
                and q < min(0.49, other * 0.85)
                and (hold or syllable < 0.24 or (part[0] < 0.5 * accent and q < 0.37))
            )
            if (
                i not in protected
                and gap < 0.32
                and (sung_tail or (q < 0.26 and other > 0.62 and strong < 0.48 and syllable < 0.47))
            ):
                del events[key]
                edits.append([i + 1, k, "release"])
                i, k = key = seq[1]
                b = bars[i]
                t = b.time(k)
                q = other
                part = stems.at(f, t)
                strong = max(part[1], part[2], part[3], instruments.at(f, t)[-1])
                seq = seq[1:]
        if i in protected or key not in events:
            continue
        c = events[key]
        gap = abs(t - bars[seq[1][0]].time(seq[1][1])) if len(seq) > 1 else 1.0
        if (
            end
            and part[0] > 0.56
            and vocal.at(f, t)[0] > 0.5
            and gap > 0.16
            and k * meter % b.division == 0
            and strong < 0.35
        ):
            new = "3" if q > 0.55 or k == 0 else "1"
        elif q > 0.70 and strong > 0.62 and gap > 0.16:
            new = "4" if part[2] > part[1] + 0.42 and part[3] < 0.35 else "3"
        elif part[0] > 0.46 and strong < 0.42 or q < 0.32:
            new = "1" if c in "13" else "2"
        else:
            continue
        if c != new:
            events[key] = new
            edits.append([i + 1, k, "ending" if end else "opening"])
    return edits
