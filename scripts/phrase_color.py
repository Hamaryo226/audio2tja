"""Reconcile colors once all rhythmic edits are known. Never insert, move or resize a hit."""

from collections import defaultdict

import numpy as np

import stems
import hands
import hand_balance
import peaks
import motifs
import triple_color
import timbre
import variety
import vocal


class Score:
    """Use 48 ticks per bar so that a local triplet does not hide an adjacent straight run."""

    def __init__(self, rows, bars, f, locked, marked):
        self.bars = bars
        self.f = f
        self.ink = {}
        self.frozen = set()
        self.blocked = set()
        self.evidence = {}
        self.hand_links = defaultdict(list)
        self.sticking = (defaultdict(list), defaultdict(list))
        self.triples = {}
        self.containing = {}
        self.rowkeys = [{} for _ in rows]
        groups = []
        last = -10
        for i, row in enumerate(rows):
            for k, c in enumerate(row):
                if c == "0":
                    continue
                if c not in "1234":
                    last = -10
                    self.blocked.add(i)
                    continue
                key = i, k
                tick = i * 48 + k * 48 // len(row)
                self.rowkeys[i][tick % 48] = key
                self.ink[key] = "1" if c in "13" else "2"
                if c in "34" or i in locked or key in marked:
                    self.frozen.add(key)
                if tick - last != 3:
                    groups.append([])
                groups[-1].append(key)
                last = tick
        self.runs = groups
        for group in groups:
            if len(group) == 3:
                run = tuple(group)
                self.triples[group[0]] = run
                for k in group:
                    self.containing[k] = run
        # A color change affects only the two neighboring strokes on the same hand.
        for reset in (False, True):
            for key, _, other, gap in hands.strokes(self.ink, bars, 4, reset):
                if other is None or gap >= 0.27:
                    continue
                cost = hands.switch_cost(gap)
                for a, b in ((key, other), (other, key)):
                    self.hand_links[a].append((b, 0.12 + cost))
                    self.sticking[reset][a].append((b, cost))

    def code(self, run):
        return "".join(self.ink[k] for k in run)

    def signature(self, i, end=48):
        return tuple((t, self.ink[key]) for t, key in self.rowkeys[i].items() if t < end)

    def sound(self, key):
        """Signed rim evidence is separate from attack strength. A loud ambiguous hit may be either color."""
        if key not in self.evidence:
            i, k = key
            b = self.bars[i]
            q, j = b.hits.get(k, (0, None))
            t = b.time(k)
            if self.f.parts is not None:
                _, kick, snare, bass, _, fx = stems.at(self.f, t)
                contrast = max(snare, 0.8 * fx) - max(kick, 0.72 * bass)
            elif j is not None:
                low, _, high, air = self.f.bands[j]
                contrast = max(high, 0.65 * air) - low
            else:
                contrast = 0
            self.evidence[key] = float(min(1, q)), float(contrast), float(vocal.at(self.f, t)[0])
        return self.evidence[key]

    def penalty(self, key):
        q, t, v = self.sound(key)
        support = t if self.ink[key] == "2" else -t
        i, k = key
        if (
            key in self.frozen
            or (not k and q >= 0.55)
            or support > 0.48
            or (support > 0.28 and q > 0.72)
        ):
            return None
        return 0.32 * q + 1.25 * support + 0.12 * v + 0.19 * (k * 4 % self.bars[i].division == 0)

    def travel(self, changes):
        """Combined local change in quick switches under both sticking styles."""
        return sum(
            w * (1 if self.ink[k] == self.ink[other] else -1)
            for k in changes
            for other, w in self.hand_links[k]
            if other not in changes
        )

    def flip(self, changes):
        for key in changes:
            self.ink[key] = "2" if self.ink[key] == "1" else "1"


def balance(score, guide):
    """Compatibility entry for the KDK report."""
    return triple_color.balance(score, guide)["212"]


def opening_similarity(score, i, j):
    # Compare all detected sounds in the first half, even attacks that were not charted.
    vectors = []
    for a in (i, j):
        b = score.bars[a]
        v = np.zeros((24, 4))
        for k, (q, _) in b.hits.items():
            t = k * 48 // b.division
            if t >= 24:
                continue
            _, tone, voice = score.sound((a, k))
            v[t] = (min(q, 1), max(0, tone), max(0, -tone), voice)
        if np.count_nonzero(v[:, 0]) < 2:
            return 0.0
        vectors.append(v / max(1e-7, np.linalg.norm(v)))
    return float((vectors[0] * vectors[1]).sum())


def options(score, roles, i, j, end):
    """Prefer a clear version of a phrase, even if it is heard later in the song."""
    row, ref = score.rowkeys[i], score.rowkeys[j]
    delta = set()
    price = 0.0
    for t, key in row.items():
        if t >= end or score.ink[key] == score.ink[ref[t]]:
            continue
        cost = score.penalty(key)
        if cost is None or cost > 0.8:
            return None
        _, x, v = score.sound(key)
        _, y, w = score.sound(ref[t])
        # A change of instrument or a newly articulated lyric deserves its own answer.
        if abs(x - y) > (0.45 if t >= 24 else 0.7) and x * y < 0:
            return None
        if abs(v - w) > (0.38 if t >= 24 else 0.57) and "vocal" in (roles[i], roles[j]):
            return None
        if t >= 24 and abs(v - w) > 0.85:
            return None
        if (score.ink[ref[t]] == "1" and x > 0.26) or (score.ink[ref[t]] == "2" and x < -0.26):
            return None
        delta.add(key)
        price += cost
    if not delta or len(delta) > min(3, max(1, sum(t < end for t in row) // 2)):
        return None
    # Keep protected triples, including those crossing a bar line.
    for run in {score.containing[k] for k in delta if k in score.containing}:
        old = score.code(run)
        new = "".join(c if k not in delta else "1" if c == "2" else "2" for k, c in zip(run, old))
        if "212" in (old, new):
            return None
    travel = score.travel(delta)
    if travel > 1.6:
        return None
    return delta, price + 0.6 * travel


def reconcile(score, guide, roles, hot, similarity, returns=()):
    """Choose independent high-confidence returns. A different cadence keeps its last two beats."""
    changed = []
    full = [score.signature(i) for i in range(len(score.bars))]
    first = [score.signature(i, 24) for i in range(len(full))]
    fixed = set(score.blocked) | set(guide.issues)
    matched = set()
    # Outside the local window require a detected multi-bar return, e.g. a later chorus.
    distant = {a + k: b + k for a, b, n in returns if a - b > 16 and n >= 2 for k in range(n)}
    candidates = []
    for i, row in enumerate(score.rowkeys):
        if len(row) < 4:
            continue
        sources = list(range(max(0, i - 16), i))
        if i in distant:
            sources.append(distant[i])
        for j in sources:
            ref = score.rowkeys[j]
            if len(ref) < 4:
                continue
            sim = float(similarity[i, j])
            if full[i] == full[j]:
                fixed.update((i, j))
                continue
            if sim < 0.58:
                continue
            if first[i] == first[j] and sim >= 0.80:
                matched.update((i, j))
            context = max(
                (float(similarity[i + d, j + d]) for d in (-1, 1) if j + d >= 0 and i + d < len(full)),
                default=0.0,
            )
            related = roles[i] == roles[j]
            if not related and sim < 0.85:
                continue
            if (
                row.keys() == ref.keys()
                and (hot[i] == hot[j] or sim >= 0.92)
                and (sim >= 0.81 or sim >= 0.76 and context >= 0.68)
            ):
                candidates.append((i, j, 48, sim, context))
            if len(first[i]) < 2 or first[i] == first[j] or (context < 0.61 and sim < 0.78):
                continue
            if [x for x, _ in first[i]] != [x for x, _ in first[j]]:
                continue
            onset = opening_similarity(score, i, j)
            if onset >= 0.80:
                candidates.append((i, j, 24, (onset + sim) / 2, context))
    ranked = []
    for i, j, end, sim, context in candidates:
        if i in guide.issues or j in guide.issues or i in score.blocked or j in score.blocked:
            continue
        distance = i - j
        preference = 0.04 * (distance % 2 == 0) + 0.02 * (distance % 4 == 0)
        for dest, source in ((i, j), (j, i)):
            if dest in fixed:
                continue
            plan = options(score, roles, dest, source, end)
            if not plan:
                continue
            flips, price = plan
            # Keep already recognizable two-beat pickups when the reply changes.
            if dest in matched and any(k * 2 < score.bars[a].division for a, k in flips):
                continue
            rank = (
                sim
                + 0.08 * context
                + preference
                + 0.11 * (end == 48)
                - 0.05 * price
                + 0.015 * (dest > source)
            )
            ranked.append((rank, dest, source, end, flips, sim))
    limits = {
        48: max(1, round(guide.repeat * sum(len(s) >= 4 for s in full))),
        24: max(1, round(guide.tail * len(full))),
    }
    edited = set()
    for _, i, j, end, delta, sim in sorted(ranked, key=lambda r: -r[0]):
        if not limits[end] or i in fixed or j in edited:
            continue
        colors = score.signature(j, end)
        if sim < 0.96 and sum(score.signature(a, end) == colors for a in range(max(0, i - 12), i)) >= 3:
            continue
        # Recheck boundaries against the latest neighbors, including runs crossing a bar line.
        if not options(score, roles, i, j, end):
            continue
        score.flip(delta)
        limits[end] -= 1
        fixed.update((i, j))
        edited.add(i)
        changed.append(
            dict(
                bar=i + 1,
                source=j + 1,
                beats=end // 12,
                slots=sorted(k for _, k in delta),
                similarity=round(sim, 4),
            )
        )
    return sorted(changed, key=lambda item: item["bar"])


def resolve(
    rows, bars, f, guide, course, roles, hot, similarity, locked, marked, returns=(), *, accents=()
):
    if course not in ("Oni", "Edit") or not guide.population_weight:
        return
    score = Score(rows, bars, f, set(locked) | set(guide.approved), marked)
    result = {}
    # Settle recurring calls first. Their equal signatures then travel together
    # through triple scoring, even when one version was clearer than the other.
    result["returns"] = reconcile(score, guide, roles, hot, similarity, returns)
    if guide.population_weight >= 0.18:
        score.frozen.update((i - 1, k) for i, k in accents)
        linked = hand_balance.keep_calls(score, similarity, result["returns"])
        result["instrument_changes"] = timbre.adjust(score, roles, linked)
        result["variations"] = variety.develop(score, guide, linked, similarity)
    if course == "Edit":
        reports = triple_color.balance(score, guide, hot, similarity, result["returns"])
        result.update(kdk=reports["212"], kkk=reports["222"])
        if guide.population_weight >= 0.18:
            # A contrast picked from the separated percussion and an intentional
            # repeating hand pattern outrank further movement reductions.
            score.frozen.update((i - 1, k) for i, k in accents)
            score.frozen.update(motifs.intentional(rows, bars, 4))
            hand_balance.refine(score, guide, hot, similarity, result)
            peaks.refine(score, similarity, result)
        for code, report in reports.items():
            report["after"] = sum(score.code(r) == code for r in score.triples.values())
    for (i, k), c in score.ink.items():
        if rows[i][k] in "12" and rows[i][k] != c:
            rows[i] = rows[i][:k] + c + rows[i][k + 1 :]
    guide.report["phrase_color"] = result
