"""Quantize musical events, choose recurring phrases, then arrange each course."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

import direction
import duels
import director
import regions
import nuance
import coach
import expression
import hands
import listening
import phrases
import planning
import motifs
import phrase_color
import numpy as np
import phrasing
import preference
import refine
import sections
import selection
import stems
import vocal
from analysis import FPS
from difficulty import estimate, profile, statistics, vocabulary, workload


@dataclass
class Bar:
    start: float
    length: float
    division: int
    hits: dict
    power: float
    repeat: int | None = None
    grid_reference: int | None = None

    def time(self, slot):
        return self.start + slot * self.length / self.division


def analyze_bars(f, edges, meter, *, with_similarity=False):
    bars = [Bar(start, end - start, 4 * meter, {}, 0.0) for start, end in zip(edges, edges[1:])]
    evidence = []
    for start, end in zip(edges, edges[1:]):
        step = (end - start) / meter
        # Test triplets only on events away from the beat, so loud kicks cannot mask swing.
        ix = np.flatnonzero((f.times >= start - 0.045) & (f.times < end - 0.045))
        pos = (f.times[ix] - start) / step
        off = abs(pos - np.rint(pos)) > 0.15

        def support(div):
            err = abs(pos - np.rint(pos * div) / div)
            return np.sum(f.strength[ix][off] * np.maximum(0, 1 - err[off] / 0.115))

        evidence.append((support(3), support(4), ix, pos))
    sim = motifs.similarity(f, bars, meter)
    for index, bar in enumerate(bars):
        start, end = bar.start, bar.start + bar.length
        step = bar.length / meter
        _, _, ix, pos = evidence[index]
        sub, bar.grid_reference = motifs.grid_choice(index, evidence, sim)
        hits = {}
        for slot, i in zip(np.rint(pos * sub).astype(int), ix):
            diff = abs(start + step * slot / sub - f.times[i])
            if not 0 <= slot < meter * sub or diff > min(0.066, 0.48 * step / sub):
                continue
            quality = f.strength[i] * (1 - 0.45 * diff / (0.5 * step / sub))
            if quality > hits.get(slot, (0,))[0]:
                hits[int(slot)] = (quality, i)
        rms = f.energy[max(0, round(start * FPS)) : round(end * FPS)]
        power = (0.6 * np.mean(rms) if len(rms) else 0) + sum(q for q, _ in hits.values()) / (3 * meter)
        bar.division, bar.hits, bar.power = meter * sub, hits, float(power)
    # Match rhythm AND timbre, with one descriptor per subdivision.
    descriptors = []
    for i, bar in enumerate(bars):
        vec = np.zeros((bar.division, 4))
        for k, (q, j) in bar.hits.items():
            vec[k] = f.bands[j] * q**0.5
        vec /= max(np.linalg.norm(vec), 1e-6)
        if len(bar.hits) >= 3:
            similarity, previous = max(
                (
                    (np.sum(vec * descriptors[j]), j)
                    for j in range(max(0, i - 96), i)
                    if bars[j].division == bar.division
                ),
                default=(0, None),
            )
            if similarity > 0.89:
                bar.repeat = previous
        descriptors.append(vec)
    return (bars, sim) if with_similarity else bars


def climaxes(bars):
    """Find separated peaks in phrase energy. Ranges are zero-based, end exclusive."""
    n = len(bars)
    if n < 4:
        return []
    power = np.array([b.power for b in bars])
    widths = [w for w in (4, 8, 12, 16, 24, 32) if w <= n // 3] or [max(2, n // 4)]
    candidates = []
    for width in widths:
        for a in range(n - width + 1):
            b = a + width
            if power[a] < 0.14 or np.count_nonzero(power[a:b] < 0.12) > width / 6:
                continue
            # Score both edges: don't stop halfway through a returning chorus.
            lift = power[a : a + 2].mean() - (power[max(0, a - 3) : a].mean() if a else power[a])
            release = power[b - 2 : b].mean() - (power[b : b + 2].mean() if b < n else power[b - 1])
            repeated = sum(x.repeat is not None and a - x.repeat >= 4 for x in bars[a:b])
            score = power[a:b].mean() + 0.24 * lift + 0.23 * release + 0.11 * repeated / width
            score += 0.045 * (a % 4 == 0) + 0.19 * min(1, width / 16) - 0.075 * (width < 8)
            candidates.append((score, a, b))
    chosen = []
    best = max((s for s, _, _ in candidates), default=0)
    for score, a, b in sorted(candidates, key=lambda x: -x[0]):
        if chosen and (score < 0.70 * best or np.ptp(power) < 0.18):
            break
        if all(b + 4 <= left or a >= right + 4 for left, right in chosen):
            while b > a + 1 and power[b - 1] < 0.13:
                b -= 1
            chosen.append((a, b))
            if len(chosen) >= min(5, 1 + n // 34):
                break
    merged = []
    for a, b in sorted(chosen):
        if merged and a - merged[-1][1] <= 4 and np.min(power[merged[-1][1] : a]) > 0.72 * power.mean():
            a = merged.pop()[0]
        merged.append((a, b))
    return merged


def find_rolls(f, bars, hot=None):
    """Look for a sounding tail between clear attacks, even across a bar line."""
    slots = [
        (i, k) for i, b in enumerate(bars) for k in range(b.division) if 0 <= b.time(k) < f.duration
    ]
    times = [bars[i].time(k) for i, k in slots]
    attacks = [a for a, (i, k) in enumerate(slots) if k in bars[i].hits and bars[i].hits[k][0] >= 0.49]
    rolls = []
    blocked = set()
    if len(attacks) < 6:
        return rolls, blocked
    last = -10.0
    for a, b in zip(attacks, attacks[1:]):
        t = times[a]
        if t - last < 10 or not 0.86 <= times[b] - t <= 4:
            continue
        # Stop on a drop in sustained energy or before the next response.
        end = min(times[b] - 0.20, t + 3.5)
        if f.separation == "demucs":
            # Protect vocal re-entries even when drums mask them in the mix.
            lo = round((t + 0.10) * FPS)
            voice = f.parts[lo : round((end + 0.10) * FPS), 0]
            restart = np.flatnonzero(voice > 0.68)
            if len(restart):
                end = min(end, (lo + restart[0]) / FPS - 0.15)
            if end - t < 0.62 or np.mean(voice) > 0.185:
                continue
        env = f.energy[round(t * FPS) : round(end * FPS)]
        if len(env) < 10:
            continue
        quiet = np.flatnonzero(np.convolve(env, np.ones(10) / 10, "valid") < 0.16)
        if len(quiet):
            end = min(end, t + quiet[0] / FPS)
        z = bisect_right(times, end) - 1
        duration = times[z] - t
        if duration < 0.62 or len(blocked) + z - a + 1 >= len(slots) - 2:
            continue
        i, k = slots[a]
        following, tick = slots[b]
        arrival = (tick == 0 or bars[following].hits[tick][0] > 0.85) and times[b] - times[z] < 0.46
        kind = "7" if duration >= 1.10 and arrival else "6" if bars[i].hits[k][0] > 1 else "5"
        rolls.append((slots[a], slots[z], kind, duration))
        blocked.update(slots[a : z + 1])
        last = times[z]
    if hot is not None and f.separation == "demucs":
        # A held vocal or instrumental lift may have a busy backing track.
        # Admit a roll across that backing only when the next phrase clearly
        # changes role, the voice stays quiet and there is no actual silence.
        for i, bar in enumerate(bars[:-1]):
            edge = bars[i + 1].start
            if not bar.hits or bar.start < 0 or edge + 0.35 >= f.duration:
                continue
            if any(abs(bars[end[0]].time(end[1]) - edge) < 12 for _, end, _, _ in rolls):
                continue
            lo = round((bar.start + 0.12) * FPS)
            hi = round((edge - 0.20) * FPS)
            voice = f.parts[lo:hi, 0]
            if not len(voice) or voice.max() > 0.58 or voice.mean() > 0.14:
                continue
            returning = f.parts[round(edge * FPS) : round((edge + 0.40) * FPS), 0].mean()
            if hot[i] == hot[i + 1] and returning - voice.mean() < 0.135:
                continue
            if np.percentile(f.energy[lo:hi], 10) < 0.28:
                continue
            starts = [k for k, (q, _) in bar.hits.items() if k < bar.division / 3 and q > 0.42]
            if not starts:
                continue
            k = max(starts, key=lambda k: bar.hits[k][0])
            z = bisect_right(times, edge - 0.20) - 1
            duration = times[z] - bar.time(k)
            if duration < 0.65 or slots[z][0] != i:
                continue
            kind = "7" if duration > 1.10 and hot[i + 1] and not hot[i] else "5"
            rolls.append(((i, k), slots[z], kind, duration))
            blocked.update((i, tick) for tick in range(k, slots[z][1] + 1))
            # Do not snap a faint release transient into a last-moment pickup.
            # Preserve clearly timed responses, including offbeat anticipations.
            for tick in range(slots[z][1] + 1, bar.division):
                hit = bar.hits.get(tick)
                if hit is None or abs(f.times[hit[1]] - bar.time(tick)) > 0.030:
                    blocked.add((i, tick))
        rolls.sort()
    return rolls, blocked


def targets(bars, hot, target, lower):
    """Apportion a per-second budget by phrase, carrying fractional notes forward."""
    power = np.array([b.power for b in bars])
    broad = np.convolve(np.pad(power, (1, 1), mode="edge"), [0.23, 0.54, 0.23], mode="valid")
    scale = max(0.1, np.percentile(power, 85))
    weights = np.clip((0.55 * power + 0.45 * broad) / scale, 0.10, 1.25)
    weights *= np.where(hot, 1.23, 0.95)
    durations = np.array([b.length if b.hits else 0 for b in bars])
    average = np.average(weights, weights=durations)
    local = target["density"] * np.clip(weights / max(0.01, average), 0.28, 1.55)
    local = np.minimum(local, target["peak"])
    total = target["density"] * durations.sum()
    desired = local * durations
    # A requested upper chart can be sparser than the preceding course.
    # In that case preserve its strongest common hits, not every inherited hit.
    if 0 < sum(lower) <= total:
        slack = np.maximum(desired - lower, 0.0)
        desired = lower + slack * (total - sum(lower)) / max(1, slack.sum())
    return np.diff(np.rint(np.r_[0, np.cumsum(desired)])).astype(int)


def select_hits(bars, f, meter, name, level, hot, blocked, previous, target, focus):
    lower = defaultdict(set)
    for i, k in previous:
        lower[i].add(k)
    budgets = targets(bars, hot, target, np.array([len(lower[i]) for i in range(len(bars))]))
    simple = name in ("Easy", "Normal")
    chosen = []
    last_time = -10.0
    carry = 0
    fills = 0.0
    eighths = 0.0
    for i, bar in enumerate(bars):
        sub = bar.division // meter
        beat = bar.length / meter
        role = focus
        if role == "auto":
            # Make the alternate course answer the main course's lead instrument.
            role = "drums" if bool(hot[i]) != (name == "Edit") else "lead"
        prev = chosen[bar.repeat] if bar.repeat is not None else set()
        ranks = {}
        limit = int(budgets[i]) + carry
        gap = {
            "Easy": 0.32 if level >= 4 else 0.36 if level == 3 else 0.39,
            "Normal": 0.145 if level >= 5 else 0.175,
            "Hard": 0.076 if level >= 6 else 0.098,
        }.get(name, 0.062)
        for k, (q, j) in bar.hits.items():
            t = bar.time(k)
            if (i, k) in blocked or t < 0 or t >= f.duration:
                continue
            inherited = k in lower[i]
            on = k % sub == 0
            fine = sub == 4 and k % 2
            if not inherited:
                if q < (0.105 if on else 0.17) or (fine and target["sixteenth"] < 1):
                    continue
                if name == "Easy" and not on and level < 5:
                    continue
                if name == "Normal" and level < 3 and not on and q < 0.85:
                    continue
            bass, mid, high, air = f.bands[j]
            tone = 0.26 * mid + 0.18 * high if role == "lead" else 0.36 * bass + 0.19 * air
            # Offbeat accents can displace a weak beat, especially in the lead.
            rank = q + tone + 0.35 * (k in prev) + 0.15 * (k == 0)
            rank += (0.55 if simple else 0.25) * on
            if not on and not fine:
                rank += (target["eighth"] - 30) / 75
            if fine:
                rank += (target["sixteenth"] - 35) / 75
            ranks[k] = rank + (0.65 if name == "Edit" else 5) * inherited
        # Reserve short musical units before filling isolated beats. The
        # fractional budget prevents the same decoration in every measure.
        if sub == 4 and limit >= 2:
            eighths = min(1.5, eighths + target["eighth"] * limit / 150)
            if name in ("Normal", "Easy") and eighths >= 1:
                pairs = [
                    (ranks[k] + ranks[k + 2], k)
                    for k in range(0, bar.division - 2, 2)
                    if k in ranks and k + 2 in ranks and beat / 2 >= gap - 0.001
                ]
                if pairs:
                    _, k = max(pairs)
                    ranks[k] += 1.85
                    ranks[k + 2] += 1.85
                    eighths -= 1
            fills = min(2.0, fills + limit * target["sixteenth"] / 180 * (1.25 if hot[i] else 0.92))
            if fills >= 1 and limit >= 3 and target["sixteenth"] > 0 and beat / 4 >= gap - 0.001:
                triples = [
                    (ranks[k] + ranks[k + 1] + ranks[k + 2], k)
                    for k in range(0, bar.division - 2, 2)
                    if all(p in ranks for p in (k, k + 1, k + 2))
                ]
                if triples:
                    _, k = max(triples)
                    ranks[k] += 2.3
                    ranks[k + 2] += 2.3
                    ranks[k + 1] += 1.95
                    fills -= 1
        picks = set()
        for k in sorted(ranks, key=ranks.get, reverse=True):
            if len(picks) >= limit:
                break
            fine = sub == 4 and k % 2
            if k not in lower[i] and (
                bar.time(k) - last_time < gap - 0.001
                or any(abs(k - a) * beat / sub < gap - 0.001 for a in picks)
            ):
                continue
            if fine and k not in lower[i]:
                # Prefer a short fill that resolves onto an eighth, avoid
                # scattering syncopations throughout a beginner's chart.
                if name == "Hard" and not {k - 1, k + 1} <= picks:
                    continue
                if name == "Hard" and any(a % 2 for a in picks):
                    continue
                if name in ("Oni", "Edit") and not (k - 1 in ranks or k + 1 in ranks):
                    continue
                left = right = k
                while left - 1 in picks:
                    left -= 1
                while right + 1 in picks:
                    right += 1
                if right - left + 1 > max(3, round(target["run16"])):
                    continue
            picks.add(k)
        # Sparse offbeat-only music must still be playable on Easy.
        if not picks and not ranks and limit > 0 and bar.hits and name == "Easy":
            available = [
                k
                for k in bar.hits
                if (i, k) not in blocked
                and 0 <= bar.time(k) < f.duration
                and bar.time(k) - last_time >= gap
            ]
            if available:
                picks.add(max(available, key=lambda k: bar.hits[k][0]))
        if picks:
            last_time = bar.time(max(picks))
        carry = min(1, max(0, limit - len(picks))) if ranks else 0
        chosen.append(picks)
    # Prevent an extra hit just before a locked beat of the next measure.
    # Inherited hits have already met the spacing rule of the lower course.
    for i in range(1, len(bars)):
        if not chosen[i] or not chosen[i - 1]:
            continue
        left, right = max(chosen[i - 1]), min(chosen[i])
        if bars[i].time(right) - bars[i - 1].time(left) < gap - 0.001:
            if left not in lower[i - 1]:
                chosen[i - 1].remove(left)
            elif right not in lower[i]:
                chosen[i].remove(right)
    return chosen


def color_hits(bars, f, meter, chosen, name, target, previous, hot, rolls, contour=None):
    events = {}
    hits = [(i, k) for i, keys in enumerate(chosen) for k in sorted(keys)]
    times = [bars[i].time(k) for i, k in hits]
    boundaries = [bars[i].time(k) for r in rolls for i, k in r[:2]]
    accents = []
    last = []
    simple = name in ("Easy", "Normal")

    def timbre(i, k):
        b = bars[i]
        if k not in b.hits:
            return 0.0
        bass, mid, high, air = f.bands[b.hits[k][1]]
        if f.parts is not None and name in ("Oni", "Edit"):
            v, kick, snare, low, lead, fx = stems.at(f, b.time(k))
            if name == "Edit":
                return (
                    0.55 * snare
                    + 0.4 * fx
                    + 0.23 * lead
                    - 0.65 * kick
                    - 0.42 * low
                    + 0.2 * (high - bass)
                )
            return 0.56 * snare + 0.36 * fx + 0.22 * v - 0.5 * kick - 0.36 * low + 0.25 * (air - bass)
        if name == "Edit":
            # Listen to the lead register instead of repeating the drum timbre.
            return 0.74 * high + 0.31 * mid - 0.22 * air - 0.58 * bass - 0.18 * (k == 0)
        return (
            0.56 * high
            + 0.67 * air
            - bass
            - 0.22 * mid
            + 0.17 * (k * meter / b.division in (1, 3))
            - 0.16 * (k == 0 and bass > 0.35)
        )

    # Use within-song contrast to avoid turning a bright master into all rims.
    # Keep the prior weak when all attacks have the same timbre.
    advanced = name in ("Oni", "Edit") and "style" in target
    bias = [phrasing.pulse_bias(bars[i], k, meter, f) if advanced else 0.0 for i, k in hits]
    values = [
        timbre(i, k) + shift + (contour or {}).get((i, k), 0.0) for (i, k), shift in zip(hits, bias)
    ]
    learned = target.get("learned")
    if learned is not None:
        for n, (i, k) in enumerate(hits):
            if bars[i].division == 16:
                values[n] += 0.58 * (0.5 - learned["don"][i, k])
    if not values:
        return events
    threshold = np.percentile(values, 100 - target["rim"])
    if np.std(values) < 0.08:
        threshold = max(threshold, 0.12)
    for pos, key in enumerate(hits):
        i, k = key
        b = bars[i]
        t = times[pos]
        before = t - times[pos - 1] if pos else 10.0
        after = times[pos + 1] - t if pos + 1 < len(times) else 10.0
        q, _ = b.hits.get(k, (0.06, None))
        brightness = values[pos]
        color = "2" if brightness > threshold else "1"
        if key in previous and abs(brightness - threshold) < (0.07 if name == "Edit" else 0.025):
            color = previous[key]
        anchor = advanced and (bias[pos] < -0.5 or bias[pos] >= 0.25)
        if anchor:
            color = "1" if bias[pos] < 0 else "2"
        elif (b.repeat, k) in events:
            color = "1" if events[b.repeat, k] in "13" else "2"
        # Within a 16th group, limit same-hand travel at faster tempos.
        rapid = before <= b.length / meter * 0.27
        if rapid and last and not anchor:
            if target["mixed"] < 8:
                color = last[-1]
            elif len(last) > 1 and t - times[pos - 2] < 0.24 and color != last[-2] and q < 0.68:
                color = last[-2]
        if (
            not simple
            and not anchor
            and last
            and abs(before - b.length / meter * 0.5) < 0.001
            and color == last[-1]
            and abs(brightness - threshold) < 0.16
        ):
            color = "1" if color == "2" else "2"
        if simple and last and before < 0.24:
            color = last[-1]
        events[key] = color
        last.append(color)
        # Strong responses and arrivals after a rest need not fall on beat one.
        room = (
            0.31 if simple else max(0.128 if name in ("Oni", "Edit") else 0.145, b.length / meter * 0.46)
        )
        if min(before, after) >= room and q >= 0.42 and all(abs(x - t) >= room for x in boundaries):
            lift = k == 0 and i > 0 and hot[i] and not hot[i - 1]
            accents.append((q + 0.32 * lift + 0.17 * min(2, before) + 0.13 * min(2, after), pos))
    # Only accent musically supported hits. Do not impose a big-note quota.
    if name in ("Oni", "Edit"):
        phrasing.accents(events, hits, times, accents, bars, meter, target)
        return events
    big = []
    for score, pos in sorted(accents, reverse=True):
        if score < 0.92 or len(big) >= round(len(hits) * target["big"] / 100):
            break
        if any(abs(times[pos] - other) < (1.4 if simple else 1.95) for other in big):
            continue
        big.append(times[pos])
        key = hits[pos]
        events[key] = str(int(events[key]) + 2)
    return events


def check_accent_spacing(bars, rows, name):
    """Recheck after joining phrases and quantizing triplets, across bar lines.

    Keep the exact sound and time but drop the two-hand gesture when crowded.
    """
    hits = [
        (b.time(k), i, k, c)
        for i, (b, row) in enumerate(zip(bars, rows))
        for k, c in enumerate(row)
        if c != "0"
    ]
    room = {"Easy": 0.31, "Normal": 0.31, "Hard": 0.145}.get(name, 0.128)
    changes = []
    for j, (t, i, k, c) in enumerate(hits):
        if c not in "34":
            continue
        if (j and t - hits[j - 1][0] < room - 0.0001) or (
            j + 1 < len(hits) and hits[j + 1][0] - t < room - 0.0001
        ):
            rows[i] = rows[i][:k] + str(int(c) - 2) + rows[i][k + 1 :]
            changes.append([i + 1, k])
    return changes


def arrange_all(
    f,
    bars,
    meter,
    ranges,
    levels,
    bpm,
    courses,
    focus,
    style="auto",
    report=None,
    edit_style="auto",
    similarities=None,
    *,
    mix=None,
    weights=None,
    genre="auto",
    corrections=None,
    player=None,
    candidates=6,
    library=None,
    feedback=None,
    replan=True,
    final_context=None,
    planned_calls=None,
):
    hot = np.array([any(a <= i < b for a, b in ranges) for i in range(len(bars))])
    sustains, occupied = find_rolls(f, bars, hot)
    edges = refine.quiet_edges(f, bars)
    uncertain = refine.uncertain_attacks(f, bars)
    hooks = refine.hook_groups(f, bars, ranges, meter)
    if similarities is None:
        similarities = motifs.similarity(f, bars, meter)
    returns = motifs.returns(bars, similarities)
    blocks = phrases.plan(bars, hot, similarities) if meter == 4 else []
    refrains = vocal.returns(f, bars)
    locks = {}
    priors = {}
    chosen_roles = {}
    proposal_evidence = listening.Evidence(f, bars)
    themes = {}
    result = {}
    previous = {}
    links = phrasing.phrase_links(bars)
    links = motifs.local_links(bars, links, returns, similarities)
    spans = sections.phrases(bars, hot, links)
    arc = sections.arc(bars, spans, hot)
    plan, parts = direction.describe(bars, f, meter, spans, style)
    structure = director.structure(bars, spans, hot, arc, parts, similarities, f)
    plan["genre_source"] = "auto" if genre == "auto" else "specified"
    genre = direction.treatment(genre, plan, parts, f.duration)
    plan["genre"] = genre
    style = plan["style"]
    mode = direction.edit_mode(plan, edit_style)
    front_roles = []
    if "Edit" in courses:
        plan["edit_style"] = mode
    if report is not None:
        report.update(plan)
        report["blocks"] = blocks
        report["learned_preferences"] = weights is not None and meter == 4
        report["quiet_edges"] = [[i + 1, k] for i, k in sorted(edges)]
        report["uncertain_attacks"] = [[i + 1, k] for i, k in sorted(uncertain)]
        report["hook_groups"] = [[i + 1 for i in group] for group in hooks]
        report["grid_references"] = [
            [i + 1, b.grid_reference + 1] for i, b in enumerate(bars) if b.grid_reference is not None
        ]
        report["returns"] = [dict(first=i + 1, source=j + 1, length=n) for i, j, n in returns]
        report["vocal_returns"] = [[i + 1, j + 1] for i, j in refrains.items()]
        report["phrases"] = [
            dict(first=a + 1, last=b, roles={}, **shape, **form)
            for (a, b), shape, form in zip(spans, arc, structure)
        ]
    for name in courses:
        level = levels[name]
        target = profile(name, level, bpm)
        advanced = name in ("Oni", "Edit") and level >= 6
        front = previous if name == "Edit" else {}
        rolls, blocked, responses = (
            refine.parts_under_roll(f, bars, sustains, occupied, name == "Edit")
            if advanced
            else (sustains, occupied, [])
        )
        excluded = blocked | edges
        if advanced:
            excluded.update(uncertain)
        if advanced and f.separation == "demucs":
            showcase = name == "Edit" and mode == "showcase"
            rolls, excluded, extra = expression.held_notes(
                f, bars, rolls, excluded, hot, name == "Edit", showcase
            )
            responses = responses + extra
            rolls = refine.ornaments(rolls, bars, f, hot, meter, showcase)
        joins = []
        pauses = []
        rest_review = {}
        answers = []
        restored = []
        ranking = {}
        corrections_used = []
        stats_removed = []
        echoes = []
        pitch_cues = {}
        theme = None
        eased = []
        themes[name] = set()
        landings = []
        locks[name] = set()
        room = {"Easy": 0.32, "Normal": 0.20, "Hard": 0.13}.get(name, 0.135)
        # Leave enough time to move to/from a sustained note, including across bar lines.
        for (first, a), (last, z), _, _ in rolls:
            begin, end = bars[first].time(a), bars[last].time(z)
            for j in range(max(0, first - 1), min(len(bars), last + 2)):
                excluded.update(
                    (j, k)
                    for k in range(bars[j].division)
                    if begin - room < bars[j].time(k) < end + room
                )
        if advanced:
            phrasing.tune(target, name, level, bpm)
            direction.shape(target, style)
            target["learned"] = preference.evaluate(
                mix or f, bars, level, name == "Edit", hot, meter, weights
            )
            roles = direction.roles_for(parts, spans, name, style, focus, f, plan["secondary"])
            direction.apply_genre(genre, target, roles, parts, spans, name == "Edit", focus, f)
            director.section_roles(roles, parts, spans, structure, focus)
            if name == "Oni":
                front_roles = roles
            else:
                previous = direction.edit_plan(
                    mode, target, previous, roles, front_roles, parts, spans, bars, meter, focus
                )
                if mode in ("alternate", "technical", "reinterpret"):
                    target["supporting_part"] = front_roles
                    target["front"] = front.keys()
            endurance = mode == "endurance" if name == "Edit" else style == "drive"
            pitch_cues = phrasing.contour(f, bars, roles, meter)
            course_links = links.copy()
            for i, j in refrains.items():
                if roles[i] == roles[j] == "vocal" and links.get(i, (None, 0))[1] < 0.94:
                    course_links[i] = (j, 0.90)
            if report is not None:
                for segment in report["phrases"]:
                    segment["roles"][name] = roles[segment["first"] - 1]
            lower = np.zeros(len(bars))
            for i, _ in previous:
                lower[i] += 1
            budgets = targets(bars, hot, target, lower)
            budgets = sections.dynamics(bars, spans, hot, budgets, lower)
            budgets = sections.shape_arc(bars, spans, arc, budgets, lower)
            proposals = []
            alternatives = []
            personal = coach.bias(player, name)
            guide = library.for_course(name, level, bpm, meter, genre) if library else None
            if guide:
                priors[name] = guide
                guide.mark((feedback or {}).get(name, {}))
                guide.tune(target, rolls, bars)
                if guide.population_weight and replan:
                    target["proof"] = proposal_evidence
                course_links = guide.echoes(course_links, bars, similarities, roles, hot)
                if guide.population_weight and replan:
                    course_links = phrases.connect(course_links, blocks, bars, roles, similarities)
                    budgets, eased = phrases.breath(bars, blocks, hot, budgets, lower, roles, endurance)
            target["player_detail"] = nuance.settings(player, name)
            target["duels"] = duels.settings(player, name)
            target["player_hot"] = hot
            if target["player_detail"]:
                target["big"] *= 1 + 0.2 * target["player_detail"]["quantity"]
            for direction_name in selection.NAMES[:candidates]:
                variant, alt, config = director.candidate(direction_name, roles, target, focus, f)
                if guide and direction_name == "sung" and focus == "auto" and f.separation == "demucs":
                    alt = [
                        roles[i] if parts[i, 0] < 0.045 and role == "vocal" else role
                        for i, role in enumerate(alt)
                    ]
                alternatives.append(alt)
                config["cues"] = director.cues(f, bars, meter, alt, style)
                selected = phrasing.choose(
                    bars,
                    f,
                    meter,
                    name,
                    level,
                    hot,
                    excluded,
                    previous,
                    config,
                    alt,
                    budgets,
                    course_links,
                    variant,
                )
                sections.breathe(selected, bars, meter, spans, previous, level, endurance)
                voiced = color_hits(
                    bars, f, meter, selected, name, config, previous, hot, rolls, pitch_cues
                )
                phrasing.voice(
                    voiced,
                    bars,
                    meter,
                    name,
                    level,
                    previous,
                    course_links,
                    variant,
                    guide,
                    hot,
                    direction_name,
                )
                # Keep the accent at a phrase opening after shaping a run. Leave
                # uninterrupted sixteenths crossing the bar line to the voicer.
                for i, bar in enumerate(bars):
                    if (i, 0) not in voiced or (i and (i - 1, bars[i - 1].division - 1) in voiced):
                        continue
                    bias = phrasing.pulse_bias(bar, 0, meter, f)
                    if bias < -0.5 or bias >= 0.25:
                        voiced[i, 0] = str((1 if bias < 0 else 2) + 2 * (voiced[i, 0] in "34"))
                proposals.append(voiced)
            if planned_calls is not None and guide and guide.population_weight:
                target["plan_seams"] = True
                protected = set(guide.approved) | {j for group in hooks for a in group for j in (a, a + 1)}
                choices = planning.palette(proposals)
                pool = [
                    planning.compose(
                        seed, choices, bars, alt, previous, proposal_evidence, course_links,
                        blocks, protected, spans, similarities, planned_calls[name],
                    )
                    for seed, alt in zip(proposals, alternatives)
                ]
                proposals = [draft for draft, _ in pool]
                ranking["planning"] = {key: info for key, (_, info) in zip(selection.NAMES, pool)}
            log = []
            events = selection.select(
                proposals,
                bars,
                f,
                meter,
                roles,
                previous,
                target,
                budgets,
                course_links,
                spans,
                level,
                log,
                alternatives,
                personal,
                ranking,
            )
            roles = list(roles)
            for (a, z), entry in zip(spans, log):
                roles[a:z] = alternatives[selection.NAMES.index(entry["choice"])][a:z]
            if name == "Oni":
                front_roles = roles
            chosen_roles[name] = roles
            if focus == "auto":
                landings = refine.landings(f, bars, events, excluded, level, meter)
                # An inherited lower-course roll may have hidden the initial attack.
                for response in responses:
                    if response["action"] != "rhythm":
                        continue
                    idx, slot = response["bar"] - 1, response["slot"]
                    key = idx, slot
                    if key in excluded or key in events or bars[idx].hits.get(slot, (0,))[0] < 0.70:
                        continue
                    if not 0 <= bars[idx].time(slot) < f.duration:
                        continue
                    events[key] = "1" if phrasing.pulse_bias(bars[idx], slot, meter, f) <= 0 else "2"
                    landings.append([idx + 1, slot])
                locks[name] = refine.align_hooks(f, bars, hooks, events, excluded, meter, level)
            echoes = motifs.reuse(
                events, bars, f, meter, returns, similarities, excluded, previous, level, locks[name]
            )
            # A repeated one-bar call can be missed when its reply has changed.
            # Only try this when the course has very few recognizable returns.
            learned = target["learned"]
            if learned is not None:
                sparse = motifs.single_returns(events, bars, learned, echoes)
                echoes.extend(
                    motifs.reuse(
                        events,
                        bars,
                        f,
                        meter,
                        sparse,
                        similarities,
                        excluded,
                        previous,
                        level,
                        locks[name],
                    )
                )
            restore_block = excluded | {(i, k) for i in locks[name] for k in range(8)}
            restored = refine.restore_attacks(
                events, bars, f, roles, restore_block, target, meter, level
            )
            joins = expression.pickups(events, bars, meter, excluded, f, roles, level)
            if name == "Edit" and focus == "auto":
                answers = expression.alternate(
                    events, front, roles, front_roles, bars, f, meter, excluded, locks[name], mode
                )
            corrections_used = director.refine_edges(
                events,
                bars,
                f,
                meter,
                excluded,
                hot,
                locks[name],
                level,
                name == "Edit",
                corrections,
                mix,
            )
            stats_removed = refine.relieve_bridges(events, bars, meter, level, previous, locks[name])
            # Repeated rhythms may reconnect formerly separate streams.
            combined = [set() for _ in bars]
            for i, k in events:
                combined[i].add(k)
            sections.breathe(combined, bars, meter, spans, previous, level, endurance)
            events = {key: c for key, c in events.items() if key[1] in combined[key[0]] or c in "34"}
            before_pauses = set(events)
            pauses, rest_review = expression.review_breaks(
                events, bars, roles, f, level, rolls, spans, endurance, previous, locks[name], meter
            )
            if guide:
                guide.finish(
                    events,
                    bars,
                    f,
                    meter,
                    previous,
                    level,
                    locks[name] | set(guide.approved),
                    hot,
                    endurance,
                )
            theme, themes[name] = motifs.develop(events, bars, meter, hot, locks[name])
            if guide:
                protected = locks[name] | {i for i, _ in themes[name]} | set(guide.approved)
                echoes.extend(
                    guide.reprise(events, bars, meter, course_links, excluded, previous, protected)
                )
                regions.preserve(events, bars, guide, rolls, themes[name], f.duration)
            # The later ternary pass must not refill the end of a phrase just rested.
            themes[name].update(before_pauses - events.keys())
            if report is not None:
                for segment, details in zip(report["phrases"], log):
                    segment["roles"][name] = roles[segment["first"] - 1]
                    segment.setdefault("selection", {})[name] = details
        else:
            selected = select_hits(bars, f, meter, name, level, hot, excluded, previous, target, focus)
            events = color_hits(bars, f, meter, selected, name, target, previous, hot, rolls)
        stats = dict(
            level=level,
            target=target,
            arrangements=ranking,
            knowledge=priors[name].report if name in priors else None,
            corrections=corrections_used,
            shared_accents=len(previous) if name == "Edit" else None,
            sustains=rolls,
            roll_changes=responses,
            recovery=pauses,
            phrase_breaths=eased,
            rest_review=rest_review,
            part_answers=answers,
            pickups=[i for i in joins if (i - 1, bars[i - 1].division - 1) in events],
            reprises=echoes,
            theme=theme,
            reduced_streams=stats_removed,
            pitch_cues=len(pitch_cues),
            landing_bars=landings,
            restored_bars=restored,
            hook_bars=[i + 1 for i in sorted(locks[name])],
        )
        rows = [["0"] * b.division for b in bars]
        for (i, k), color in events.items():
            rows[i][k] = color
        balloons = []
        for (i, k), (j, z), kind, duration in rolls:
            if kind == "7":
                if name in ("Easy", "Normal"):
                    kind = "5"
                else:
                    rate = 4 if name == "Hard" else 6
                    if advanced:
                        rate = 4.5 + 0.35 * (level - 6)
                        duration -= 0.075
                    balloons.append(max(3, int(duration * rate)))
            rows[i][k] = kind
            rows[j][z] = "8"
        result[name] = (["".join(row) for row in rows], balloons, stats)
        previous = {key: "1" if c in "13" else "2" for key, c in events.items()}
    divisions = [bar.division for bar in bars]
    changes = phrasing.tuplets(f, bars, meter, result, locks, themes, priors)
    proof = listening.Evidence(f, bars)
    previous = {}
    for name, (rows, balloons, stats) in result.items():
        stats["softened_accents"] = check_accent_spacing(bars, rows, name)
        guide = priors.get(name)
        protected = locks[name] | (set(guide.approved) if guide else set())
        marked = {(i, k * bars[i].division // divisions[i]) for i, k in themes[name]}
        voices = chosen_roles.get(name, ["mix"] * len(bars))
        stats["timing_edits"] = []
        if name in ("Oni", "Edit") and stats["level"] >= 6:
            if guide and guide.population_weight:
                stats["timing_edits"] = proof.adjust(
                    rows,
                    hot,
                    protected,
                    marked,
                    previous,
                    mode == "endurance" if name == "Edit" else style == "drive",
                    {z - 1 for a, z in spans}
                    | {part["last"] - 1 for part in blocks if part["kind"] != "return"},
                )
            stats["movement"] = refine.movement(
                rows, bars, stats["level"], locks[name], True, f, marked, meter
            )
            stats["link_review"] = director.retry_links(
                rows, bars, meter, locks[name], marked, stats["level"]
            )
            if guide and guide.population_weight:
                phrase_color.resolve(
                    rows,
                    bars,
                    f,
                    guide,
                    name,
                    chosen_roles[name],
                    hot,
                    similarities,
                    locks[name],
                    marked,
                    returns,
                    accents=stats["movement"]["contrast_accents"],
                )
        proof.annotate(rows, voices, protected, marked, stats)
        rolls = stats.pop("sustains")
        events = {(i, k): c for i, row in enumerate(rows) for k, c in enumerate(row) if c in "1234"}
        for field in ("landing_bars", "restored_bars"):
            stats[field] = sorted(
                {
                    i
                    for i, k in stats[field]
                    if (i - 1, k * bars[i - 1].division // divisions[i - 1]) in events
                }
            )
        target = stats.pop("target")
        measure(name, stats, events, previous, meter, bars, bpm, target, rolls)
        if final_context is not None and guide and guide.population_weight:
            final_context[name] = FinalCourse(proof, voices, protected, marked, target, rolls)
        stats["local_tuplets"] = [
            [i + 1, beat + 1] for i, beat, course, _, _ in changes if name == course
        ]
        stats["balloons"] = len(balloons)
        previous = events
    return result


@dataclass
class FinalCourse:
    proof: listening.Evidence
    voices: list
    protected: set
    marked: set
    target: dict
    rolls: list


def measure(name, stats, events, previous, meter, bars, bpm, target, rolls):
    """Compute all final metrics on the same grid, including any recovered attacks."""
    stats.update(statistics(events, previous, meter, bars, stats["level"], target, rolls))
    stats.update(phrasing.diagnostics(events, bars, meter))
    stats["difficulty_estimate"] = estimate(name, stats, bpm)
    if name in ("Oni", "Edit"):
        stats["sticking"] = hands.compare(events, bars, meter)
        stats["downbeat_don_pct"] = refine.downbeat_share(events)
        stats["without_rest"] = expression.real_time(events, bars, rolls)
        stats["workload"] = workload(events, bars, meter, stats)
        stats["vocabulary"] = vocabulary(events, bars, meter)
        stats["connections"] = director.transitions(events, bars, meter)
        stats["visual"] = director.visual(events, bars, meter)
        if name == "Edit":
            stats["oni_only"] = len(previous.keys() - events.keys())
            stats["edit_only"] = len(events.keys() - previous.keys())
    stats["continuous"] = sections.continuous(events, bars, meter)
    stats["paired_long_pct"] = phrasing.paired_long_pct(events, bars, meter)
    stats["bridges"] = sum(k not in bars[i].hits for i, k in events)
