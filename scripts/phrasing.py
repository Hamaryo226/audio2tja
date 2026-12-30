"""Phrase-aware rhythm and voicing for Oni and Edit. No stored song charts."""

from collections import Counter, defaultdict, deque
from itertools import product
from functools import lru_cache

import motifs
import knowledge
import nuance
import numpy as np
import stems
import vocal
from analysis import FPS, PITCH_FPS


def contour(f, bars, roles, meter):
    """Only a short, locally stable pitch interval may hint at the next surface."""
    cues = {}
    if f.pitch is None:
        return cues
    last = None
    for i, b in enumerate(bars):
        if roles[i] not in ("vocal", "lead"):
            last = None
            continue
        for k, (q, j) in sorted(b.hits.items()):
            t = b.time(k)
            if t < 0 or q < 0.20:
                continue
            if f.parts is not None and stems.salience(stems.at(f, t), roles[i]) < 0.23:
                continue
            start = round(t * PITCH_FPS) + 1
            end = start + max(2, min(5, round(b.length / b.division * PITCH_FPS) - 1))
            frames = f.pitch[start:end]
            valid = frames[np.isfinite(frames)]
            if len(valid) < 2 or np.ptp(valid) > 1.6:
                continue
            pitch = float(np.median(valid))
            if last and last[2] == roles[i] and t - last[0] <= 1.5 * b.length / meter:
                delta = pitch - last[1]
                if 1.35 < abs(delta) < 10 and k % (b.division // meter):
                    cues[i, k] = float(np.clip(delta * 0.05, -0.27, 0.27))
            last = (t, pitch, roles[i])
    return cues


def pulse_bias(bar, k, meter, f):
    """Signed preference for a rim. The kick and a metrical landing reinforce each other."""
    if k not in bar.hits:
        return 0.0
    q, j = bar.hits[k]
    low, _, high, air = f.bands[j]
    if f.parts is not None:
        _, kick, snare, bass, _, fx = stems.at(f, bar.time(k))
        low = max(kick, 0.65 * bass, 0.30 * low)
        high = max(snare, 0.6 * fx)
    else:
        high = max(high, 0.55 * air)
    step = bar.division // meter
    if k % step:
        # A syncopated kick may outweigh a much weaker downbeat.
        return 0.10 - 0.36 * max(0.0, low - high)
    if high > 0.65 and low < 0.48 * high:
        return 0.26
    weight = 0.46 if k == 0 else 0.14 if (k // step) % 2 == 0 else 0.0
    return -weight * min(1.0, q + low + 0.12) - 0.16 * min(low, 1.2)


def phrase_links(bars):
    """Match relative onset strengths and adjacent bars, not a song identifier."""
    vectors = np.zeros((len(bars), 48))
    for i, bar in enumerate(bars):
        for k, (q, _) in bar.hits.items():
            vectors[i, round(k * 48 / bar.division)] = q**0.7
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    links = {}
    for i in range(1, len(bars)):
        if len(bars[i].hits) < 3:
            continue
        # Short local echoes and longer returns both matter. Require substantially
        # the same rhythm in the current bar, even when its neighbors match.
        best = 0.0
        for j in range(max(0, i - 96), i):
            if bars[j].division != bars[i].division:
                continue
            similarity = vectors[i] @ vectors[j]
            if similarity < 0.72:
                continue
            left = vectors[i - 1] @ vectors[j - 1] if j else similarity
            right = vectors[i + 1] @ vectors[j + 1] if i + 1 < len(bars) else similarity
            score = 0.73 * similarity + 0.135 * (left + right) + 0.025 * ((i - j) % 2 == 0)
            if score > max(best, 0.779):
                best = score
                links[i] = (j, min(1.0, float(similarity)))
    return links


def tune(target, name, level, bpm):
    # Shrink the small favorites sample towards the broad course profile.
    # Speed is a challenge in its own right, especially above BPM 200.
    if level >= 7:
        prior = {7: 4.70, 8: 5.21, 9: 6.29, 10: 7.89}[level]
        target["density"] = 0.58 * target["density"] + 0.42 * prior
        target["density"] *= np.interp(bpm, [130, 165, 225], [0.96, 1.0, 1.075])
        target["peak"] = max(target["peak"], target["density"] * 1.42)
    if name == "Edit":
        target["density"] *= 1.045
    return target


def _evidence(bar, f, meter, excluded, i, role, level):
    """Admit a quiet subdivision only as a bridge in an audible, pulsed passage."""
    sub = bar.division // meter
    weights = {}
    for k in range(bar.division):
        t = bar.time(k)
        if (i, k) in excluded or not 0 <= t < f.duration:
            continue
        if k in bar.hits:
            q, j = bar.hits[k]
            bass, mid, lead, air = f.bands[j]
            tone = 0.30 * bass + 0.18 * air if role == "drums" else 0.29 * mid + 0.21 * lead
            if f.parts is not None:
                parts = stems.at(f, t)
                tone = 0.22 * tone + 1.35 * stems.salience(parts, role)
                if max(parts) < 0.18:
                    q *= 0.72
            if q >= 0.11:
                if role == "vocal" and f.vocals:
                    attack, hold, breath = vocal.at(f, t)
                    if (hold or breath) and q < 0.58 and k % sub:
                        q *= 0.40
                        tone *= 0.5
                    tone += attack * 0.98
                weights[k] = min(1.6, q + 0.5 * tone)
                continue
        if sub != 4 or len(bar.hits) < 4:
            continue
        # No filling the tail of a fade, silent break or the outer edges of a phrase.
        nearby = [a for a, (q, _) in bar.hits.items() if abs(a - k) <= 3 and q >= 0.22]
        if not nearby or min(nearby) >= k or max(nearby) <= k:
            continue
        v = f.energy[max(0, round(t * FPS) - 4) : round(t * FPS) + 5]
        if len(v) and np.median(v) > 0.26 and (k % 2 == 0 or level >= 8):
            if role == "vocal" and any(vocal.at(f, t)[1:]):
                continue
            if f.parts is not None:
                part = stems.at(f, t)
                if max(part) < 0.075 or (
                    k not in bar.hits and max(part) < 0.20 and stems.salience(part, role) < 0.13
                ):
                    continue
            weights[k] = 0.07
    return weights


@lru_cache(None)
def _shapes(sub):
    # Enumerate every subset of the beat. Values below are preferences, never
    # ready-made measures. In particular, a pair can resolve on the next beat.
    options = []
    for mask in range(1 << sub):
        xs = tuple(k for k in range(sub) if mask & (1 << k))
        value = 0.0
        if sub == 4:
            if xs and xs[0] % 2:
                value -= 0.31
            if xs == (0, 2, 3):
                value += 0.19
            if xs in ((0, 2), (0,), ()):
                value += 0.20
            if xs in ((1,), (3,), (0, 1), (1, 3)):
                value -= 0.16
        options.append((xs, value))
    return options


def _rhythm(
    bar,
    meter,
    weights,
    anchors,
    echo,
    goal,
    target,
    level,
    outgoing,
    incoming,
    edit,
    variant=0,
    recent=(),
):
    """Dynamic programming over beats. A state keeps count and unfinished run length."""
    sub = bar.division // meter
    max_run = max(3, round(target["run16"]))
    # A narrow range of totals allows repeated motifs to survive rounding.
    cap = min(bar.division, goal + 1)
    if not weights or goal <= 0:
        return set()
    dp = {(0, incoming): (0.0, ())}
    # A cut after the second attack matters more than the parity on paper.
    technical = target.get("style") in ("technical", "swing") or target.get("edit_mode") == "technical"
    crowd = max(0.0, (recent.count(3) - 0.55 * len(recent)) / max(3, len(recent)))
    guide = target.get("prior")
    influence = 1.28 if target.get("imitation") else (0.65 if variant == 1 else 1.0)
    for beat in range(meter):
        opts = []
        pulse = beat * sub
        # A clearly articulated sixteenth next to a weak subdivision often
        # sounds better as a pair with air on one side, rather than a triple.
        duplets = set()
        if sub == 4 and level >= 8:
            for x in (1, 3):
                q = weights.get(pulse + x, 0)
                left = weights.get(pulse + x - 1, 0)
                r = (
                    weights.get(pulse + x + 1, 0)
                    if pulse + x + 1 < bar.division
                    else float(outgoing) * 0.68
                )
                if q > 0.44 and min(left, r) < q * 0.85 and max(left, r) > 0.28:
                    duplets.add((x, x + 1 if r > left else x - 1))
        for mask, bonus in _shapes(sub):
            slots = tuple(beat * sub + x for x in mask)
            if any(k not in weights for k in slots):
                continue
            if sub == 4 and level <= 7 and len(mask) > 3:
                continue
            value = bonus
            if guide:
                value += influence * guide.beat_options(
                    sub, mask, bar, beat, target.get("in_hot", False)
                )
            if sub == 4:
                genre = target.get("genre")
                if genre in ("jazz", "vocaloid") and len(slots) == 2 and slots[1] - slots[0] == 1:
                    value += 0.19
                if genre in ("edm", "traditional") and 0 in mask:
                    value += 0.18
                if genre == "rock" and beat == meter - 1 and len(slots) >= 3:
                    value += 0.2
                if genre == "hardcore" and len(slots) >= 3:
                    value += 0.10
            for x, mate in duplets:
                if x in mask and (mate in mask or mate == 4) and 2 * x - mate not in mask:
                    value += 1.02 if technical or variant == 1 else 0.72
                    if technical and weights.get(pulse + 2 * x - mate, 0) < 0.16:
                        value += 0.28
            for k in slots:
                v = weights[k]
                value += v - 0.64
                if k in anchors:
                    value += (0.43 if variant == 1 else 0.75) if edit else 1.65
                    if target.get("edit_mode") == "reinforce":
                        value += 0.70
                if k in echo:
                    value += 0.46
                if k % sub == 0:
                    value += (0.18, 0.02, 0.34)[variant]
                elif target.get("edit_mode") == "reinterpret" and v > 0.25:
                    value += 0.45 if k % sub == sub - 1 else 0.27
                elif sub == 4 and k % 2:
                    value += (target["sixteenth"] - 35) / 95 - 0.18
                    value += (0, 0.12, -0.21)[variant]
                if v < 0.11:
                    value -= (0.12, 0.06, 0.72)[variant]
            opts.append((mask, slots, value))
        nxt = {}
        for (n, run), (score, path) in dp.items():
            for mask, slots, value in opts:
                size = n + len(slots)
                if size > cap:
                    continue
                rank = score + value
                if guide and beat % 2 == 1:
                    pair = tuple(k - pulse + sub for k in path if k >= pulse - sub) + tuple(
                        k + sub for k in mask
                    )
                    rank += 0.29 * influence * guide.confidence * guide.rhythm.get((sub, 2, pair), 0.0)
                length = run
                if sub == 4:
                    for k in range(4):
                        if k in mask:
                            length += 1
                            if length > max_run:
                                rank -= 0.95
                        else:
                            if length >= 2:
                                # Leave duplets available when attacks really are paired.
                                rank += (
                                    0.15 if length % 2 else (0.11 if length == 2 or technical else -0.12)
                                )
                                if length == 3 and k == 1:
                                    rank += 0.21
                                if level >= 8:
                                    if length == 3:
                                        rank -= crowd * (0.95 if technical else 0.70)
                                    elif 2 <= length <= 5 and length <= max_run:
                                        rank += 0.50 * crowd
                                    if (
                                        length in (2, 4)
                                        and technical
                                        and weights.get(pulse + k, 0) < 0.36
                                    ):
                                        rank += 0.22
                                if k % 2 == 0:
                                    rank -= 0.08
                            length = 0
                    if beat == meter - 1 and length and not outgoing:
                        rank -= 0.28 if length % 2 == 0 else 0
                key = (size, length)
                if key not in nxt or rank > nxt[key][0]:
                    nxt[key] = (rank, path + slots)
        dp = nxt
    _, picked = max((score - 1.42 * abs(n - goal), path) for (n, _), (score, path) in dp.items())
    return set(picked)


def choose(
    bars, f, meter, name, level, hot, excluded, previous, target, focus, budgets, links, variant=0
):
    lower = defaultdict(set)
    for i, k in previous:
        lower[i].add(k)
    edit = name == "Edit"
    chosen = []
    remaining = 0
    run = 0
    recent = deque(maxlen=14)
    for i, b in enumerate(bars):
        role = (
            focus[i]
            if not isinstance(focus, str)
            else (focus if focus != "auto" else "drums" if bool(hot[i]) != edit else "lead")
        )
        weights = _evidence(b, f, meter, excluded, i, role, level)
        if target.get("prior"):
            target["in_hot"] = bool(hot[i])
        extra = target.get("cues", {})
        for k in weights:
            if k in b.hits:
                weights[k] += extra.get((i, k), 0) + target.get("roll_answers", {}).get((i, k), 0)
        learned = target.get("learned")
        if learned is not None and b.division == 16:
            for k in weights:
                if k in b.hits:
                    weights[k] = max(
                        0.08,
                        weights[k]
                        + (1.25 if target.get("imitation") else 0.50) * (learned["play"][i, k] - 0.5)
                        + 0.33 * (learned["burst"][i, k] - 0.20),
                    )
        if edit and target.get("front") and f.parts is not None:
            # Trade one attack for a competing part only if audible.
            other = target["supporting_part"]
            for k in list(weights):
                if k in lower[i]:
                    continue
                part = stems.at(f, b.time(k))
                own = stems.salience(part, role)
                main = stems.salience(part, other[i]) if other else 0.0
                if (i, k) in target["front"] and main > own + 0.28 and own < 0.42:
                    weights[k] *= 0.35
                elif (i, k) not in target["front"] and own > 0.45:
                    weights[k] += 0.48 * own
        for k in lower[i]:
            if (i, k) not in excluded:
                weights.setdefault(k, 0.11)
        guide = target.get("prior")
        if guide and b.division == meter * 4:
            concern = guide.issues.get(i)
            for k in list(weights):
                if k not in b.hits and k not in lower[i]:
                    weights[k] -= 0.15 if concern is None else 0.35
            # Keep a real second attack. Do not fill out an exposed pickup with its tail.
            if concern == "sync":
                for k in list(weights):
                    if k % 4 == 0 or vocal.at(f, b.time(k))[0] > 0.55:
                        continue
                    q, _ = b.hits.get(k, (0, None))
                    if q < 0.16 or (q < 0.46 and k == 1 and b.hits.get(0, (0,))[0] > 0.85):
                        del weights[k]
        if guide and guide.issues.get(i) == "sync" and b.division == meter * 3:
            for k in list(weights):
                if k % 3 == 0 or k in lower[i] or vocal.at(f, b.time(k))[0] > 0.60:
                    continue
                q, j = b.hits.get(k, (0, None))
                if q < 0.32 and (j is None or abs(f.times[j] - b.time(k)) > 0.022):
                    del weights[k]
        j, sim = links.get(i, (None, 0))
        if learned is not None and j is not None and j == learned["sources"][i]:
            sim += 0.24 * (learned["repeat"][i] - 0.22)
        echo = chosen[j] if j is not None else set()
        if echo and sim < 0.96 and chosen[-12:].count(echo) >= 2:
            echo = {k for k in echo if k < b.division // 2}
            sim = 0.0
        goal = max(0, int(budgets[i]) + remaining)
        if b.division != 4 * meter:
            run = 0
        if not weights:
            recent.clear()
        outgoing = i + 1 < len(bars) and 0 in bars[i + 1].hits and (i + 1, 0) not in excluded
        # Return to a recognizable phrase only when its accents and rests still fit.
        can_echo = (
            sim >= 0.78
            and echo
            and abs(len(echo) - goal) <= 1
            and echo <= weights.keys()
            and all(k in echo or v < 1.18 for k, v in weights.items())
            and not any(weights[k] > 0.6 for k in lower[i] - echo if k in weights)
        )
        if can_echo and run < target["run16"] and variant != 1:
            picks = echo.copy()
        else:
            picks = _rhythm(
                b,
                meter,
                weights,
                lower[i],
                echo,
                goal,
                target,
                level,
                outgoing,
                run,
                edit,
                variant,
                recent,
            )
        remaining = int(np.clip(goal - len(picks), -1, 1)) if weights else 0
        chosen.append(picks)
        if b.division == 4 * meter:
            for k in range(b.division):
                if k not in picks and run >= 2:
                    recent.append(run)
                run = run + 1 if k in picks else 0
    return chosen


def accents(events, hits, times, candidates, bars, meter, target):
    """Allow a matched call and response, keeping space between phrases."""
    limit = round(len(hits) * target["big"] * 0.015)
    scores = {}
    for score, index in candidates:
        i, k = hits[index]
        beat = bars[i].length / meter
        before = times[index] - times[index - 1] if index else beat
        after = times[index + 1] - times[index] if index + 1 < len(times) else beat
        local = [q for slot, (q, _) in bars[i].hits.items() if abs(slot - k) <= bars[i].division / meter]
        attack = bars[i].hits.get(k, (0,))[0]
        contrast = attack - np.median(local) if local else 0.0
        score += 0.25 * contrast + 0.12 * (max(before, after) >= 0.90 * beat)
        if min(before, after) > 0.55 * beat and max(before, after) >= 1.35 * beat and attack > 0.64:
            score += 0.32
        if min(before, after) < 0.55 * beat and contrast < 0:
            score -= 0.22
        if target.get("player_detail"):
            x = nuance.accent(
                k,
                bars[i].division,
                meter,
                events[i, k],
                before / beat,
                after / beat,
                target["player_hot"][i],
            )
            score += nuance.accent_bonus(target["player_detail"], x)
        if target.get("prior"):
            score += target["prior"].accent(k, bars[i].division, meter, events[i, k], before, after)
        scores[index] = score
    chosen = set()
    for score, index in sorted(((s, j) for j, s in scores.items()), reverse=True):
        if score < 0.88 or len(chosen) >= limit:
            break
        if any(abs(times[index] - times[j]) < 1.45 for j in chosen):
            continue
        i, k = hits[index]
        beat = bars[i].length / meter
        chosen.add(index)
        # Echoes share a pulse or a half-beat. Avoid a big hit in a rapid run.
        for delta in (1, 2, -1, -2):
            other = index + delta
            if scores.get(other, 0) < max(0.72, score * 0.60) or len(chosen) >= limit:
                continue
            gap = abs(times[other] - times[index])
            if not 0.24 <= gap <= 0.98 or abs(gap / beat * 2 - round(gap / beat * 2)) > 0.015:
                continue
            if any(abs(times[other] - times[j]) < 0.24 for j in chosen):
                continue
            chosen.add(other)
            if sum(abs(times[index] - times[j]) < 1 for j in chosen) >= 3:
                break
    for pos in chosen:
        events[hits[pos]] = str(int(events[hits[pos]]) + 2)


def _long_colors(base, accent, bpm, level, before="", after="", variant=0):
    """Search color sequences with the last four strikes as state.

    Under alternating play the previous hit by this hand is two positions
    back, independent of which hand started the run. Keep both ends in view.
    """
    if motifs.cycle(base):
        return base
    quick = min(1.5, (bpm / 180) ** 2 * (1.28 if level <= 8 else 1))
    states = {before[-2:]: (0.0, "")}
    for i, (source, power) in enumerate(zip(base, accent)):
        next_states = {}
        for tail, (score, path) in states.items():
            for hit in "12":
                value = score + (0.20 + 0.75 * power) * (hit == source)
                if tail:
                    change = hit != tail[-1]
                    # Give an accented landing a different sound; allow a
                    # repeated strong stroke when the music calls for it.
                    if change:
                        value += 0.28 * power + (0.22 if i == len(base) - 1 else 0)
                        if i and power > accent[i - 1] + 0.2:
                            value += 0.16
                    if len(tail) >= 2:
                        moving = hit != tail[-2]
                        value -= quick * 0.085 * moving
                        if moving and len(tail) >= 3 and tail[-3] != tail[-1]:
                            value -= quick * (0.14 if level <= 8 else 0.065)
                        if not moving and len(tail) >= 3 and tail[-1] == tail[-3] and change:
                            value -= 0.18
                        if not change and tail[-2] == hit:
                            value -= 0.13 if len(tail) < 3 or tail[-3] != hit else 0.46
                    if i % 2 and not change:
                        # When the accent is on the first hit let the hand
                        # settle; the syncopated proposal may break the pair.
                        stable = (0.50, 0.0, 0.25)[variant]
                        if accent[i - 1] > power + 0.15:
                            stable += 0.18
                        value += (stable + (0.77 if level <= 8 else 0.70 if level == 9 else 0.46)) * (
                            1.42 - power
                        )
                    if len(tail) == 4:
                        if len(set(tail + hit)) == 1:
                            value -= 0.78
                        if (
                            tail[0] == tail[1]
                            and tail[2] == tail[3]
                            and tail[0] != tail[2]
                            and hit == tail[0]
                        ):
                            value -= 0.09 if level >= 10 else 0
                    if variant == 1:
                        value += 0.21 * (change and i % 3 == 0)
                    elif variant == 2:
                        value += 0.19 * (change and i % 4 == 2)
                if i == len(base) - 1 and after and len(tail) >= 1:
                    value -= quick * 0.13 * (tail[-1] != after[0])
                state = (tail + hit)[-4:]
                if state not in next_states or value > next_states[state][0]:
                    next_states[state] = (value, path + hit)
        states = next_states
    return max(states.values())[1]


@lru_cache(None)
def short_patterns(length):
    return tuple("".join(parts) for parts in product("12", repeat=length))


def _voice_run(
    keys,
    base,
    accent,
    previous,
    level,
    bpm,
    edit,
    before="",
    after="",
    variant=0,
    history=(),
    palette=None,
    amount=1.0,
):
    """Compare every short voicing against its accent, neighbors and recent phrases."""
    n = len(keys)
    if n == 1:
        return base
    if n <= 5:
        easy = level <= 7 or (bpm >= 195 and level <= 8)
        counts = Counter(p for p in history if len(p) == n)

        def score(pattern):
            value = sum(0.28 + 0.56 * a for a, x, y in zip(accent, pattern, base) if x == y)
            if palette:
                # Let weak interior notes express a familiar voicing while retaining acoustic anchors.
                value += amount * palette(pattern)
                value -= sum(0.55 for a, x, y in zip(accent, pattern, base) if x != y and a >= 0.78)
            if edit:
                value += 0.09 * sum(previous.get(k) == x for k, x in zip(keys, pattern))
            if n == 3 and pattern[0] == pattern[1] != pattern[2]:
                value += 0.47
            if len(set(pattern)) == 1:
                value += 0.58 if easy else -0.09
            if n >= 4 and pattern[:2] == pattern[-2:] and pattern[0] != pattern[1]:
                value += 0.14
            # Favor the accented landing and keep the same hand near its next target.
            joined = before[-2:] + pattern + after[:1]
            travel = sum(x != y for x, y in zip(joined, joined[2:]))
            value -= travel * (0.17 if easy else 0.063) * min(1.4, bpm / 170)
            value += 0.20 * (pattern[-1] != pattern[-2]) * accent[-1]
            if pattern[0] != pattern[1] and accent[0] > accent[1] + 0.25:
                value += 0.28
            if not easy:
                value -= (0.17, 0.37, 0.24)[variant] * max(0, counts[pattern] - 2)
            return value

        return max(short_patterns(n), key=score)
    return _long_colors(base, accent, bpm, level, before, after, variant)


def voice(
    events, bars, meter, name, level, previous, links, variant=0, guide=None, hot=None, direction=None
):
    """Group by musical intervals across commas, not by absolute milliseconds."""
    keys = list(events)
    if not keys:
        return
    edit = name == "Edit"

    def beat(key):
        i, k = key
        return i * meter + k * meter / bars[i].division

    def plain(c):
        return "2" if c in "24" else "1"

    start = 0
    history = deque(maxlen=12)
    for end, key in enumerate(keys):
        if end + 1 < len(keys) and abs(beat(keys[end + 1]) - beat(key) - 0.25) < 1e-6:
            continue
        group = keys[start : end + 1]
        base = "".join(plain(events[k]) for k in group)
        accent = [min(1.0, float(bars[i].hits.get(k, (0.06, None))[0])) for i, k in group]
        i = group[0][0]
        before = ""
        for j in range(start - 1, max(-1, start - 3), -1):
            if beat(keys[j + 1]) - beat(keys[j]) > 0.501:
                break
            before = plain(events[keys[j]]) + before
        after = (
            plain(events[keys[end + 1]])
            if end + 1 < len(keys) and beat(keys[end + 1]) - beat(key) <= 0.501
            else ""
        )
        palette = None
        if guide and 2 <= len(group) <= 5:
            left = (
                knowledge.interval(round((beat(group[0]) - beat(keys[start - 1])) * 12))
                if start
                else "端"
            )
            right = (
                knowledge.interval(round((beat(keys[end + 1]) - beat(group[-1])) * 12))
                if end + 1 < len(keys)
                else "端"
            )
            palette = guide.run_palette(group, bars, meter, left, right, hot[i])
        pattern = _voice_run(
            group,
            base,
            accent,
            previous,
            level,
            60 * meter / bars[i].length,
            edit,
            before,
            after,
            variant,
            history,
            palette,
            (1.0 if direction == "reference" else (0.86, 0.59, 0.75)[variant])
            if len(group) >= 4
            else (0.49 if direction == "reference" else (0.36, 0.26, 0.33)[variant]),
        )
        if 2 <= len(pattern) <= 5:
            history.append(pattern)
        for slot, c in zip(group, pattern):
            if events[slot] not in "34":
                events[slot] = c
        start = end + 1
    # Preserve the voice of returning phrases, except where the audio changes.
    bybar = defaultdict(set)
    for i, k in keys:
        bybar[i].add(k)
    for i, (j, similarity) in links.items():
        if similarity < 0.80 or len(bybar[i]) < 3:
            continue
        overlap = bybar[i] & bybar[j]
        if len(overlap) < 0.76 * len(bybar[i] | bybar[j]):
            continue
        repeats = sum(bybar[n] == bybar[j] for n in range(max(0, i - 12), i))
        for k in overlap:
            if events[i, k] in "12" and (repeats < 3 or similarity > 0.96 or k < bars[i].division // 2):
                events[i, k] = plain(events[j, k])


def tuplets(f, bars, meter, charts, locks=None, themes=None, priors=None):
    """Fit a local ternary fill without retiming the surrounding straight beats.

    Promote only the affected bar to a common 12-slot-per-beat grid. Preserve
    lower courses, sustained notes, attack order and the length of the bar.
    """
    changes = []
    for i, b in enumerate(bars):
        sub = b.division // meter
        duration = b.length / meter
        for beat in range(meter):
            start = b.start + beat * duration
            if start < 0 or start + duration > f.duration:
                continue
            lo, hi = np.searchsorted(f.times, [start - 0.04 * duration, start + 0.96 * duration])
            aligned = {}
            for j in range(lo, hi):
                value = (f.times[j] - start) / duration
                k = round(value * 6)
                if 0 <= k < 6 and abs(value - k / 6) < 0.039 and f.strength[j] > 0.22:
                    aligned[k] = j
            ternary = set(aligned) & {1, 2, 4, 5}
            dense = len(ternary) >= 3 and len(aligned) >= 4 and duration / 6 >= 0.052
            if not dense and not {2, 4} <= ternary:
                continue
            # A quiet triplet in the accompaniment cannot displace a clear
            # pair of straight sixteenths from the principal voice.
            straight = sum(
                f.strength[j]
                for j in range(lo, hi)
                if abs(abs((f.times[j] - start) / duration - 0.5) - 0.25) < 0.036
            )
            triplet = sum(f.strength[aligned[k]] for k in ternary)
            if sub == 4 and straight > triplet * 0.85:
                continue
            for name, (rows, _, stats) in charts.items():
                if name not in ("Oni", "Edit") or stats["level"] < 8:
                    continue
                if locks and beat < 2 and i in locks.get(name, ()):
                    continue
                if themes and any(
                    (i, k) in themes.get(name, ()) for k in range(beat * sub, (beat + 1) * sub)
                ):
                    continue
                base = rows[i][beat * sub : (beat + 1) * sub]
                if not any(c in "12" for c in base) or set(base) & set("345678"):
                    continue
                # Skip interiors of long notes (base contains no judged hit).
                repeated = sub == 3 or any(
                    bars[n].division == 3 * meter for n in (i - 1, i + 1) if 0 <= n < len(bars)
                )
                fine = (
                    dense
                    and stats["level"] >= 9
                    and (duration / 6 >= 0.062 or stats["level"] == 10)
                    and (repeated or len(aligned) >= 5 or triplet >= 1.45)
                )
                slots = sorted(aligned) if fine else [k for k in (0, 2, 4) if k in aligned]
                if not fine and (sub == 3 or len(slots) < 2 or not {2, 4} <= ternary):
                    continue
                if base[0] != "0" and 0 not in slots:
                    continue
                if len(slots) > base.count("1") + base.count("2") + 2:
                    continue
                prior = (priors or {}).get(name)
                if prior and sub == 4:
                    # Isolated ternary subdivisions must be audible, especially between straight fills.
                    floor = 0.90 + prior.confidence * max(
                        0, 0.38 - 0.04 * prior.tuplet - 0.04 * prior.switch
                    )
                    if repeated and i not in prior.issues:
                        floor *= 0.68
                    if i in prior.issues:
                        floor += 0.50
                    if triplet < floor or (straight > 0.48 * triplet and triplet < 1.45):
                        prior.report["tuplets_held"].append([i + 1, beat + 1])
                        continue
                replacement = ["0"] * 12
                colors = [c for c in base if c != "0"]
                for index, k in enumerate(slots):
                    c = colors[min(index, len(colors) - 1)]
                    if len(slots) >= 3 and index == len(slots) - 1 and len(set(colors)) == 1:
                        c = "2" if c == "1" else "1"
                    replacement[2 * k] = c
                if prior and len(slots) > 1:
                    # Revoice only the interior of an already verified ternary run.
                    codes = "".join(replacement[2 * k] for k in slots)
                    step = 24 if fine else 12
                    if all(v - u == (1 if fine else 2) for u, v in zip(slots, slots[1:])):
                        options = [(prior.colors.get((step, codes), -0.72), codes)]
                        for pos, k in enumerate(slots[1:-1], 1):
                            if f.strength[aligned[k]] > 0.55:
                                continue
                            alt = codes[:pos] + ("1" if codes[pos] == "2" else "2") + codes[pos + 1 :]
                            rule = prior.context.get((step, alt))
                            if rule and rule["songs"] >= 2:
                                options.append((prior.colors[step, alt] - 0.50, alt))
                        pick = max(options, key=lambda p: p[0])[1]
                        for k, c in zip(slots, pick):
                            replacement[2 * k] = c
                changes.append((i, beat, name, replacement, aligned))
    for i in sorted({x[0] for x in changes}):
        b = bars[i]
        factor = 12 * meter // b.division
        b.division *= factor
        b.hits = {k * factor: v for k, v in b.hits.items()}
        for rows, _, _ in charts.values():
            rows[i] = "".join(c + "0" * (factor - 1) for c in rows[i])
    for i, beat, name, replacement, aligned in changes:
        b = bars[i]
        rows = charts[name][0]
        at = beat * 12
        rows[i] = rows[i][:at] + "".join(replacement) + rows[i][at + 12 :]
        for k, j in aligned.items():
            b.hits[at + 2 * k] = (float(f.strength[j]), j)
    return changes


def paired_long_pct(events, bars, meter):
    """Of maximal 16th groups of at least five, how many are entirely paired?"""
    ticks = [round((i * meter + k * meter / bars[i].division) * 12) for i, k in events]
    colors = np.array([int(c) % 2 for c in events.values()])
    grouped = np.split(colors, np.flatnonzero(np.diff(ticks) != 3) + 1)
    paired = [all(a == b for a, b in zip(g[::2], g[1::2])) for g in grouped if len(g) >= 5]
    return round(100 * float(np.mean(paired)), 2) if paired else None


def diagnostics(events, bars, meter):
    """Group across barlines. Length 3 means a maximal three-hit run."""
    color = "".join("1" if c in "13" else "2" for c in events.values())
    ticks = [round((i * meter + k * meter / bars[i].division) * 12) for i, k in events]
    lengths = []
    groups = []
    start = 0
    for i, tick in enumerate(ticks):
        if i + 1 < len(ticks) and ticks[i + 1] - tick == 3:
            continue
        if i > start:
            groups.append((ticks[start], color[start : i + 1]))
            lengths.append(i - start + 1)
        start = i + 1
    triples = [(t, c) for t, c in groups if len(c) == 3]
    bars_seen = [[] for _ in bars]
    for t, c in zip(ticks, color):
        index, offset = divmod(t, meter * 12)
        bars_seen[index].append((offset, c))
    eligible = [j for j, b in enumerate(bars_seen) if j > 0 and len(b) >= 4]

    def percent(k, n):
        return round(100 * k / n, 2) if n else None

    return dict(
        pairs16=lengths.count(2),
        triples16=len(triples),
        resolving_triples=sum(c[0] == c[1] != c[2] for _, c in triples),
        upbeat_triples=sum(t % 12 == 6 for t, c in triples),
        even_run_pct=percent(sum(x % 2 == 0 for x in lengths), len(groups)),
        repeated_bar_pct=percent(
            sum(bars_seen[j] in bars_seen[max(0, j - 16) : j] for j in eligible), len(eligible)
        ),
        color_change_pct=percent(sum(a != b for a, b in zip(color, color[1:])), len(color) - 1),
    )
