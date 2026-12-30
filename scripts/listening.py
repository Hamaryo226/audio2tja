"""Measure acoustic support at actual chart times and reconsider weak interpolations."""

from collections import Counter

import instruments
import stems
import vocal
from analysis import PITCH_FPS


class Evidence:
    def __init__(self, f, bars):
        self.f = f
        self.bars = bars
        self._cache = {}

    def at(self, i, k):
        if (i, k) not in self._cache:
            self._cache[i, k] = self._measure(i, k)
        return self._cache[i, k]

    def _measure(self, i, k):
        f = self.f
        bar = self.bars[i]
        t = bar.time(k)
        power, j = bar.hits.get(k, (0, None))
        delay = None if j is None else round(1000 * (float(f.times[j]) - t), 2)
        sound = stems.at(f, t)
        voice, held, breath = vocal.at(f, t)
        pitch = False
        z = round(t * PITCH_FPS)
        if f.pitch is not None and 2 <= z < len(f.pitch) - 2:
            delta = abs(f.pitch[z - 2] - f.pitch[z + 2])
            pitch = bool(1.0 <= delta <= 12.0)
        candidates = {}
        if f.parts is not None:
            if f.separation == "demucs":
                candidates.update(
                    zip(("vocal", "kick", "snare", "bass", "lead", "fx"), map(float, sound))
                )
                candidates["vocal"] = max(voice, candidates["vocal"])
                if f.details is not None:
                    details = instruments.at(f, t)
                    for name, value in zip(instruments.NAMES, details):
                        if name in ("hat", "tom", "crash", "pluck", "bass_attack"):
                            candidates[name] = float(value)
            else:
                candidates.update(
                    percussive=float(max(sound[1], sound[2], sound[5])),
                    harmonic=float(max(sound[3], sound[4])),
                )
        label = max(candidates, key=candidates.get, default="mix")
        part = candidates.get(label, 0.0)
        if part < 0.22:
            label = "mix" if j is not None else "bridge"
        if pitch and label in ("mix", "harmonic", "lead") and power > 0.18:
            label = "melody"
        strength = max(min(1.0, float(power)), min(1.0, part))
        return dict(
            onset=j is not None,
            offset_ms=delay,
            source=label,
            strength=round(strength, 3),
            part=round(min(1.0, part), 3),
            voice=round(float(voice), 3),
            pitch_change=pitch,
            held=held,
            breath=breath,
        )

    def annotate(self, rows, roles, protected, marks, stats):
        notes = []
        missed = []
        sustains = []
        edits = (stats.get("knowledge") or {}).get("phrase_color", {})
        reasons = {}
        for field in ("instrument_changes", "variations"):
            for item in edits.get(field, []):
                reasons[item["bar"], item["slot"]] = field
        for item in edits.get("returns", []):
            for slot in item["slots"]:
                reasons[item["bar"], slot] = "return"
        for field in ("ddk", "kkk", "kdk"):
            for group in edits.get(field, {}).get("strokes", []):
                for bar, slot in group:
                    reasons[bar, slot] = field
        for field in ("hands", "peaks"):
            for bar, slot, _ in edits.get(field, {}).get("changes", []):
                reasons[bar, slot] = field
        for item in stats.get("timing_edits", []):
            if item["destination"] is not None:
                reasons[item["bar"], item["destination"]] = "strong_attack"
        reserved = False
        for i, row in enumerate(rows):
            for k, c in enumerate(row):
                if c in "56789":
                    sustains.append(
                        dict(
                            bar=i + 1,
                            slot=k,
                            code=c,
                            time=round(self.bars[i].time(k), 5),
                            role=roles[i],
                            reason="release" if c == "8" else "sustain",
                            **self.at(i, k),
                        )
                    )
                if c in "5679":
                    reserved = True
                if c == "8":
                    reserved = False
                if c in "1234":
                    note = self.at(i, k)
                    notes.append(
                        dict(
                            bar=i + 1,
                            slot=k,
                            reason=reasons.get(
                                (i + 1, k),
                                "accent" if c in "34" else "attack" if note["onset"] else "support",
                            ),
                            time=round(self.bars[i].time(k), 5),
                            code=c,
                            role=roles[i],
                            protected=bool(i in protected or (i, k) in marks),
                            **note,
                        )
                    )
                elif c == "0" and not reserved and k in self.bars[i].hits:
                    note = self.at(i, k)
                    if note["strength"] >= 0.85 and abs(note["offset_ms"]) <= 24 and not note["breath"]:
                        missed.append(
                            dict(bar=i + 1, slot=k, source=note["source"], strength=note["strength"])
                        )
        stats["evidence"] = notes
        stats["sustain_evidence"] = sustains
        stats["alignment"] = dict(
            weak=sum(n["source"] == "bridge" for n in notes),
            missed=len(missed),
            sources=dict(Counter(n["source"] for n in notes)),
            unselected=missed,
        )

    def unsupported(self, i, k):
        rec = self.at(i, k)
        return (
            rec["source"] == "bridge"
            and rec["part"] < 0.22
            and rec["voice"] < 0.18
            and not rec["pitch_change"]
            and not rec["held"]
        )

    def adjust(self, rows, hot, locked, marked, previous, endurance, cadences):
        """Remove an unsupported connector or move it to a nearby corroborated attack."""
        changed = []
        if endurance:
            return changed
        limit = sum(c in "12" for row in rows for c in row) // 72
        for i, row in enumerate(rows):
            if len(changed) >= limit:
                break
            if (
                i in locked
                or len(row) != 16
                or set(row) - set("01234")
                or sum(c != "0" for c in row) < 5
            ):
                continue
            if any(row == rows[j] for j in range(max(0, i - 16), min(len(rows), i + 17)) if i != j):
                continue
            candidates = []
            for k, c in enumerate(row):
                if (
                    c not in "12"
                    or not k % 2
                    or (i, k) in marked
                    or (i, k) in previous
                    or not self.unsupported(i, k)
                ):
                    continue
                a = k
                while a and row[a - 1] != "0":
                    a -= 1
                b = k + 1
                while b < 16 and row[b] != "0":
                    b += 1
                # Do not break a through-bar run or create new isolated triples.
                if a == 0 or b == 16 or k - a == 3 or b - k == 4:
                    continue
                if b - a == 3:
                    # A weak middle interpolation can mask a clean pair of eighths.
                    # Leave either endpoint and all accented or repeated responses intact.
                    if k != a + 1 or hot[i] or self.at(i, k)["part"] >= 0.20:
                        continue
                    if not all(
                        self.at(i, u)["onset"] and self.at(i, u)["strength"] >= 0.40 for u in (a, b - 1)
                    ):
                        continue
                    if any((i, u) in marked for u in (a, b - 1)):
                        continue
                    candidates.append((0.46 - self.at(i, k)["part"], k, None))
                    continue
                for z in (k - 1, k + 1):
                    if z <= 0 or z >= 15 or row[z] != "0" or (i, z) in marked:
                        continue
                    if any(v in "34" for v in row):
                        continue
                    ev = self.at(i, z)
                    if not ev["onset"] or ev["strength"] < 0.68 or abs(ev["offset_ms"]) > 22:
                        continue
                    if ev["part"] < 0.36 and ev["voice"] < 0.5:
                        continue
                    if any(row[j] != "0" and j != k for j in (z - 1, z + 1)):
                        continue
                    candidates.append((1.0 + ev["strength"], k, z))
                if (
                    b - a >= 5
                    or (b - a == 2 and self.at(i, k)["part"] < 0.22 and not hot[i])
                    or (b - a <= 2 and i in cadences and k >= 11 and not hot[i])
                    or (
                        b - a <= 2
                        and not hot[i]
                        and sum(self.unsupported(i, u) for u, v in enumerate(row) if v in "12") >= 2
                    )
                ):
                    candidates.append((0.4 + 0.35 * (i in cadences) - self.at(i, k)["part"], k, None))
            if candidates:
                _, k, z = max(candidates, key=lambda x: x[0])
                out = list(row)
                if z is not None:
                    out[z] = row[k]
                out[k] = "0"
                rows[i] = "".join(out)
                changed.append(
                    dict(
                        bar=i + 1,
                        slot=k,
                        destination=z,
                        reason="strong_attack" if z is not None else "release",
                    )
                )
        return changed


def fit(notes, proof, roles):
    """Reward a candidate for following its own voice alongside the common foreground."""
    match = 0.0
    for i, k in notes:
        e = proof.at(i, k)
        if e["source"] == "bridge":
            match -= 0.42
        elif not e["onset"]:
            match -= 0.12 * (1 - e["part"])
        elif e["offset_ms"] is not None:
            if abs(e["offset_ms"]) > 30:
                match -= 0.13
            if proof.f.parts is not None:
                part = stems.at(proof.f, proof.bars[i].time(k))
                match += 0.045 * min(1.0, float(stems.salience(part, roles[i])))
    return match / max(1, len(notes))


def course_cost(s):
    """Keep the original full-song costs on a common scale for diagnostics."""
    return dict(
        bridges=0.35 * s["bridges"],
        weak=float(s["alignment"]["weak"]),
        missed=0.22 * s["alignment"]["missed"],
        moves=0.05 * sum(sum(hand["rapid_moves"]) for hand in s["sticking"].values()),
    )


def peak(stats):
    return (
        ((stats.get("knowledge") or {}).get("phrase_color") or {})
        .get("peaks", {})
        .get("after", {})
        .get("moves", {})
        .get("2", 0)
    )


def compare(stable, proposed):
    """Use the same performances for both plans, keeping the exported courses together."""
    costs = [0.0, 0.0]
    issues = []
    breakdown = {}
    for course in ("Oni", "Edit"):
        if course not in stable:
            continue
        a, b = (plan[course][2] for plan in (stable, proposed))
        terms = [course_cost(s) for s in (a, b)]
        for j, t in enumerate(terms):
            costs[j] += sum(t.values())

        def timing(row):
            return tuple(k * 48 // len(row) for k, c in enumerate(row) if c in "1234")

        pairs = list(zip(stable[course][0], proposed[course][0], strict=True))
        breakdown[course] = dict(
            cost_delta={k: round(terms[1][k] - terms[0][k], 4) for k in terms[0]},
            pressure_delta={
                k: round(b["sticking"][k]["pressure"] - a["sticking"][k]["pressure"], 6)
                for k in ("alternate", "lead")
            },
            peak_delta=peak(b) - peak(a),
            changed_bars=sum(x != y for x, y in pairs),
            timing_bars=sum(timing(x) != timing(y) for x, y in pairs),
        )
        if set((a.get("knowledge") or {}).get("kept_bars", [])) - set(
            (b.get("knowledge") or {}).get("kept_bars", [])
        ):
            issues.append(course + " protected")

        if peak(b) > peak(a):
            issues.append(course + " peak")
        for key in ("alternate", "lead"):
            if breakdown[course]["pressure_delta"][key] > 0.004:
                issues.append(course + " " + key)
    # The weights are exact hundredths. Keep an inclusive 0.25 tolerance even
    # when the two binary floating-point sums lie on opposite sides of it.
    if round(costs[1] - costs[0], 6) > 0.25:
        issues.append("score")
    choice = "stable" if issues else "proposed"
    return dict(
        choice=choice,
        whole_choice=choice,
        courses=breakdown,
        final=round(costs[int(choice == "proposed")], 3),
        reasons=issues,
        stable=round(costs[0], 3),
        proposed=round(costs[1], 3),
    )
