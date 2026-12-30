"""Blend source-specific aggregate evidence with a small, selected reference library.

Input contains neither complete charts nor identifiers of individual tracks.
A choice of source affects this layer alone. No new subdivision is introduced.
"""

from collections import Counter, defaultdict
from pathlib import Path
from math import exp, log, sqrt, isfinite
import hashlib
import json
import re
import knowledge

MODEL = Path(__file__).resolve().parents[1] / "references/model.json"
MODES = ("auto", "official", "creative", "off")


def attach(library, mode, path=None):
    if mode not in MODES:
        raise ValueError("追加統計の指定が不正です")
    library.population = None
    if mode == "off":
        return {"mode": "off"}
    file = Path(path) if path else MODEL
    if not file.is_file():
        if mode != "auto":
            raise ValueError("追加の譜面統計が見つかりません")
        return {"mode": "unavailable"}
    raw = file.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8-sig"))
        library.population = Population(data, mode)
    except (KeyError, AttributeError, IndexError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("追加の譜面統計が不正です") from exc
    counts = {src: data["counts"].get(src, {}) for src, _ in groups_for(mode)}
    return dict(
        mode=mode,
        sha256=hashlib.sha256(raw).hexdigest(),
        charts=sum(sum(x.values()) for x in counts.values()),
        counts=counts,
    )


def mix(base, value, alpha):
    return base + (value - base) * alpha


def weighted(values):
    return sum(v * w for v, w in values) / sum(w for _, w in values)


def groups_for(mode):
    if mode == "auto":
        return (("official", 0.68), ("creative", 0.32))
    return ((mode, 1.0),)


def validate_evidence(evidence):
    labels = {
        "colors": r"(?:12|16|24):[DK]{2,7}",
        "links": r"[1-9]:[1-9]",
        "lengths": r"[1-9][0-9]*",
        "long": r"[1-9][0-9]*(?:-[1-9][0-9]*)*",
        "rhythm": r"[01]{4}(?:[01]{4})?",
        "cells": r"[DK.]{8}",
    }
    for typ, counter in evidence.items():
        if typ in ("big", "before_mass", "before_time", "after_mass", "after_time"):
            pattern = r"[DK]:(?:拍頭|8分裏|16分裏|その他)"
        elif typ in ("up", "land", "go", "cross"):
            pattern = r"[DK]{2,5}"
        else:
            pattern = labels[typ]
        check = re.compile(pattern).fullmatch
        if any(not check(k) or not isfinite(v) or not 0 <= v <= 1e8 for k, v in counter.items()):
            raise ValueError("invalid evidence")


class Population:
    """The two sources are normalized separately, regardless of their catalogue sizes."""

    def __init__(self, data, mode):
        if data["version"] != 1 or mode not in MODES[:-1]:
            raise ValueError("version")
        self.mode = mode
        self.groups = defaultdict(list)
        actual = defaultdict(Counter)
        for g in data["groups"]:
            src, course = g["source"], g["course"]
            if (
                src not in ("official", "creative")
                or course not in ("Oni", "Edit")
                or not 6 <= g["level"] <= 10
                or not 40 <= g["bpm"] <= 320
                or not 1 <= g["n"] <= 100000
            ):
                raise ValueError("group")
            if any(not isfinite(s) for s in g["stats"].values() if s is not None):
                raise ValueError("stats")
            validate_evidence(g["evidence"])
            for label, value in g.get("triples", {}).items():
                if (
                    course != "Edit"
                    or not re.fullmatch(r"[012][01]{4}:[DK]{3}", label)
                    or type(value) is not int
                    or not 1 <= value <= 10000000
                ):
                    raise ValueError("invalid triple counts")
            self.groups[src, course].append(g)
            actual[src][course] += g["n"]
        if sum(sum(v.values()) for v in actual.values()) != data["charts"] or dict(actual) != {
            k: Counter(c) for k, c in data["counts"].items() if c
        }:
            raise ValueError("counts")

    def select(self, course, level, bpm, genre):
        stats = defaultdict(list)
        frequencies = defaultdict(Counter)
        coverage = {}
        weights = {}
        for source, budget in groups_for(self.mode):
            # A nearby star can help, but never borrow Edit data to score Oni.
            entries = self.groups[source, course]
            matches = []
            for g in entries:
                distance = abs(level - g["level"])
                if distance > 2:
                    continue
                speed = abs(bpm - g["bpm"])
                genre_boost = 1.9 if g["genre"] == genre else 1.0
                kernel = exp(-1.45 * distance - speed / 42) * genre_boost
                matches.append((kernel, g))
            if not matches:
                continue
            count = sum(k * g["n"] for k, g in matches)
            confidence = count / (count + 10)
            source_weight = budget * confidence
            weights[source] = source_weight
            # Count occurrences, not discounted vocabulary weights, for prevalence.
            # Normalize each source separately. Thin neighbourhoods contribute less.
            mass = sum(k * sum(g.get("triples", {}).values()) for k, g in matches)
            coverage[source] = dict(
                available=sum(g["n"] for g in entries),
                near=sum(
                    g["n"] for k, g in matches if g["level"] == level and abs(g["bpm"] - bpm) <= 20
                ),
                genre=sum(g["n"] for k, g in matches if g["genre"] == genre),
                effective=round(source_weight, 4),
            )
            for k, g in matches:
                if mass:
                    for label, n in g.get("triples", {}).items():
                        frequencies["observed"][label] += source_weight * k * n / mass
                for key, value in g["stats"].items():
                    if value is not None:
                        stats[key].append((value, source_weight * k * g["n"] / count))
                for typ, counter in g["evidence"].items():
                    pool = frequencies[typ]
                    # Normalize per source before combining, so rare genres can still contribute.
                    wh = source_weight * k / count
                    for label, value in counter.items():
                        pool[label] += wh * value
        return (
            dict((k, weighted(v)) for k, v in stats.items()),
            frequencies,
            coverage,
            min(0.68, 0.72 * sum(weights.values())),
        )

    def apply(self, prior, course, level, bpm, genre):
        stats, freq, coverage, alpha = self.select(course, level, bpm, genre)
        prior.report["collection"] = dict(
            mode=self.mode, genre=genre, sources=coverage, weight=round(alpha, 4)
        )
        if not alpha:
            return
        prior.conditioned = {}
        prior.population_stats = stats
        prior.population_weight = alpha
        # Shrink timing and density changes; the song and personal profile still govern note choice.
        for field, key, scale in [
            ("repeat", "repeat_color_pct", 0.01),
            ("tail", "tail_change_pct", 0.01),
            ("big", "big_pct", 1),
            ("hot", "hot16_pct", 1),
            ("cold", "cold16_pct", 1),
            ("maxrun", "max16", 1),
            ("switch", "fast_switch100", 1),
        ]:
            if key in stats:
                setattr(prior, field, mix(getattr(prior, field), stats[key] * scale, alpha))
        prior.tuplet = mix(
            prior.tuplet, stats.get("twelfth_pct", 0) + stats.get("twentyfourth_pct", 0), alpha
        )
        prior.report.update(
            repeat_pct=round(prior.repeat * 100, 2),
            tail_change_pct=round(prior.tail * 100, 2),
            big_pct=round(prior.big, 2),
            ternary_pct=round(prior.tuplet, 2),
        )
        totals = Counter()
        for label, v in freq["colors"].items():
            unit, ink = label.split(":")
            totals[int(unit), len(ink)] += v
        for label, v in freq["colors"].items():
            unit, ink = label.split(":")
            step = int(unit)
            code = knowledge.plain(ink)
            size = len(code)
            key = (step, code)
            mass = totals[step, size]
            if not mass or not v:
                continue
            # A single rare long pattern must not dominate a whole length class.
            effect = alpha * mass / (mass + 0.7) * v / (v + 0.025)
            likelihood = knowledge.clip(log((0.16 + v / mass * 2**size) / 1.16), 1.65)
            prior.colors[key] = mix(prior.colors.get(key, -0.72), likelihood, effect)
            if key not in prior.context:
                prior.context[key] = dict(onset="", landing="", left="", right="", gogo=50, songs=0)
            if step == 16 and size <= 5:
                prior.conditioned[code] = tuple(freq[k][ink] / v for k in ("go", "up", "land", "cross"))
                if size == 3:
                    prior.triple_share[code] = v / mass
        if freq["observed"]:
            # The compressed color prior above still guides the early candidate search.
            # Use exact three-hit groups only in the final Edit voicing pass.
            contexts = defaultdict(Counter)
            overall = Counter()
            for label, v in freq["observed"].items():
                case, ink = label.split(":")
                code = knowledge.plain(ink)
                overall[code] += v
                contexts[case][code] += v
            prior.triple_share = {ink: n / overall.total() for ink, n in overall.items()}
            prior.triple_context = {}
            for case, counts in contexts.items():
                prior.triple_context[case] = {
                    ink: (counts[ink] + 0.025 * share) / (counts.total() + 0.025)
                    for ink, share in prior.triple_share.items()
                }
        for label in freq["big"]:
            face, where = label.split(":")
            key = knowledge.plain(face), where
            # Use observed gaps for accents of the same color and beat position.
            row = prior.accents.get(key, dict(songs=0)).copy()
            support = min(freq[side + "_mass"][label] for side in ("before", "after"))
            if support < 0.1:
                continue
            for side in ("before", "after"):
                seconds = freq[side + "_time"][label] / freq[side + "_mass"][label]
                field = side + "_s"
                row[field] = mix(row.get(field) or 0.2, seconds, alpha * support / (support + 0.5))
            row["songs"] = max(row["songs"], min(3, support * 3))
            prior.accents[key] = row
        prior.run_sizes = {(s, len(code)) for s, code in prior.colors}
        for typ, dest in [
            ("lengths", prior.lengths),
            ("links", prior.links),
            ("long", prior.grouping),
            ("rhythm", prior.rhythm),
            ("cells", prior.cells),
        ]:
            pools = defaultdict(Counter)
            for k, v in freq[typ].items():
                if typ == "lengths":
                    group, key = 0, int(k)
                elif typ == "links":
                    key = tuple(map(int, k.split(":")))
                    group = key[0]
                elif typ == "long":
                    group, key = 0, k
                elif typ == "rhythm":
                    group = (len(k), k.count("1"))
                    key = 4, len(k) // 4, tuple(i for i, x in enumerate(k) if x == "1")
                else:
                    group = tuple(i for i, x in enumerate(k) if x != ".")
                    key = 4, group, knowledge.plain(k.replace(".", ""))
                pools[group][key] += v
            for pool in pools.values():
                total = sum(pool.values())
                if not total:
                    continue
                for key, v in pool.items():
                    effect = alpha * total / (total + 1)
                    dest[key] = mix(dest.get(key, 0), sqrt(v / total), effect)
        prior.report["collection"]["voicings"] = len(prior.conditioned)
        prior.report["collection"]["rhythms"] = len(freq["rhythm"])
        prior.report["collection"]["long_per_1000"] = round(stats.get("long_rate", 0), 2)


def context_score(prior, code, onset, landing, cross, hot):
    """Condition on the particular entry, landing and response, not only global color popularity."""
    ratios = prior.conditioned.get(code)
    if ratios is None:
        return 0.0
    gogo, up, end, span = ratios
    value = (gogo - 0.5) * (1 if hot else -1) + (up - 0.5) * (1 if onset == "8分裏" else -1)
    value += (end - 0.5) * (1 if landing == "拍頭" else -1)
    value += 0.5 * (span - 0.5) * (1 if cross else -1)
    return prior.population_weight * knowledge.clip(0.22 * value, 0.32)
