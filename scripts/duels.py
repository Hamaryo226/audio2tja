"""Explicit, course-specific choices between two versions of a passage."""

import json
from pathlib import Path
import re
from collections import defaultdict

import numpy as np

import nuance

FIELDS = (*nuance.FEATURES, "big", "rim", "vocal", "reprise", "entry", "rim_onbeat", "hand_travel")
AXES = {
    "overall": tuple(range(len(FIELDS))),
    "sync": (0, 2, 5, 8),
    "color": (1, 7, 11),
    "rest": (0, 4),
    "big": (6,),
    "difficulty": (0, 1, 2, 3, 4, 10, 12),
    "repeat": (9,),
    "complex": (1, 2, 7, 10, 12),
}


def describe(events, bars, meter, roles, start, stop):
    """Use the same feature order for the browser and for proposal scoring."""
    local = nuance.passage(events, bars, meter, start, stop).tolist()
    shapes = [[] for _ in range(stop)]
    for (i, k), c in sorted(events.items()):
        if i < stop:
            shapes[i].append((k / bars[i].division, c))
    result = []
    for i, base in enumerate(local, start):
        r = shapes[i]
        n = max(1, len(r))
        result.append(
            base
            + [
                sum(c in "34" for _, c in r) / n,
                sum(c in "24" for _, c in r) / n,
                float(roles[i] == "vocal"),
                float(len(r) >= 4 and r in shapes[max(0, i - 16) : i]),
                float(bool(r) and r[0][0] != 0),
                sum(ink in "24" and pos * meter % 1 == 0 for pos, ink in r) / n,
                sum(
                    (c in "24") != (d in "24") and (z - a) * meter <= 0.5 + 1e-8
                    for (a, c), (z, d) in zip(r, r[2:])
                )
                / n,
            ]
        )
    return np.asarray(result)


def vector(values):
    if not isinstance(values, list) or any(type(v) not in (int, float) for v in values):
        raise ValueError("A/B評価の特徴量が不正です")
    x = np.asarray(values, dtype=float)
    if x.shape != (len(FIELDS),) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("A/B評価の特徴量が不正です")
    return x


def merge(records):
    result = {}
    for r in records:
        if not isinstance(r, dict):
            raise ValueError("評価データが不正です")
        if r.get("kind") != "duel":
            continue
        a, b = r.get("a", ""), r.get("b", "")
        if (
            r.get("version") != 1
            or r.get("course") not in ("Oni", "Edit")
            or r.get("axis") not in AXES
            or r.get("choice") not in ("A", "B", "tie")
            or r.get("section") not in ("intro", "body", "chorus")
            or not all(isinstance(k, str) and re.fullmatch("[0-9a-fA-F]{64}", k) for k in (a, b))
            or a.lower() == b.lower()
            or not all(type(r.get(k)) is int for k in ("first", "last"))
            or not 1 <= r["first"] <= r["last"] < r["first"] + 16
        ):
            raise ValueError("A/B評価の形式を確認してください")
        vector(r.get("left"))
        vector(r.get("right"))
        key = (*sorted((a.lower(), b.lower())), r["course"], r["first"], r["last"], r["axis"])
        result[key] = r
    return list(result.values())


def fit(records):
    by_course = defaultdict(lambda: defaultdict(list))
    for r in merge(records):
        if r["choice"] == "tie":
            continue
        direction = 1 if r["choice"] == "A" else -1
        delta = direction * (vector(r["left"]) - vector(r["right"]))
        weighted = np.zeros(len(FIELDS))
        cols = list(AXES[r["axis"]])
        weighted[cols] = delta[cols]
        # A preferred dense passage is not an endorsement of unsupported notes.
        weighted[5] = min(0, weighted[5])
        if np.any(np.abs(weighted) > 1e-6):
            by_course[r["course"]][r["section"]].append(weighted)
    return {
        course: dict(
            fields=list(FIELDS),
            votes=sum(len(a) for a in groups.values()),
            weights={
                k: np.clip(np.sum(a, axis=0) / (2 + len(a)), -0.35, 0.35).round(7).tolist()
                for k, a in groups.items()
            },
        )
        for course, groups in by_course.items()
    }


def settings(path, course):
    if not path:
        return {}
    data = json.loads(Path(path).read_text("utf8")).get(course, {}).get("duels")
    if not data:
        return {}
    if data["fields"] != list(FIELDS):
        raise ValueError("A/B評価の版が異なります")
    out = {}
    for k, v in data["weights"].items():
        x = np.asarray(v, dtype=float)
        if (
            k not in ("intro", "body", "chorus")
            or x.shape != (len(FIELDS),)
            or not np.isfinite(x).all()
            or np.max(abs(x)) > 0.35
        ):
            raise ValueError("A/B係数が不正です")
        out[k] = x
    return out


def bonus(weights, events, bars, meter, roles, start, stop, hot):
    kind = "chorus" if hot else "intro" if start == 0 else "body"
    if kind not in weights:
        return 0.0
    x = describe(events, bars, meter, roles, start, stop).mean(axis=0)
    return float(np.clip(np.dot(weights[kind], x - 0.5) * 0.55, -0.1, 0.1))
