"""Explicit local ratings and read-only TaikoDive result import. No user-folder scanning."""

import argparse
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
import math
import numpy as np
import revisions
import nuance
import duels

QUESTIONS = ("sync", "colors", "patterns", "chorus", "challenge", "again")
METRICS = ("density", "variety", "changes", "accents", "rush", "vocals")
COURSES = {"Oni": 3, "Edit": 4}
DETAIL_QUESTIONS = QUESTIONS + ("big",)


def signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def chip_map(chart, course):
    # TaikoDive's nChipNumber includes 0, roll endpoints and all preceding courses.
    data = revisions.rows_of(chart, training=False, include_padding=True)
    if course not in data:
        raise ValueError("譜面にコースがありません")
    ix = 0
    for name, rows in data.items():
        if name == course:
            break
        ix += sum(map(len, rows))
    notes = {}
    for bar, row in enumerate(data[course], 1):
        for ch in row:
            if ch in "1234":
                notes[ix] = bar
            ix += 1
    return notes


def replay_report(chart, course, source):
    data = json.loads(source.read_text("utf-8-sig"))
    if (
        data.get("version") != 2
        or data.get("course") != COURSES[course]
        or data.get("chartHash") != signature(chart)
    ):
        raise ValueError("リプレイと譜面の版・コースを確認してください")
    mapping = chip_map(chart, course)
    seen = set()
    bins = defaultdict(Counter)
    for event in data["judgements"]:
        chip = event["chipNumber"]
        verdict = str(event["judgement"])
        if verdict in ("お手付き", "4"):
            continue
        if str(event.get("note")) in ("Roll", "Roll_Big", "Balloon", "RollEnd", "5", "6", "7", "8"):
            continue
        if chip not in mapping:
            raise ValueError("リプレイの音符番号が譜面と一致しません")
        if chip in seen:
            continue
        label = {
            "通り越し": "miss",
            "不可": "miss",
            "可": "good",
            "良": "great",
            "0": "miss",
            "1": "miss",
            "2": "good",
            "3": "great",
        }.get(verdict)
        if not label:
            raise ValueError("不明な判定")
        seen.add(chip)
        bins[mapping[chip]][label] += 1
    if not seen:
        raise ValueError("対応する判定がありません")
    return dict(
        kind="best_replay",
        course=course,
        judged=len(seen),
        total=len(mapping),
        bars=[dict(bar=k, **v) for k, v in sorted(bins.items())],
    )


def score_report(course, path):
    inside = False
    scores = {}
    for line in path.read_text("cp932").splitlines():
        line = line.strip()
        if line.startswith('"'):
            inside = line == '"' + course + '"'
        if inside and "=" in line:
            name, _, raw = line.partition("=")
            if name in ("Score", "Great", "Good", "Miss", "RollCount", "MaxCombo"):
                scores[name] = int(raw)
    if len(scores) != 6:
        raise ValueError("Score.dat のコースを確認してください")
    return dict(kind="best_score", course=course, chart_verified=False, **scores)


def traits(events, bars, meter, roles):
    if not events:
        return np.zeros(len(METRICS))
    notes = sorted(events)
    times = np.array([bars[i].time(k) for i, k in notes])
    beats = np.array([i * meter + k * meter / bars[i].division for i, k in notes])
    colors = np.array([events[p] in "24" for p in notes])
    gaps = np.diff(beats)
    return np.array(
        [
            min(1.0, len(notes) / max(1.0, times[-1] - times[0]) / 10),
            np.mean(~np.isclose(gaps[1:], gaps[:-1])) if len(gaps) > 1 else 0,
            np.mean(colors[1:] != colors[:-1]) if len(gaps) else 0,
            min(1.0, 8 * sum(events[p] in "34" for p in notes) / len(notes)),
            np.mean(gaps < 0.35) if len(gaps) else 0,
            np.mean([roles[i] == "vocal" for i, k in notes]),
        ]
    )


def rating(chart, course, values):
    from types import SimpleNamespace

    if len(values) not in (6, 7) or any(type(x) is not int or not 1 <= x <= 5 for x in values):
        raise ValueError("1〜5の6項目、または大音符を含む7項目で評価してください")
    data = json.loads(chart.with_name("analysis.json").read_text("utf8"))
    if data.get("chart_sha256") and data["chart_sha256"] != signature(chart):
        raise ValueError("解析後に譜面が変更されています")
    # Ratings can be added to generated charts even when they contain tempo changes.
    rows = revisions.rows_of(chart, training=False).get(course, [])
    if len(rows) != len(data["bars"]):
        raise ValueError("小節数またはコースが違います")
    bars = []
    events = {}
    for i, b in enumerate(data["bars"]):
        r = rows[i]
        if len(r) != b["slots"]:
            raise ValueError("小節の分割数が違います")
        bars.append(
            SimpleNamespace(
                division=len(r),
                time=lambda k, b=b: b["start"] + 60 * data["meter"] * k / b["bpm"] / b["slots"],
            )
        )
        for k, c in enumerate(r):
            if c in "1234":
                events[i, k] = c
    if len(events) != data["courses"][course]["notes"]:
        raise ValueError("音符数が違います")
    roles = [""] * len(bars)
    for s in data["arrangement"]["phrases"]:
        roles[s["first"] - 1 : s["last"]] = [s["roles"].get(course, "")] * (s["last"] - s["first"] + 1)
    result = dict(
        kind="rating",
        course=course,
        chart=signature(chart),
        ratings=dict(zip(DETAIL_QUESTIONS, values)),
        traits=traits(events, bars, data["meter"], roles).tolist(),
    )
    if len(values) == 7:
        result["detail"] = nuance.context(data, rows)
    return result


def profile(records):
    # Only explicit likes influence the profile. Personal-best misses are diagnostic.
    out = {}
    pairwise = duels.fit(records)
    records = nuance.merge(records)
    for r in records:
        keys = set(r["ratings"])
        if keys - set(DETAIL_QUESTIONS) or (keys & set(QUESTIONS) and not keys.issuperset(QUESTIONS)):
            raise ValueError("全体6項目をそろえるか、区間や大音符のみを評価してください")
    for course in COURSES:
        unique = {
            r["chart"]: r for r in records if r.get("kind") == "rating" and r.get("course") == course
        }
        if not unique:
            continue
        local = nuance.fit(list(unique.values()))
        if local:
            out[course] = dict(samples=0, bias=[0.0] * len(METRICS), detail=local)
        weights = []
        features = []
        # Each question guides only relevant features. Replay desire informs all of them.
        importance = np.array(
            [
                [1, 1, 0, 0, 1, 2],
                [1, 0, 2, 1, 0, 2],
                [0, 2, 1, 0, 0, 2],
                [0, 1, 0, 2, 0, 2],
                [1, 0, 1, 0, 2, 2],
                [2, 0, 0, 1, 0, 2],
            ],
            float,
        )
        for r in unique.values():
            if not all(q in r["ratings"] for q in QUESTIONS):
                if not local:
                    raise ValueError("評価項目が不足しています")
                continue
            values = [r["ratings"][q] for q in QUESTIONS]
            if any(type(v) is not int or not 1 <= v <= 5 for v in values):
                raise ValueError("評価の範囲外です")
            weights.append(importance @ (np.array(values) - 3) / importance.sum(axis=1))
            features.append(r["traits"])
        if not weights:
            continue
        x = np.asarray(features)
        if (
            x.shape != (len(weights), len(METRICS))
            or not np.isfinite(x).all()
            or np.any((x < 0) | (x > 1))
        ):
            raise ValueError("評価データが不正です")
        shift = np.average(x, axis=0, weights=np.exp(weights)) - np.mean(x, axis=0)
        out.setdefault(course, {}).update(
            samples=len(weights), bias=np.clip(shift * 2, -0.35, 0.35).round(6).tolist()
        )
    for course, settings in pairwise.items():
        out.setdefault(course, dict(samples=0, bias=[0.0] * len(METRICS)))["duels"] = settings
    return out


def bias(path, course):
    if path is None:
        return np.zeros(len(METRICS))
    obj = json.loads(Path(path).read_text("utf8"))
    if course not in obj:
        return np.zeros(len(METRICS))
    values = obj[course]["bias"]
    if len(values) != len(METRICS) or not all(math.isfinite(v) and abs(v) <= 0.35 for v in values):
        raise ValueError("個人設定が不正です")
    return np.array(values)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--course", choices=COURSES, default="Oni")
    ap.add_argument("--chart", type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--rate", type=int, nargs="+", metavar="1-5")
    group.add_argument("--replay", type=Path)
    group.add_argument("--score", type=Path)
    group.add_argument("--fit", type=Path, nargs="+")
    ap.add_argument("--archive", type=Path, help="Save merged ratings for the next --fit")
    ap.add_argument("-o", type=Path, required=True)
    args = ap.parse_args()
    if args.fit:
        records = []
        for p in args.fit:
            group = json.loads(p.read_text("utf-8-sig"))
            records.extend(group if isinstance(group, list) else [group])
        records = nuance.merge(records) + duels.merge(records)
        result = profile(records)
        if not result:
            ap.error("主観評価が必要です")
        if args.archive:
            if args.o.exists() or args.o.resolve() == args.archive.resolve():
                ap.error("別の新規出力先を指定してください")
            with args.archive.open("x", encoding="utf8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)
    elif args.archive:
        ap.error("--archive は --fit と組み合わせます")
    elif args.score:
        result = score_report(args.course, args.score)
    elif not args.chart:
        ap.error("--chart が必要です")
    elif args.rate:
        result = rating(args.chart, args.course, args.rate)
    else:
        result = replay_report(args.chart, args.course, args.replay)
    with args.o.open("x", encoding="utf8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
