"""Optional context for phrase feedback and individual accent placement, separate from 6-axis ratings."""

from pathlib import Path
import json
import numpy as np

AXES = ("sync", "colors", "patterns", "space", "big", "chorus")
FEATURES = ("density", "switches", "quick", "tight", "rest", "unsupported")
ACCENTS = ("downbeat", "onbeat", "rim", "room_before", "room_after", "gogo")
RELATED = {
    "sync": (2, 3, 5),
    "colors": (1,),
    "patterns": (1, 2, 3),
    "space": (0, 4),
    "chorus": (0, 1, 2, 4, 5),
}


def passage(events, bars, meter, first, stop):
    """Mean of per-measure descriptors; blank measures are meaningful rests."""
    groups = [[] for _ in range(first, stop)]
    for i, k in events:
        if first <= i < stop:
            groups[i - first].append(k)
    rows = []
    for i, slots in enumerate(groups, first):
        b = bars[i]
        if not slots:
            rows.append([0, 0, 0, 0, 1, 0])
            continue
        ks = np.array(sorted(slots))
        beats = ks * meter / b.division
        gaps = np.diff(beats)
        rim = np.array([events[i, k] in "24" for k in ks])
        rows.append(
            [
                min(len(ks) / (4 * meter), 1),
                np.mean(rim[1:] != rim[:-1]) if len(gaps) else 0,
                np.mean(gaps <= 0.25001) if len(gaps) else 0,
                min(1, np.sum(gaps < 0.21) / 2),
                min(1, max(np.diff(np.r_[0, beats, meter])) / 2),
                sum(int(k) not in b.hits for k in ks) / len(ks),
            ]
        )
    return np.array(rows, float)


def accent(k, division, meter, code, before, after, hot):
    return np.array(
        [k == 0, k * meter % division == 0, code in "24", min(before, 1), min(after, 1), hot], float
    )


def context(data, rows):
    from types import SimpleNamespace

    bars = []
    events = {}
    big = []
    times = []
    for i, bar in enumerate(data["bars"]):
        r = rows[i]
        div = len(r)
        bars.append(SimpleNamespace(division=div, hits=set(range(div)) - set(bar["bridge_slots"])))
        for k, c in enumerate(r):
            if c in "1234":
                events[i, k] = c
                times.append(bar["start"] + 60 * data["meter"] * k / bar["bpm"] / div)
    for j, ((i, k), code) in enumerate(events.items()):
        if code not in "34":
            continue
        beat = 60 / data["bars"][i]["bpm"]
        before = (times[j] - times[j - 1]) / beat if j else 1.0
        after = (times[j + 1] - times[j]) / beat if j + 1 < len(times) else 1.0
        x = accent(
            k,
            bars[i].division,
            data["meter"],
            code,
            before,
            after,
            any(a <= i + 1 <= b for a, b in data["gogo_ranges"]),
        )
        big.append(
            dict(bar=i + 1, slot=k, code=code, time=round(times[j], 4), values=x.round(5).tolist())
        )
    return dict(bars=passage(events, bars, data["meter"], 0, len(bars)).round(5).tolist(), accents=big)


def vector(raw):
    x = np.asarray(raw, float)
    if x.shape != (6,) or not np.all(np.isfinite(x) & (x >= 0) & (x <= 1)):
        raise ValueError("評価の特徴量が不正です")
    return x


def validate(rec):
    if "detail" not in rec:
        return
    info = rec["detail"]
    rows = info.get("bars", [])
    if not rows:
        raise ValueError("区間の特徴量がありません")
    for row in rows:
        vector(row)
    ids = set()
    for entry in info.get("accents", []):
        vector(entry["values"])
        key = entry["bar"], entry["slot"]
        if (
            not all(type(k) is int for k in key)
            or not 1 <= key[0] <= len(rows)
            or key[1] < 0
            or key in ids
            or entry["code"] not in ("3", "4")
        ):
            raise ValueError("大音符の位置が不正です")
        ids.add(key)
    if rec.get("amount") not in (None, "less", "right", "more"):
        raise ValueError("大音符の量が不正です")
    for item in rec.get("marks", []):
        first, last = item["first"], item["last"]
        if type(first) is not int or type(last) is not int or not 1 <= first <= last <= len(rows):
            raise ValueError("小節範囲が不正です")
        if item["axis"] not in AXES or item["vote"] not in ("like", "issue"):
            raise ValueError("区間の評価が不正です")
        if "slot" in item and (
            first != last or item["axis"] != "big" or (first, item["slot"]) not in ids
        ):
            raise ValueError("該当する大音符がありません")
        if not isinstance(item.get("memo", ""), str) or len(item.get("memo", "")) > 240:
            raise ValueError("メモが長すぎます")


def merge(records):
    """A follow-up note about one bar should not erase earlier ratings."""
    unique = {}
    for r in records:
        if r.get("kind") != "rating" or r.get("course") not in ("Oni", "Edit"):
            continue
        validate(r)
        key = r["chart"], r["course"]
        a = unique.get(key, {})
        if a and "detail" in a and "detail" in r and a["detail"] != r["detail"]:
            raise ValueError("同じ譜面の解析情報が一致しません")
        votes = {
            (m["first"], m["last"], m["axis"], m.get("slot")): m
            for src in (a, r)
            for m in src.get("marks", [])
        }
        joined = {**a, **r, "ratings": {**a.get("ratings", {}), **r["ratings"]}}
        if "detail" in joined:
            validate(joined)
        if votes:
            joined["marks"] = list(votes.values())
        if any(type(v) is not int or not 1 <= v <= 5 for v in joined["ratings"].values()):
            raise ValueError("評価の範囲外です")
        if (votes or r.get("amount") or "big" in r["ratings"]) and "detail" not in joined:
            raise ValueError("評価の特徴量がありません")
        if not votes and not joined.get("amount") and not joined["ratings"]:
            raise ValueError("評価を入力してください")
        unique[key] = joined
    return list(unique.values())


def fit(records):
    groups = {"intro": [], "body": [], "chorus": []}
    accents = []
    amount = []
    scores = []
    labels = {}
    for rec in records:
        info = rec.get("detail")
        if not info:
            continue
        rows = np.array(info["bars"])
        big = info.get("accents", [])
        if rec.get("amount"):
            amount.append({"less": -1, "right": 0, "more": 1}[rec["amount"]])
        if "big" in rec["ratings"]:
            grade = rec["ratings"]["big"]
            scores.append(grade)
            if big:
                x = np.mean([vector(e["values"]) for e in big], axis=0)
                accents.append((grade - 3) / 2 * (x - 0.5))
        for mark in rec.get("marks", []):
            axis = mark["axis"]
            sign = 1 if mark["vote"] == "like" else -1
            stat = labels.setdefault(axis, dict(like=0, issue=0))
            stat[mark["vote"]] += 1
            a, z = mark["first"], mark["last"]
            if axis == "big":
                selected = [
                    e
                    for e in big
                    if a <= e["bar"] <= z and ("slot" not in mark or mark["slot"] == e["slot"])
                ]
                if selected:
                    accents.append(
                        sign * (np.mean([vector(e["values"]) for e in selected], axis=0) - 0.5)
                    )
                continue
            group = "chorus" if axis == "chorus" else ("intro" if a == 1 else "body")
            delta = rows[a - 1 : z].mean(0) - rows.mean(0)
            score = np.zeros(len(FEATURES))
            cols = list(RELATED[axis])
            score[cols] = sign * delta[cols]
            # A timing complaint is never a preference for unsupported filler notes.
            if axis == "sync":
                score[5] = min(0, score[5])
                if sign < 0:
                    score[2:4] = np.minimum(0, score[2:4])
            groups[group].append(score)
    if not labels and not amount and not scores:
        return {}

    def pooled(values):
        return (np.sum(values, axis=0) / (len(values) + 2) if values else np.zeros(6)).round(6).tolist()

    return dict(
        marks=labels,
        big_scores=len(scores),
        big_mean=round(float(np.mean(scores)), 3) if scores else None,
        quantity=round(sum(amount) / (len(amount) + 1), 5),
        placement=pooled(accents),
        sections={k: pooled(v) for k, v in groups.items()},
    )


def settings(path, course):
    if path is None:
        return {}
    d = json.loads(Path(path).read_text("utf8")).get(course, {}).get("detail", {})
    if d:
        if not abs(d["quantity"]) <= 1:
            raise ValueError("大音符の量が不正です")
        for item in [d["placement"], *[d["sections"][key] for key in ("intro", "body", "chorus")]]:
            a = np.asarray(item, float)
            if a.shape != (6,) or not np.all(np.abs(a) <= 1):
                raise ValueError("個人設定が不正です")
    return d


def accent_bonus(options, x):
    if not options:
        return 0.0
    return float(
        np.clip(0.1 * options["quantity"] + 0.32 * np.dot(options["placement"], x - 0.5), -0.16, 0.16)
    )


def phrase_bonus(options, events, bars, meter, start, stop, hot):
    if not options:
        return 0.0
    weights = np.array(options["sections"]["intro" if start == 0 else "body"], float)
    if hot:
        weights += options["sections"]["chorus"]
    if not np.any(weights):
        return 0.0
    x = passage(events, bars, meter, start, stop).mean(0)
    return float(np.clip(0.32 * np.dot(weights, x), -0.08, 0.08))
