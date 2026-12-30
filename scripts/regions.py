"""Match only explicitly reviewed local arrangements of the very same recording."""

import json
from pathlib import Path
import coach
import revisions


def link(archive, roots):
    """Keep only location references for marked charts. Do not store notes or memos."""
    items = json.loads(Path(archive).read_text("utf-8-sig"))
    if not isinstance(items, list):
        raise ValueError("評価履歴は配列で指定してください")
    by_hash = {v["chart"] for v in items if v.get("kind") == "rating" and v.get("marks")}
    sources = {}
    for folder in roots:
        root = Path(folder).resolve(strict=True)
        for chart in root.rglob("chart.tja"):
            if not chart.resolve().is_relative_to(root):
                continue
            key = coach.signature(chart)
            if key not in by_hash:
                continue
            wave = chart.with_name("song.ogg")
            if not wave.is_file():
                wave = chart.with_name("song.wav")
            if not wave.is_file() or not wave.resolve().is_relative_to(root):
                continue
            sources[key] = (coach.signature(wave), str(chart.resolve()))
    out = {}
    for rec in items:
        if rec.get("kind") != "rating" or not rec.get("marks") or rec["chart"] not in sources:
            continue
        sound, path = sources[rec["chart"]]
        out.setdefault(sound, []).append(
            dict(
                chart=rec["chart"],
                path=path,
                course=rec["course"],
                marks=[
                    {k: m[k] for k in ("first", "last", "vote", "axis")}
                    for m in rec["marks"]
                    if "slot" not in m
                ],
            )
        )
    return out


def for_audio(index, path, bars, meter, levels):
    if not index:
        return {}
    results = {}
    for rec in index.get(coach.signature(path), []):
        course = rec["course"]
        if course not in levels:
            continue
        chart = Path(rec["path"])
        if not chart.is_file() or coach.signature(chart) != rec["chart"]:
            continue
        analysis = chart.with_name("analysis.json")
        if not analysis.is_file():
            continue
        d = json.loads(analysis.read_text("utf8"))
        if (
            d.get("chart_sha256") != rec["chart"]
            or d["meter"] != meter
            or d["courses"][course]["level"] != levels[course]
        ):
            continue
        rows = revisions.rows_of(chart, training=False)[course]
        for mark in rec["marks"]:
            if mark["axis"] not in ("sync", "patterns", "space"):
                continue
            for i in range(max(0, mark["first"] - 1), min(mark["last"], len(bars))):
                if not 0 <= i < min(len(bars), len(d["bars"]), len(rows)):
                    continue
                b = bars[i]
                old = d["bars"][i]
                if (
                    abs(b.start - old["start"]) > 0.002
                    or abs(60 * meter / b.length - old["bpm"]) > 0.002
                ):
                    continue
                value = rows[i] if mark["vote"] == "like" else mark["axis"]
                results.setdefault(course, {})[i] = value
    return results


def preserve(events, bars, guide, rolls, marked, duration):
    occupied = [(bars[i].time(k), bars[u].time(z)) for (i, k), (u, z), _, _ in rolls]
    for i, row in guide.approved.items():
        b = bars[i]
        keys = [(i, k * b.division // len(row)) for k, c in enumerate(row) if c in "1234"]
        if (
            not keys
            or set(row) - set("01234")
            or any(k * b.division % len(row) for k, c in enumerate(row) if c != "0")
        ):
            guide.report["skipped_bars"].append(i + 1)
            continue
        if any(
            not 0 <= b.time(k) < duration or any(a - 0.135 < b.time(k) < z + 0.135 for a, z in occupied)
            for _, k in keys
        ):
            guide.report["skipped_bars"].append(i + 1)
            continue
        for k in range(b.division):
            events.pop((i, k), None)
            marked.add((i, k))
        for _, k in keys:
            events[i, k] = row[k * len(row) // b.division]
        guide.report["kept_bars"].append(i + 1)
