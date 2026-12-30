"""Compare checked audio2tja outputs without recomputing audio analysis."""

import argparse
import csv
import json
from pathlib import Path

import coach
import revisions


def load(folder):
    info = json.loads((folder / "analysis.json").read_text("utf8"))
    chart = folder / "chart.tja"
    if coach.signature(chart) != info["chart_sha256"]:
        raise ValueError("TJAと解析記録が一致しません")
    wave = folder / ("song.ogg" if (folder / "song.ogg").is_file() else "song.wav")
    rows = revisions.rows_of(chart, training=False)
    if set(rows) != set(info["courses"]) or any(len(r) != len(info["bars"]) for r in rows.values()):
        raise ValueError("コースまたは小節数が一致しません")
    return info, rows, coach.signature(wave)


def check(left, right, legacy=False):
    a, x, h = left
    b, y, k = right
    if h != k or a["meter"] != b["meter"] or len(a["bars"]) != len(b["bars"]):
        raise ValueError("同じ音源・拍子・小節数の出力を指定してください")
    if any((p["start"], p["bpm"]) != (q["start"], q["bpm"]) for p, q in zip(a["bars"], b["bars"])):
        raise ValueError("小節頭またはBPMが異なります")
    digest = a.get("audio_cache", {}).get("features")
    shared = bool(digest and digest == b.get("audio_cache", {}).get("features"))
    if not shared and not legacy:
        raise ValueError("解析結果が異なります。--cache require で再生成してください")
    if set(x) != set(y):
        raise ValueError("比較するコースが異なります")
    return shared


def signature(row):
    return [(i * 48 // len(row), v) for i, v in enumerate(row) if v != "0"]


def records(left, right, legacy=False):
    shared = check(left, right, legacy)
    a, x, _ = left
    b, y, _ = right
    for c, rows in x.items():
        changed = [i + 1 for i, (p, q) in enumerate(zip(rows, y[c])) if signature(p) != signature(q)]
        row = {
            "course": c,
            "same_features": shared,
            "changed_bars": len(changed),
            "bars": " ".join(map(str, changed)),
        }
        for name, info in (("A", a), ("B", b)):
            st = info["courses"][c]
            decision = info["arrangement"].get("rhythm_comparison", {})
            local = decision.get("local", {}).get(c, {})
            row[name + "_rhythm"] = decision.get("choice")
            plan = decision.get("planning", {})
            row[name + "_phrase_selected"] = plan.get("selected")
            row[name + "_phrase_reasons"] = " / ".join(plan.get("reasons", []))
            if plan.get("selected"):
                detail = plan["courses"].get(c, {})
            else:
                detail = {}
            for key in ("timing_bars", "voicing_bars"):
                row[name + "_phrase_" + key] = " ".join(map(str, detail.get(key, [])))
            row[name + "_whole_reasons"] = " / ".join(decision.get("reasons", []))
            row[name + "_recovered_bars"] = " ".join(
                map(str, sorted({r["bar"] for r in local.get("accepted", [])}))
            )
            row[name + "_timing_cost"] = decision.get("final")
            peak = (
                ((st.get("knowledge") or {}).get("phrase_color") or {}).get("peaks", {}).get("after", {})
            )
            for key in (
                "level",
                "notes",
                "density",
                "peak4",
                "bridges",
                "max16",
                "rim_pct",
                "big_pct",
                "mixed16_pct",
            ):
                row[name + "_" + key] = st.get(key)
            row[name + "_peak_moves_2s"] = peak.get("moves", {}).get("2")
            row[name + "_busy_seconds"] = peak.get("busy_seconds")
            for style in ("alternate", "lead"):
                row[name + "_" + style] = st.get("sticking", {}).get(style, {}).get("pressure")
            row[name + "_weak"] = st.get("alignment", {}).get("weak")
            row[name + "_missed"] = st.get("alignment", {}).get("missed")
            row[name + "_estimated_level"] = st.get("difficulty_estimate", {}).get("level")
        yield row


def compare(a, b, out, legacy=False):
    def pairs(folder):
        if (folder / "chart.tja").is_file():
            return {Path(".")}
        return {
            p.parent.relative_to(folder)
            for p in folder.rglob("chart.tja")
            if p.with_name("analysis.json").is_file()
        }

    names = pairs(a)
    if not names or names != pairs(b):
        raise ValueError("比較できる出力セットが一致しません")
    result = []
    for path in sorted(names):
        name = path.as_posix()
        if name.lstrip().startswith(("=", "-", "+", "@")):
            name = "'" + name
        result.extend(dict(folder=name, **r) for r in records(load(a / path), load(b / path), legacy))
    with out.open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, result[0].keys())
        writer.writeheader()
        writer.writerows(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    parser.add_argument(
        "--allow-unmatched-features",
        action="store_true",
        help="Allow older outputs without an identical feature digest; mark rows as unverified",
    )
    args = parser.parse_args()
    try:
        print(len(compare(args.a, args.b, args.o, args.allow_unmatched_features)), "courses")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
