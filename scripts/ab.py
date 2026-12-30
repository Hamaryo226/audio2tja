"""Render two arrangements of the same recording for local, passage-level voting."""

import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import compare
import duels
import generate
import direction


def describe(info, rows, course):
    stats = info["courses"][course]
    roles = ["mix"] * len(rows)
    bars = [
        SimpleNamespace(division=len(row), hits=set(range(len(row))) - set(b["bridge_slots"]))
        for b, row in zip(info["bars"], rows, strict=True)
    ]
    for note in stats.get("evidence", []):
        roles[note["bar"] - 1] = note["role"]
    events = {(i, k): c for i, row in enumerate(rows) for k, c in enumerate(row) if c in "1234"}
    return duels.describe(events, bars, info["meter"], roles, 0, len(bars)).round(6).tolist()


def render(a, b, out):
    left, right = compare.load(a), compare.load(b)
    compare.check(left, right)
    first = left[0]
    if first["chart_sha256"] == right[0]["chart_sha256"]:
        raise ValueError("2案の譜面が同一です。別の作風を指定してください")
    data = dict(
        title=first["title"],
        meter=first["meter"],
        a=first["chart_sha256"],
        b=right[0]["chart_sha256"],
        starts=[x["start"] for x in first["bars"]] + [first["seconds"]],
        hot=first["gogo_ranges"],
        courses={},
    )
    raw, rate = generate.decode(a / ("song.ogg" if (a / "song.ogg").exists() else "song.wav"))
    for c in ("Edit", "Oni"):
        if c not in left[1]:
            continue
        if first["courses"][c]["level"] != right[0]["courses"][c]["level"]:
            raise ValueError("同じ★の譜面で比較してください")
        picks = [
            i + 1
            for i, (x, y) in enumerate(zip(left[1][c], right[1][c], strict=True))
            if compare.signature(x) != compare.signature(y)
        ]
        if not picks:
            continue
        block = dict(changed=picks, level=first["courses"][c]["level"])
        for label, (info, chart, _) in [("A", left), ("B", right)]:
            rows = chart[c]
            if len(rows) != len(info["bars"]):
                raise ValueError("小節数が一致しません")
            track = [
                (bar["start"] + 60 * info["meter"] * k / len(row) / bar["bpm"], code)
                for bar, row in zip(info["bars"], rows)
                for k, code in enumerate(row)
                if code in "1234"
            ]
            name = f"{label}-{c}.wav"
            generate.preview(out, raw, rate, track, name)
            block[label] = dict(track=name, rows=rows, features=describe(info, rows, c))
        data["courses"][c] = block
    if not data["courses"]:
        raise ValueError("おに・裏おにに差がありません")
    text = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).resolve().parents[1] / "assets/ab.html"
    (out / "ab.html").write_text(template.read_text("utf8").replace("@@DATA@@", text), encoding="utf8")
    compare.compare(a, b, out / "comparison.csv")


def create(target, *, audio=None, folders=None, focus="drums", style="technical", **options):
    target = target.resolve()
    if target.exists():
        raise FileExistsError("A/B出力先は新規フォルダにしてください")
    if bool(audio) == bool(folders):
        raise ValueError("音源か既存の2フォルダを指定してください")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "pair"
        stage.mkdir()
        if folders:
            a, b = folders
        else:
            a, b = stage / "A", stage / "B"
            generate.generate(audio, a, course="pair", **options)
            generate.generate(
                audio, b, course="pair", focus=focus, style=style, cache="require", **options
            )
        render(a, b, stage)
        stage.rename(target)
    return target / "ab.html"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audio", type=Path, nargs="?")
    cli.add_argument("--from-folders", type=Path, nargs=2)
    cli.add_argument("-o", required=True, type=Path)
    cli.add_argument(
        "--b-focus", choices=["auto", "vocal", "drums", "bass", "lead", "fx"], default="drums"
    )
    cli.add_argument("--b-style", choices=direction.STYLES, default="technical")
    cli.add_argument("--levels", default="8,9")
    cli.add_argument("--separation", choices=("auto", "demucs", "hpss", "off"), default="auto")
    cli.add_argument("--lyrics", choices=("auto", "whisper", "acoustic", "off"), default="auto")
    cli.add_argument("--bpm", type=float)
    cli.add_argument("--offset", type=float)
    cli.add_argument("--player", default="auto")
    args = cli.parse_args()
    try:
        oni, edit = map(int, args.levels.split(","))
        print(
            create(
                args.o,
                audio=args.audio,
                folders=args.from_folders,
                focus=args.b_focus,
                style=args.b_style,
                levels=dict(Oni=oni, Edit=edit),
                bpm=args.bpm,
                offset=args.offset,
                player=args.player,
                separation=args.separation,
                lyrics=args.lyrics,
            )
        )
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        cli.error(str(exc))
