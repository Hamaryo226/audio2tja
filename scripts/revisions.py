"""Learn bounded editorial corrections from pairs sharing audio, clock and course."""

import argparse
import json
import hashlib
from pathlib import Path
from functools import lru_cache
import re
import numpy as np
from analysis import extract, FPS
import soundfile as sf

DEFAULT = Path(__file__).resolve().parents[1] / "references" / "edits.json"
FIELDS = (
    "bias",
    "edit",
    "level",
    "beat",
    "eighth",
    "downbeat",
    "hot",
    "edge",
    "release",
    "energy",
    "onset",
    "low",
    "bright",
    "left",
    "right",
    "played",
    "don",
    "large",
    "cluster",
)
TASKS = ("presence", "surface", "size")


def rows_of(path, *, training=True, include_padding=False):
    text = path.read_text("cp932")
    if re.search(r"(?im)^#(?:DELAY|BRANCH)", text) or (
        training and re.search(r"(?im)^#(?:MEASURE|BPMCHANGE)", text)
    ):
        raise ValueError("固定BPMの4拍子に対応します")
    data = {}
    for section in text.split("COURSE:")[1:]:
        name = section.partition("\n")[0].strip()
        if (
            name not in ("Easy", "Normal", "Hard", "Oni", "Edit")
            or name in data
            or section.count("#START") != 1
            or section.count("#END") != 1
        ):
            raise ValueError("生成したコースを指定してください")
        body = [r.strip() for r in section.split("#START")[1].split("#END")[0].splitlines() if r.strip()]
        # chart_text appends a sentinel for the engine after a terminal gogo.
        # It has a chip index but no corresponding analyzed measure.
        if not include_padding and body[-2:] == ["#GOGOEND", "0,"] and "#GOGOSTART" in body:
            body.pop()
        lines = [r for r in body if not r.startswith("#")]
        rows = [r[:-1] for r in lines]
        if (
            not rows
            or any(not r.endswith(",") for r in lines)
            or any(not r or (training and 48 % len(r)) or set(r) - set("012345678") for r in rows)
        ):
            raise ValueError("生成器の出力形式に対応した譜面を指定してください")
        data[name] = rows
    return data


def load_pair(path):
    p = path.with_name("analysis.json")
    meta = json.loads(p.read_text("utf8"))
    text = path.read_text("cp932")

    def field(key):
        return next(
            line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith(key + ":")
        )

    wave = field("WAVE")
    if any(c in wave for c in ("/", "\\", ":")) or not wave:
        raise ValueError("WAVE")
    sound = path.with_name(wave)
    if sound.resolve().parent != path.resolve().parent:
        raise ValueError("WAVE")
    if (
        float(field("BPM")) != meta["bpm"]
        or float(field("OFFSET")) != meta["offset"]
        or meta["meter"] != 4
    ):
        raise ValueError("譜面と解析結果の時刻が違います")
    return meta, rows_of(path), sound


def features(f, bars, events, level, edit, hot):
    xs = []
    keys = []
    if not len(f.times) or not any(b.hits for b in bars):
        return keys, np.zeros((0, len(FIELDS)))
    for i, b in enumerate(bars):
        if b.division != 16:
            continue
        for k in range(16):
            t = b.time(k)
            if not 0 <= t < f.duration:
                continue
            at = int(np.searchsorted(f.times, t))
            j = min(max(0, at - 1), len(f.times) - 1)
            if at < len(f.times) and abs(f.times[at] - t) < abs(f.times[j] - t):
                j = at
            gain = max(0.0, 1 - abs(f.times[j] - t) / 0.048)
            low, mid, lead, air = f.bands[j] * gain
            code = events.get((i, k), "0")
            left = (i, k - 1) in events
            right = (i, k + 1) in events
            energy = f.energy[min(len(f.energy) - 1, round(t * FPS))]
            xs.append(
                [
                    1,
                    edit,
                    (level - 8) * 0.5,
                    k % 4 == 0,
                    k % 4 == 2,
                    k == 0,
                    hot[i],
                    t < 5 or f.duration - t < 5,
                    k >= 12,
                    energy,
                    f.strength[j] * gain,
                    low,
                    max(lead, air),
                    left,
                    right,
                    code != "0",
                    code in "13",
                    code in "34",
                    left and right,
                ]
            )
            keys.append((i, k))
    return keys, np.asarray(xs, dtype=float).reshape(-1, len(FIELDS))


def dataset(first, second):
    import arrange

    a, old, wav = load_pair(first)
    b, new, sound = load_pair(second)
    if any(a[k] != b[k] for k in ("bpm", "offset", "gogo_ranges", "title")) or old.keys() != new.keys():
        raise ValueError("初稿と完成版の条件が異なります")
    signature = hashlib.sha256(wav.read_bytes()).digest()
    if signature != hashlib.sha256(sound.read_bytes()).digest():
        raise ValueError("音源が違います")
    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    f = extract(audio, sr)
    n = len(a["bars"])
    edges = np.arange(n + 1) * 240 / a["bpm"] - a["offset"]
    bars = arrange.analyze_bars(f, edges, 4)
    hot = [any(start <= i + 1 <= end for start, end in a["gogo_ranges"]) for i in range(n)]
    pairs = []
    for course in old:
        if course not in ("Oni", "Edit"):
            continue
        level = a["courses"][course]["level"]
        if (
            level != b["courses"][course]["level"]
            or len(old[course]) != len(new[course])
            or len(old[course]) < n
            or len(b["bars"]) != n
        ):
            raise ValueError("難易度または小節数が違います")

        def events(rows):
            return {
                (i, k): c
                for i, row in enumerate(rows[:n])
                if len(row) == 16
                for k, c in enumerate(row)
                if c in "1234"
            }

        u, v = events(old[course]), events(new[course])
        keys, x = features(f, bars, u, level, course == "Edit", hot)
        valid = np.array(
            [
                all(len(r) == 16 and not set(r) & set("5678") for r in [old[course][i], new[course][i]])
                for i, k in keys
            ]
        )
        if not valid.any():
            continue
        labels = []
        for key in keys:
            before, after = u.get(key, "0"), v.get(key, "0")
            same = key in u and key in v
            labels.append(
                [
                    int(key in v) - int(key in u),
                    int(after in "13") - int(before in "13") if same else np.nan,
                    int(after in "34") - int(before in "34") if same else np.nan,
                ]
            )
        pairs.append((x[valid], np.array(labels)[valid]))
    if not pairs:
        raise ValueError("比較可能な小節がありません")
    return signature, tuple(np.concatenate(xs) for xs in zip(*pairs))


def fit(pairs):
    x, y = (np.concatenate(z) for z in zip(*pairs))
    out = {}
    for j, key in enumerate(TASKS):
        use = np.isfinite(y[:, j])
        a = x[use]
        b = y[use, j]
        # A small, directional correction, not a replacement for musical evidence.
        out[key] = np.linalg.solve(a.T @ a + np.eye(x.shape[1]) * max(10, len(a) * 0.007), a.T @ b)
    return out


def train(pairs):
    if len(pairs) < 3:
        raise ValueError("3曲以上の異なる曲が必要です")
    error = {k: [] for k in TASKS}
    for i, (x, y) in enumerate(pairs):
        coef = fit(pairs[:i] + pairs[i + 1 :])
        for j, key in enumerate(TASKS):
            true = y[:, j]
            use = np.isfinite(true)
            if not use.any():
                continue
            error[key].append((np.mean(true[use] ** 2), np.mean((true[use] - x[use] @ coef[key]) ** 2)))
    final = fit(pairs)
    result = {"fields": FIELDS, "songs": len(pairs), "validation": {}, "coefficients": {}}
    for key in TASKS:
        if not error[key]:
            raise ValueError("有効な打点がありません")
        baseline, value = np.mean(error[key], axis=0)
        result["validation"][key] = dict(
            unchanged=round(float(baseline), 7), predicted=round(float(value), 7)
        )
        result["coefficients"][key] = (
            (final[key] if value < baseline else final[key] * 0).round(8).tolist()
        )
    return result


@lru_cache(maxsize=4)
def model(path):
    if path is None:
        return None
    d = json.loads(Path(path).read_text("utf8"))
    if d.get("fields") != list(FIELDS):
        raise ValueError("差分係数の形式が不正です")
    co = np.array([d["coefficients"][k] for k in TASKS], float)
    if co.shape != (3, len(FIELDS)) or not np.isfinite(co).all() or abs(co).max() > 2:
        raise ValueError("差分係数が不正です")
    return co


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("draft", type=Path)
    ap.add_argument("finished", type=Path)
    ap.add_argument("-o", required=True, type=Path)
    args = ap.parse_args()
    by_title = {}
    for p in args.finished.rglob("*.tja"):
        if not p.with_name("analysis.json").is_file():
            continue
        title = load_pair(p)[0]["title"]
        if title in by_title:
            raise ValueError("完成版の曲名が重複しています")
        by_title[title] = p
    data = {}
    for p in sorted(args.draft.rglob("*.tja")):
        if not p.with_name("analysis.json").is_file():
            continue
        title = load_pair(p)[0]["title"]
        if title in by_title:
            sig, pair = dataset(p, by_title[title])
            data[sig] = pair
    result = train(list(data.values()))
    with args.o.open("x", encoding="utf8") as target:
        json.dump(result, target, indent=2)
    print(result["songs"], result["validation"])


if __name__ == "__main__":
    main()
