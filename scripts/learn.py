"""Fit aggregate coefficients from local audio/chart pairs. No audio, titles or chart strings exported."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from analysis import extract
import preference


def decode(path):
    for encoding in ("utf-8-sig", "cp932", "utf-16"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeError:
            continue
    raise ValueError("encoding")


def charts(path):
    text = re.sub(r"//[^\n]*", "", decode(path))

    def field(name, block):
        v = re.search(r"(?im)^[ \t]*" + name + r"[ \t]*:[ \t]*([^\r\n]+)", block)
        return v[1].strip() if v else ""

    name = field("WAVE", text)
    if not name or "/" in name or "\\" in name or ":" in name or name in (".", ".."):
        return
    audio = path.with_name(name)
    if not audio.is_file() or audio.resolve().parent != path.resolve().parent:
        return
    bpm = float(field("BPM", text))
    offset = float(field("OFFSET", text) or "0")
    if not 60 <= bpm <= 260 or not np.isfinite(offset):
        return
    for chunk in re.split(r"(?im)^[ \t]*COURSE[ \t]*:", text)[1:]:
        co = chunk.partition("\n")[0].strip().upper()
        if co not in ("ONI", "3", "EDIT", "4"):
            continue
        level = int(field("LEVEL", chunk))
        if not 6 <= level <= 10:
            continue
        body = re.search(r"(?ims)^#START[ \t]*\n(.*?)^#END", chunk)
        if not body:
            continue
        data = measurements(body[1], bpm, -offset)
        if len(data) >= 12:
            yield audio, field("TITLE", text) or path.stem, level, co in ("EDIT", "4"), data


def measurements(body, bpm, now):
    """Use only whole 4/4 bars. Track timing across meter changes and reject ambiguous paths."""
    result = []
    buf = ""
    beats = 4
    hot = False
    roll = False
    skip = False
    for line in body.upper().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            command = line.split(maxsplit=1)
            key = command[0]
            arg = command[1] if len(command) > 1 else ""
            if key in ("#BRANCHSTART", "#DELAY", "#NEXTSONG", "#SUDDEN", "#START"):
                return []
            if key in ("#BPMCHANGE", "#MEASURE"):
                if buf:
                    return []
                if key == "#BPMCHANGE":
                    bpm = float(arg)
                else:
                    num, den = map(int, arg.split("/"))
                    beats = 4 * num / den
                if not 30 <= bpm <= 400 or not 0.01 < beats <= 64:
                    return []
            if key in ("#GOGOSTART", "#GOGOEND"):
                hot = key == "#GOGOSTART"
                if buf:
                    skip = True
            continue
        for c in line.replace(" ", "").replace("\t", ""):
            if c != ",":
                if c not in "0123456789ABCDEFG":
                    return []
                buf += c
                continue
            valid = beats == 4 and not roll and not skip
            target = np.zeros(16, dtype=int)
            for k, char in enumerate(buf):
                if char == "0":
                    continue
                if char not in "1234" or 16 * k % len(buf):
                    valid = False
                    if char in "5679":
                        roll = True
                    elif char == "8":
                        roll = False
                else:
                    target[k * 16 // len(buf)] = 1 if char in "13" else 2
            if valid:
                result.append((now, bpm, hot, target))
            now += beats * 60 / bpm
            buf = ""
            skip = False
    return result if not buf and not roll else []


def examples(f, level, edit, rows):
    start, bpm, hot, y = map(np.asarray, zip(*rows))
    times = start[:, None] + (15 / bpm[:, None]) * np.arange(16)
    x = preference.design(f, times, bpm, level, edit, hot)
    active = (times >= 0) & (times < f.duration) & (x[:, :, 11] > 0.025)
    played = y > 0
    # Do not interpret deleted measures and long rests as ordinary consecutive strokes.
    adjacent = np.diff(start) - 240 / bpm[:-1]
    right = np.roll(played, -1, axis=1)
    right[:, -1] = np.r_[played[1:, 0] & (abs(adjacent) < 0.001), False]
    left = np.roll(played, 1, axis=1)
    left[:, 0] = np.r_[False, right[:-1, -1] & played[:-1, -1]]
    src, rep = preference.recurrence(x)
    shared = (y == y[src]).all(axis=1)
    valid = (src < np.arange(len(src))) & (played.sum(axis=1) >= 4) & (played[src].sum(axis=1) >= 4)

    def sample(labels, mask, matrix=x):
        return matrix[mask].astype("float32"), labels[mask].astype("float32")

    return dict(
        play=sample(played, active),
        don=sample(y == 1, active & played),
        burst=sample(right & ~left, active & played),
        repeat=sample(shared, valid, rep),
    )


def fit(x, y, w):
    beta = np.zeros(x.shape[1])
    reg = np.eye(len(beta)) * w.sum() * 0.0015
    reg[0, 0] = 0.0001
    for _ in range(16):
        p = preference.predict(x, beta)
        h = x.T @ (x * (w * p * (1 - p))[:, None]) + reg
        step = np.linalg.solve(h, x.T @ (w * (y - p)) - reg @ beta)
        beta += step
        if max(abs(step)) < 1e-6 and np.isfinite(beta).all():
            return beta
    raise ValueError("係数が収束しませんでした")


def train(data):
    weights = {}
    scores = {}
    for key in ("play", "don", "burst", "repeat"):

        def pool(test):
            pairs = [
                (
                    d[key][0],
                    d[key][1],
                    np.full(len(d[key][1]), (1 if test or not fav else 3) / len(d[key][1])),
                )
                for held, fav, d in data
                if test == held and len(d[key][1])
            ]
            if not pairs:
                raise ValueError("学習用・検証用の両方に有効な譜面が必要です")
            return [np.concatenate(a).astype(float) for a in zip(*pairs)]

        x, y, w = pool(False)
        if len(np.unique(y)) < 2:
            raise ValueError("学習対象の種類が不足しています")
        z, t, u = pool(True)
        coef = fit(x, y, w)
        baseline = 5 if key == "repeat" else 11
        simple = fit(x[:, :baseline], y, w)

        def loss(p):
            return round(float(np.average((p - t) ** 2, weights=u)), 6)

        scores[key] = dict(
            train=len(y),
            test=len(t),
            constant=loss(np.average(y, weights=w)),
            grid=loss(preference.predict(z[:, :baseline], simple)),
            audio=loss(preference.predict(z, coef)),
        )
        weights[key] = coef.round(8).tolist()
    return weights, scores


def collect(roots, limit):
    data = []
    skipped = 0
    seen = set()
    titles = set()
    songs = 0
    heldout = 0
    personal = 0
    for root, fav in roots:
        grouped = {}
        for p in sorted(root.rglob("*.tja")):
            if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
                continue
            try:
                records = list(charts(p))
            except (ValueError, ZeroDivisionError, OSError):
                records = []
            if not records:
                skipped += 1
                continue
            title = records[0][1].casefold()
            if title not in titles:
                grouped.setdefault(title, records)

        def key(t):
            return hashlib.sha256(t.encode()).hexdigest()

        picked = 0
        for title in sorted(grouped, key=key):
            if not fav and picked >= limit:
                break
            records = grouped[title]
            try:
                a, sr = sf.read(records[0][0], dtype="float32", always_2d=True)
                sig = hashlib.sha256(a.tobytes()).digest()
                if sig in seen:
                    continue
                f = extract(a, sr)
            except (OSError, ValueError, sf.LibsndfileError):
                skipped += 1
                continue
            seen.add(sig)
            titles.add(title)
            held = picked % 5 == 0
            for _, _, level, edit, rows in records:
                data.append((held, fav, examples(f, level, edit, rows)))
            songs += 1
            picked += 1
            heldout += held
            personal += fav
        print("songs processed", songs, flush=True)
    return data, dict(
        songs=songs,
        personal=personal,
        train_songs=songs - heldout,
        test_songs=heldout,
        train_courses=sum(not h for h, _, _ in data),
        test_courses=sum(h for h, _, _ in data),
        excluded_files=skipped,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--favorites", type=Path)
    parser.add_argument("--library", type=Path, action="append", default=[])
    parser.add_argument("--limit", type=int, default=16, help="Max songs per library folder")
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    roots = ([(args.favorites, True)] if args.favorites else []) + [(p, False) for p in args.library]
    if not roots or any(not p.is_dir() for p, _ in roots) or args.o.exists() or args.limit < 1:
        parser.error("既存の譜面フォルダと未使用の出力先を指定してください")
    data, sample = collect(roots, args.limit)
    if sample["train_songs"] < 5 or sample["test_songs"] < 1:
        parser.error("比較できる曲数が不足しています")
    weights, scores = train(data)
    doc = dict(
        features=preference.FIELDS,
        repeat_features=preference.REPEAT,
        weights=weights,
        sample=sample,
        validation=scores,
    )
    args.o.parent.mkdir(parents=True, exist_ok=True)
    with args.o.open("x", encoding="utf8") as dst:
        json.dump(doc, dst, ensure_ascii=False, indent=2)
    print(sample, scores)


if __name__ == "__main__":
    main()
