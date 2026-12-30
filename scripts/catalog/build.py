"""Build a local, offline, aggregate-only reference library from user-supplied TJA files."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import quantiles
from fractions import Fraction
import argparse
import csv
import json
from tja import collect, NAMES
from patterns import GRID, summarize, compare, pct, rnd, mid, family, name

FIELDS = """title 曲名
course コース
level ★
route 分岐経路
bpm 開始BPM
tempo_min 最低BPM
tempo_max 最高BPM
note_bpm 判定音符のBPM中央値
notes 判定音符数
bars 記譜小節数
duration 初打〜終打秒
density 平均打/秒
peak4 4秒ピーク打/秒
rim_pct 縁率%
big 大音符数
big_pct 大音符率%
big_rim_pct 大音符の縁率%
big_head_pct 大音符の小節頭率%
big_onbeat_pct 大音符の拍頭率%
big_near128_pct 大音符の隣接128ms未満率%
big_nearest_ms 大音符の近い側の間隔中央値ms
big_echo_pct 隣の大音符まで1秒未満率%
drumrolls 連打数
balloons 風船数
kusudama くす玉数
roll_seconds 連打類の合計秒
after_roll_ms 連打類終了から次の音符までの中央値ms
eighth_pct 8分間隔%
sixteenth_pct 16分間隔%
twelfth_pct 12分間隔%
twentyfourth_pct 24分間隔%
thirtysecond_pct 32分間隔%
fortyeighth_pct 48分間隔%
rapid_switch 12・16・24分間の直接切替数
fast_switch100 直接切替/100打
rest375_pct 375ms以上の間隔%
change_pct 打面切替率%
quick_moves100 交互時の同手270ms未満打面移動/100打
reverse_pct 16分3打以上の逆手入り率%
n16 16分の塊
pair16 16分2打
triple16 16分3打
four16 16分4打
five16 16分5打
seven16 16分7打
long16 16分5打以上
over10 16分11打以上
max16 最長16分
even_pct 16分の偶数打率%
mixed_pct 16分の複合率%
cross_pct 16分の小節またぎ率%
triple_upbeat_pct 16分3打の8分裏入り率%
triple_downbeat_pct 16分3打の拍頭着地率%
triple_resolve_pct 16分3打の先頭2打同色で末尾切替率%
triple_types 16分3打の配色数
triple_kdk カドカ回数
triple_kdk_pct 16分3打中カドカ%
triple_ddk ドドカ回数
triple_kkd カカド回数
triple_mono 16分単色3打回数
triple_entropy 16分3打の配色エントロピーbit
triple_10 16分3打10組の期待種類数
starts_off_pair_pct 16分2打の8分裏入り率%
pair_streak 小節頭2打の最長連続小節数
links 8分でつなぐ組数
link_types 8分でつなぐ打数の組合せ数
link_20 つなぎ20組の期待種類数
n12 12分の塊
max12 最長12分
n24 24分の塊
max24 最長24分
n32 32分の塊
max32 最長32分
n48 48分の塊
max48 最長48分
windows 有効な2拍区間数
rhythm_types 2拍リズムの種類数
color_types 2拍配色込みの種類数
rhythm_40 2拍40区間のリズム期待種類数
color_40 2拍40区間の配色込み期待種類数
color_entropy 2拍配色込みエントロピーbit
blocks 比較可能な4拍区間数
repeat_rhythm_pct 4拍リズム再現率%
repeat_color_pct 4拍配色込み再現率%
tail_change_pct 前半2拍共通・後半変化率%
consecutive_pct 4拍直後の同配色再現率%
hot_note_pct ゴーゴー内音符率%
hot16_pct ゴーゴー内16分間隔%
cold16_pct 通常区間の16分間隔%
hot_rim_pct ゴーゴー内縁率%
cold_rim_pct 通常区間の縁率%
head_don_pct 小節頭の面率%
audio_pct 音源の発音候補±30ms以内%
flags 特殊記述"""
HEAD = dict(line.split(" ", 1) for line in FIELDS.splitlines())
PAIR = dict(
    title="曲名",
    route="裏分岐経路",
    oni_star="表★",
    edit_star="裏★",
    oni="表打数",
    edit="裏打数",
    difference="裏−表",
    shared="共通打点",
    only_oni="表のみ",
    only_edit="裏のみ",
    kept_pct="表の打点保持率%",
    same_color_pct="共通打点の同色率%",
    changed_color="共通打点の色替え数",
    changed_size="共通打点の大小変更数",
    common_big="双方が大音符",
)
DICT = dict(
    course="コース",
    group="分類",
    key="型",
    jp="読み方・表現",
    kind="形",
    step="音価",
    length="長さ",
    total="出現数",
    songs="使用曲数",
    base="比較母数",
    share="同分類内%",
    generated="v5出現数",
    generated_base="v5母数",
    v5_share="v5同分類内%",
    levels="★ごとの出現数",
    onset="多い入り",
    landing="多い着地",
    left="直前の間隔最頻",
    right="直後の間隔最頻",
    upbeat="8分裏入り%",
    reverse="交互逆手入り%",
    cross="小節またぎ%",
    gogo="ゴーゴー内%",
    same="接続の同色率%",
    examples="出典例",
    counts="曲ごとの出現数",
)
COLLECTION = {
    "run": "短い連続打",
    "length": "打数分布",
    "link": "8分での接続",
    "long": "長複合の色のまとまり",
    "cell": "拍内の型",
    "accent": "大音符",
    "roll": "連打類",
    "return": "4拍の反復",
    "switch": "音価の直接切替",
}


def cell(v):
    if isinstance(v, dict):
        return " / ".join(f"{a}×{b}" for a, b in v.items())
    if isinstance(v, list):
        return " / ".join(str(x) for x in v)
    if isinstance(v, str) and v.startswith(("=", "+", "-", "@")):
        return "'" + v
    return v


def save(folder, filename, header, rows):
    with (folder / filename).open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(header.values())
        for row in rows:
            wr.writerow([cell(NAMES.get(row.get(k)) if k == "course" else row.get(k)) for k in header])


def location(e):
    start = Fraction(e.get("from_beat", e["beat"]))
    pos = f"{int(start)}拍目" + (
        {Fraction(0): "", Fraction(1, 2): "裏"}.get(start % 1, f"+{start % 1}拍")
    )
    return f"{e['title']}　{sourced(e)}{e['bar']}小節 {pos}（{e['sec']:.2f}秒）"


def sourced(e):
    return f"{e['source']}→" if "source" in e else ""


def representative(entries, key):
    counts = Counter(e[key] for e in entries if key in e)
    return counts.most_common(1)[0][0] if counts else ""


def portion(entries, key, want=True):
    return pct(sum(e.get(key) == want for e in entries), sum(key in e for e in entries))


def signature(group, key):
    if group == "run":
        return (group, key[0], len(key[1]))
    if group in ("length", "cell", "link"):
        return (group, key[0])
    return (group,)


def describe(group, key, entries):
    a = key[0]
    b = key[1] if len(key) > 1 else None
    if group == "run":
        return b, name(b), family(b), a, len(b)
    if group == "cell":
        return b, name(b), "2拍" if a == 2 else "1拍", None, a
    if group == "link":
        return f"{a}→{b}", name(representative(entries, "example")), "8分間隔", 16, None
    if group == "length":
        return f"{b}打", f"{b}打", "打数", a, b
    if group == "long":
        return a, a, "同色の連続数", 16, None
    if group == "accent":
        return f"{a}・{b}", ("大ドン" if a == "D" else "大カッ") + "・" + b, "位置", None, None
    if group == "roll":
        return a, {"5": "連打", "6": "大連打", "7": "風船", "9": "くす玉"}[a], "種類", None, None
    if group == "switch":
        return f"{a}→{b}", f"{a}分→{b}分", "接続", None, None
    return a, a, "前の64拍以内", None, 4


def catalog(ref, generated, additions=()):
    records = []
    for course, store in ref.items():
        totals = Counter()
        v5totals = Counter()
        other = generated.get(course, {})
        for source, out in [(store, totals), (other, v5totals)]:
            for group, items in source.items():
                for key, events in items.items():
                    out[signature(group, key)] += len(events)
        for group in COLLECTION:
            for key, entries in sorted(store.get(group, {}).items(), key=lambda x: -len(x[1])):
                total = len(entries)
                freq = Counter(e["title"] for e in entries)
                fresh = [e for e in entries if e["title"] in additions]
                bucket = signature(group, key)
                n = totals[bucket]
                m = v5totals[bucket]
                v5 = len(other.get(group, {}).get(key, []))
                code, jp, kind, step, length = describe(group, key, entries)
                examples = []
                for t, _ in freq.most_common(2):
                    e = next(e for e in entries if e["title"] == t)
                    examples.append(location(e) + ("　" + name(e["example"]) if group == "link" else ""))
                row = dict(
                    course=course,
                    group=group,
                    key=code,
                    jp=jp,
                    kind=kind,
                    step=step,
                    length=length,
                    total=total,
                    songs=len(freq),
                    base=n,
                    share=pct(total, n),
                    generated=v5 if other else None,
                    generated_base=m if other else None,
                    v5_share=pct(v5, m),
                    levels=dict(sorted(Counter(e["star"] for e in entries).items())),
                    onset=representative(entries, "phase") or representative(entries, "entry"),
                    landing=representative(entries, "land") or representative(entries, "exit"),
                    left=representative(entries, "left"),
                    right=representative(entries, "right"),
                    upbeat=portion(entries, "phase", "8分裏"),
                    reverse=portion(entries, "rev"),
                    cross=portion(entries, "cross"),
                    gogo=portion(entries, "hot"),
                    same=portion(entries, "match"),
                    examples=examples,
                    counts=dict(freq.most_common()),
                    added_total=len(fresh),
                    added_songs=len({e["title"] for e in fresh}),
                    debut=len(fresh) == total,
                    added_example=location(fresh[0]) if fresh else "",
                )
                if group in ("accent", "roll"):
                    for fld in ("before", "after", "duration"):
                        row[fld + "_s"] = mid([e.get(fld) for e in entries])
                if group == "link":
                    row["example_pairs"] = dict(Counter(e["example"] for e in entries).most_common(4))
                if group == "cell":
                    ticks = entries[0]["beats"]
                    scale = GRID // 12 if all(k % (GRID // 12) == 0 for k in ticks) else 1
                    row["ticks_per_beat"] = GRID // scale
                    row["ticks"] = [k // scale for k in ticks]
                    row["colors"] = entries[0]["ink"]
                if group == "return":
                    row["median_distance_beats"] = mid([e["distance"] for e in entries])
                records.append(row)
    return records


def describe_group(samples):
    output = {}
    for field in HEAD:
        if field in ("title", "course", "level", "route", "flags"):
            continue
        vals = [s[field] for s in samples if s[field] is not None]
        if len(vals) > 1:
            q1, _, q3 = quantiles(vals, n=4, method="inclusive")
        else:
            q1 = q3 = vals[0] if vals else None
        output[field] = dict(n=len(vals), median=mid(vals), p25=rnd(q1), p75=rnd(q3))
    return output


def group_rows(stats):
    result = []
    for c in NAMES:
        base = [s for s in stats if s["course"] == c and not s["route"]]
        if not base:
            continue
        for star in [None, *sorted({v["level"] for v in base})]:
            part = [s for s in base if star is None or s["level"] == star]
            result.append(
                dict(
                    course=c,
                    level=star,
                    n=len(part),
                    stats=describe_group(part),
                    kdk=sum(x["triple_kdk"] for x in part),
                    triples=sum(x["triple16"] for x in part),
                    twelfth_songs=sum(x["n12"] > 0 for x in part),
                    switch_songs=sum(x["rapid_switch"] > 0 for x in part),
                    streak_songs=sum(x["pair_streak"] >= 3 for x in part),
                )
            )
    return result


def dataset(root, probe):
    songs, manifest = collect(root)
    stats = []
    pairs = []
    inventory = []
    stores = {key: defaultdict(lambda: defaultdict(list)) for key in ("Oni", "Edit")}
    for title, charts in songs.items():
        info = manifest[title]
        oni = next((c for c in charts if c.course == "Oni"), None)
        edits = [c for c in charts if c.course == "Edit"]
        row = dict(title=title, available=bool(edits), routes=[e.route for e in edits if e.route], **info)
        row["courses"] = {c.course: c.level for c in charts}
        inventory.append(row)
        if oni:
            pairs.extend(compare(oni, c) for c in edits)
        for c in charts:
            r = summarize(c, stores.get(c.course) if not c.route else None)
            r["audio_pct"] = None
            if probe and c.course in stores:
                sample = probe[c.id]
                if sample["sha256"] != info["sha256"] or sample["coverage"]["notes"]["n"] != r["notes"]:
                    raise ValueError("音源集計と譜面の版が一致しません")
                r["audio_pct"] = sample["coverage"]["notes"]["near_pct"]
            assert set(HEAD) == set(r), set(HEAD) ^ set(r)
            stats.append(r)
    return dict(inventory=inventory, stats=stats, pairs=pairs, groups=group_rows(stats)), stores


def build(ref, generated, out, probe, previous=None):
    out.mkdir(exist_ok=True, parents=True)
    reference, refstore = dataset(ref, probe.get("reference"))
    baseline, genstore = dataset(generated, probe.get("v5")) if generated else (None, {})
    songs = reference["inventory"]
    hashes = {r["sha256"] for r in songs}
    prior = {r["sha256"] for r in previous or []}
    if prior - hashes:
        raise ValueError("前版のTJAに欠落または変更があります。差分を確認してください。")
    additions = {r["title"] for r in songs if previous is not None and r["sha256"] not in prior}
    for song in songs:
        song["added"] = song["title"] in additions
    bank = catalog(refstore, genstore, additions)
    invhead = dict(
        title="曲名",
        added="追加曲",
        available="裏譜面",
        routes="裏経路",
        **NAMES,
        file="TJA",
        encoding="文字コード",
        audio="音源あり",
        sha256="TJA SHA256",
    )
    save(
        out,
        "songs.csv",
        invhead,
        [
            dict(
                {**r, **r["courses"]},
                available="あり" if r["available"] else "なし",
                added="追加" if r["added"] else "",
            )
            for r in songs
        ],
    )
    save(out, "courses.csv", HEAD, reference["stats"])
    save(out, "pairs.csv", PAIR, reference["pairs"])
    save(
        out,
        "vocabulary.csv",
        dict(
            DICT,
            added_songs="追加曲の使用曲数",
            added_total="追加曲の出現数",
            debut="追加曲で初登場",
            added_example="追加分の出典例",
            before_s="前の間隔中央値秒",
            after_s="後の間隔中央値秒",
            duration_s="継続中央値秒",
            median_distance_beats="再現までの拍数中央値",
        ),
        [dict(r, group=COLLECTION[r["group"]]) for r in bank],
    )
    starrows = []
    side = []

    def get(s, f):
        return s["stats"][f]["median"]

    for src, ds in [("参考", reference), ("v5", baseline)]:
        if not ds:
            continue
        for g in ds["groups"]:
            tmp = {k: v for k, v in g.items() if k != "stats"}
            for key, v in g["stats"].items():
                starrows.append(
                    dict(
                        source=src,
                        course=g["course"],
                        level=g["level"] or "全★",
                        count=g["n"],
                        metric=HEAD[key],
                        **v,
                    )
                )
            if g["course"] in ("Oni", "Edit"):
                keys = [
                    "density",
                    "big_pct",
                    "sixteenth_pct",
                    "rhythm_40",
                    "color_40",
                    "repeat_rhythm_pct",
                    "repeat_color_pct",
                    "tail_change_pct",
                    "triple_resolve_pct",
                    "triple_kdk_pct",
                    "quick_moves100",
                    "max16",
                    "fast_switch100",
                ]
                side.append(
                    dict(
                        tmp,
                        source=src,
                        level=g["level"] or "全★",
                        kdk_rate=pct(g["kdk"], g["triples"]),
                        **{k: get(g, k) for k in keys},
                    )
                )
    save(
        out,
        "by-star.csv",
        dict(
            source="群",
            course="コース",
            level="★",
            count="対象譜面",
            metric="指標",
            n="有効数",
            p25="第1四分位",
            median="中央値",
            p75="第3四分位",
        ),
        starrows,
    )
    save(
        out,
        "comparison.csv",
        dict(
            source="群",
            course="コース",
            level="★",
            n="譜面数",
            kdk="カドカ総数",
            triples="16分3打総数",
            kdk_rate="全16分3打中カドカ%",
            twelfth_songs="12分使用曲数",
            switch_songs="音価直接切替のある曲数",
            streak_songs="冒頭2打が3小節以上連続する曲数",
            **{k: HEAD[k] + "の中央値" for k in keys},
        ),
        side,
    )
    if baseline:
        save(out, "v5.csv", HEAD, baseline["stats"])
    matches = []
    if baseline:
        indicators = [
            "sixteenth_pct",
            "triple_kdk_pct",
            "color_40",
            "repeat_color_pct",
            "big_pct",
            "max16",
            "n12",
            "pair_streak",
        ]
        matched_header = dict(
            title="v5曲名",
            course="コース",
            level="★",
            note_bpm="代表BPM",
            count="参考数",
            refs="近い条件の参考曲",
        )
        for k in indicators:
            matched_header[k + "_v5"] = "v5 " + HEAD[k]
            matched_header[k + "_ref"] = "参考中央値 " + HEAD[k]
        for s in baseline["stats"]:
            if s["course"] not in ("Oni", "Edit") or s["route"]:
                continue
            near = [
                r
                for r in reference["stats"]
                if not r["route"]
                and r["course"] == s["course"]
                and r["level"] == s["level"]
                and abs(r["note_bpm"] - s["note_bpm"]) <= 15
            ]
            row = {k: s[k] for k in ("title", "course", "level", "note_bpm")}
            row.update(count=len(near), refs=[r["title"] for r in near])
            for k in indicators:
                row[k + "_v5"] = s[k]
                row[k + "_ref"] = mid([e[k] for e in near])
            matches.append(row)
        save(out, "matched.csv", matched_header, matches)
    for dataset_, pool in ((reference, refstore), (baseline, genstore)):
        if not dataset_:
            continue
        for g in dataset_["groups"]:
            if g["course"] not in pool:
                continue
            entries = pool[g["course"]]["run"]
            g["inks"] = {
                code: sum(1 for e in events if g["level"] is None or e["star"] == g["level"])
                for (step, code), events in entries.items()
                if step == 16 and len(code) == 3
            }
            assert sum(g["inks"].values()) == g["triples"]
    store = dict(
        version=2,
        additions=sorted(additions),
        unit="quarter_note",
        comparison_tolerance_ms=10,
        fields=HEAD,
        patterns=bank,
        groups=COLLECTION,
        reference=reference,
        v5=baseline,
        audio=probe,
        matches=matches,
    )
    (out / "knowledge.json").write_text(
        json.dumps(store, ensure_ascii=False, allow_nan=False, indent=1), "utf8"
    )
    print(
        "songs",
        len(songs),
        "courses",
        sum(len(r["courses"]) for r in songs),
        "paths",
        len(reference["stats"]),
        "pairs",
        len(reference["pairs"]),
        "dictionary",
        len(bank),
    )
    return store


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("--generated", type=Path)
    cli.add_argument("--audio", type=Path)
    cli.add_argument(
        "--previous", type=Path, help="Earlier inventory or knowledge.json for an additive update"
    )
    cli.add_argument("--html", type=Path, help="Optional offline viewer, requires --generated")
    cli.add_argument("-o", type=Path, required=True)
    opts = cli.parse_args()
    probe = json.loads(opts.audio.read_text("utf8")) if opts.audio else {}
    if opts.html and not opts.generated:
        cli.error("--html needs --generated")
    if opts.html and (opts.html.parent.resolve() != opts.o.resolve().parent or opts.o.name != "data"):
        cli.error("Place index.html next to the data directory")
    previous = json.loads(opts.previous.read_text("utf-8-sig")) if opts.previous else None
    if isinstance(previous, dict):
        previous = previous["reference"]["inventory"]
    result = build(opts.reference, opts.generated, opts.o, probe, previous)
    if opts.html:
        template = Path(__file__).with_name("explorer.html").read_text("utf8")
        items = result["reference"]["inventory"]
        total = len(items)
        edit = sum(e["available"] for e in items)
        branched = sum(bool(e["routes"]) for e in items)
        oni = sum("Oni" in e["courses"] for e in items)
        courses = sum(len(e["courses"]) for e in items)
        values = dict(
            total=total,
            oni=oni,
            edit=edit,
            missing=total - edit,
            courses=courses,
            branched=branched,
            plain=edit - branched,
            new=len(result["additions"]),
        )
        for key, value in values.items():
            template = template.replace(f"@@{key}@@", str(value))
        panel = {k: result[k] for k in ("patterns", "fields", "groups", "reference", "v5")}
        data = json.dumps(panel, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        )
        opts.html.write_text(template.replace("@@DATA@@", data), "utf8")
