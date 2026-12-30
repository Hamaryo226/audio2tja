"""Beat-exact rhythm, color and phrase counts. A quarter note is one beat."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from statistics import median
from math import comb, log2
from bisect import bisect_left
from itertools import groupby

GRID = 48  # exact 1/8, 1/12 and 1/16 beat positions, including mixed subdivisions
RUN_STEPS = (12, 16, 24, 32, 48)
STEPS = {F(4, d): d for d in (4, 8, *RUN_STEPS)}


def pct(num, den):
    return round(100 * num / den, 2) if den else None


def rnd(x):
    return round(float(x), 3) if x is not None else None


def mid(seq):
    v = [x for x in seq if x is not None]
    return rnd(median(v)) if v else None


def label(n):
    return (
        "拍頭"
        if n.phase % 1 == 0
        else "8分裏"
        if n.phase % 1 == F(1, 2)
        else "16分裏"
        if (n.phase * 4) % 1 == 0
        else "その他"
    )


def same(a, b):
    return a.epoch == b.epoch and b.sec > a.sec


def name(code):
    return code.replace("D", "ド").replace("K", "カ")


def gap(a, b):
    if not a or not b:
        return "端"
    if not same(a, b):
        return "時刻変更"
    d = b.beat - a.beat
    if d in STEPS:
        return str(STEPS[d]) + "分"
    if d > 1:
        return "1拍超"
    return "付点8分" if d == F(3, 4) else "その他"


def chunks(c):
    """Do not infer a drumming pattern through a roll or a DELAY boundary."""
    out = []
    current = []
    for e in c.events:
        if current and (
            e.code not in "1234"
            or not same(current[-1], e)
            or max(e.bpm, current[-1].bpm) >= 1.5 * min(e.bpm, current[-1].bpm)
        ):
            out.append(current)
            current = []
        if e.code in "1234":
            current.append(e)
    if current:
        out.append(current)
    return out


def groups(line, step):
    parts = []
    for i, e in enumerate(line):
        if not i or e.beat - line[i - 1].beat != step:
            parts.append([i, i])
        parts[-1][1] = i
    return parts


def expected(counter, n):
    """Expected number of distinct types in n draws without replacement."""
    total = sum(counter.values())
    if total < n:
        return None
    denominator = comb(total, n)
    return rnd(sum(1 - comb(total - freq, n) / denominator for freq in counter.values()))


def entropy(counter):
    total = sum(counter.values())
    return rnd(-sum(f / total * log2(f / total) for f in counter.values())) if total else None


def family(s):
    if len(set(s)) == 1:
        return "単色"
    if len(s) == 3:
        return "手前2打同色" if s[0] == s[1] else "後ろ2打同色" if s[1] == s[2] else "交互"
    if all(a != b for a, b in zip(s, s[1:])):
        return "交互"
    if len(s) >= 4 and all(a == b for a, b in zip(s[::2], s[1::2])):
        return "2打単位"
    if len(set(s[:-1])) == 1:
        return "末尾で切替"
    if len(set(s[1:])) == 1:
        return "初打だけ別色"
    return "その他の複合"


def example(c, e):
    return dict(
        title=c.title, course=c.course, star=c.level, bar=e.bar, beat=str(e.phase + 1), sec=rnd(e.sec)
    )


def segment_windows(c, size):
    """Non-overlapping windows from each written bar line. Split unusually long bars."""
    bybar = defaultdict(list)
    holds = []
    start = None
    for e in c.events:
        if e.code in "1234":
            bybar[e.bar].append(e)
        elif e.code == "8":
            holds.append((start, e.beat))
            start = None
        else:
            start = e.beat
    base = F()
    for bar, (length, _, _) in enumerate(c.measures, 1):
        for j in range(int(length // size)):
            a = base + j * size
            z = a + size
            if any(left < z and right > a for left, right in holds):
                continue
            notes = [n for n in bybar[bar] if a <= n.beat < z]
            if not notes:
                continue
            ix = [(n.beat - a) * GRID for n in notes]
            if any(k.denominator != 1 for k in ix):
                continue
            rhythm = tuple(map(int, ix))
            colors = "".join(n.color for n in notes)
            yield a, rhythm, colors, notes
        base += length


def pattern_grid(ix, colors, size):
    # Render using the coarsest exact straight, triplet or mixed grid.
    step = next(d for d in (12, 16, 8, 6, 4, 3, 2, 1) if all(k % d == 0 for k in ix))
    width = GRID // step
    slots = ["."] * (size * width)
    for pos, col in zip(ix, colors):
        slots[pos // step] = col
    return "|".join("".join(slots[k : k + width]) for k in range(0, len(slots), width))


def transitions(line):
    parts = groups(line, F(1, 4))
    for (a, b), (u, v) in zip(parts, parts[1:]):
        if line[u].beat - line[b].beat == F(1, 2) and (b > a or v > u):
            yield line[a : b + 1], line[u : v + 1]


def section_rate(c, hot):
    # Use occupied beat-space, not elapsed duration between the first and last hit in a section.
    sel = [e for e in c.notes if e.hot == hot]
    if not sel:
        return None
    return pct(sum(n.color == "K" for n in sel), len(sel))


def summarize(c, store=None):
    notes = c.notes
    count = len(notes)
    sorted_t = sorted(n.sec for n in notes)
    span = sorted_t[-1] - sorted_t[0]
    lines = chunks(c)
    gaps = [(a, b, b.beat - a.beat) for line in lines for a, b in zip(line, line[1:])]
    times = [b.sec - a.sec for a, b, d in gaps]
    freq = Counter(d for a, b, d in gaps)
    peak = max(bisect_left(sorted_t, t + 4 - 1e-7) - j for j, t in enumerate(sorted_t)) / 4
    hot = sum(a.hot for a, b, d in gaps)

    def log(group, key, note, **fields):
        if store is not None:
            store[group][key].append(dict(**example(c, note), hot=note.hot, **fields))

    runs = defaultdict(list)
    big_dist = []
    sustain = []
    roll_gaps = []
    for idx, e in enumerate(c.events):
        if e.big:
            pre = c.events[idx - 1] if idx else None
            post = c.events[idx + 1] if idx + 1 < len(c.events) else None
            before = e.sec - pre.sec if pre and same(pre, e) else None
            after = post.sec - e.sec if post and same(e, post) else None
            big_dist.append(min([x for x in (before, after) if x is not None], default=None))
            log("accent", (e.color, label(e)), e, before=rnd(before), after=rnd(after), head=e.phase == 0)
        elif e.code == "8":
            prior = c.events[idx - 1]
            post = c.events[idx + 1] if idx + 1 < len(c.events) else None
            rest = post.sec - e.sec if post and same(e, post) else None
            sustain.append(e.sec - prior.sec)
            roll_gaps.append(rest)
            log("roll", (prior.code,), prior, duration=rnd(sustain[-1]), after=rnd(rest))
    trip = Counter()
    transitions_seen = Counter()
    changes = 0
    reverse = 0
    transitions_grid = 0
    for line in lines:
        h = 0
        lead = []
        hand = [None, None]
        for j, e in enumerate(line):
            if j and e.beat - line[j - 1].beat > F(1, 2):
                h = 0
                hand = [None, None]
            lead.append(h)
            last = hand[h]
            if last:
                changes += int(e.color != last.color and e.sec - last.sec < 0.27)
            hand[h] = e
            h = 1 - h
        for sub in RUN_STEPS:
            for a, b in groups(line, F(4, sub)):
                if a == b:
                    continue
                run = line[a : b + 1]
                code = "".join(e.color for e in run)
                n = len(run)
                before = line[a - 1] if a else None
                after = line[b + 1] if b + 1 < len(line) else None
                shape = dict(
                    n=n,
                    code=code,
                    phase=label(run[0]),
                    land=label(run[-1]),
                    rev=bool(lead[a]),
                    cross=run[0].bar != run[-1].bar,
                    left=gap(before, run[0]),
                    right=gap(run[-1], after),
                    mixed=len(set(code)) > 1,
                    has_big=any(v.big for v in run),
                )
                runs[sub].append(shape)
                if n <= 9:
                    log("run", (sub, code), run[0], **shape)
                log("length", (sub, n), run[0], **shape)
                if sub == 16:
                    if n == 3:
                        trip[code] += 1
                    if n >= 3:
                        reverse += lead[a]
                    if n >= 5:
                        # Retain only color-group sizes for longer passages.
                        sizes = [sum(1 for _ in g) for _, g in groupby(code)]
                        key = "-".join(map(str, sizes)) if n <= 15 else "16打以上"
                        log(
                            "long",
                            (key,),
                            run[0],
                            length=n,
                            begin=code[0],
                            finish=code[-1],
                            cross=shape["cross"],
                        )
        for left, right in transitions(line):
            m, n = len(left), len(right)
            transitions_seen[m, n] += 1
            if max(m, n) <= 9:
                log(
                    "link",
                    (m, n),
                    left[0],
                    match=left[-1].color == right[0].color,
                    cross=left[0].bar != right[-1].bar,
                    entry=label(left[0]),
                    exit=label(right[-1]),
                    example="".join(x.color for x in left) + " / " + "".join(x.color for x in right),
                )
        for a, b, z in zip(line, line[1:], line[2:]):
            d1, d2 = b.beat - a.beat, z.beat - b.beat
            if d1 in (F(1, 3), F(1, 4), F(1, 6)) and d2 in (F(1, 3), F(1, 4), F(1, 6)) and d1 != d2:
                transitions_grid += 1
                log("switch", (STEPS[d1], STEPS[d2]), b, phase=label(b))
    f = runs[16]
    s = [r for r in f if r["n"] == 3]
    dense = [r for r in f if r["n"] >= 3]
    big = [e for e in notes if e.big]
    within = sum(v is not None and v < 0.128 - 1e-7 for v in big_dist)
    # 1- and 2-beat rhythm/color vocabulary. No full score is stored.
    two = Counter()
    rhythms = Counter()
    for size in (1, 2):
        for a, ix, colors, events in segment_windows(c, size):
            if size == 2:
                two[ix, colors] += 1
                rhythms[ix] += 1
            log(
                "cell",
                (size, pattern_grid(ix, colors, size)),
                events[0],
                beats=ix,
                ink=colors,
                beat0=str(a),
                from_beat=str(events[0].phase - F(ix[0], GRID) + 1),
            )
    # Repeated 4-beat figures; explicitly separate partial matches from copies.
    history = []
    repeated = 0
    colored = 0
    answer = 0
    blocks = 0
    consecutive = 0
    origins = {}
    for a, ix, colors, events in segment_windows(c, 4):
        if len(ix) < 4:
            continue
        earlier = [(u, x, y) for u, x, y in history if 4 <= a - u <= 64]
        same_rhythm = [v for v in earlier if v[1] == ix]
        exact = [v for v in same_rhythm if v[2] == colors]

        def prefix(i, y):
            return tuple((k, x) for k, x in zip(i, y) if k < 2 * GRID)

        pre = prefix(ix, colors)
        answers = [
            v for v in earlier if len(pre) >= 2 and prefix(v[1], v[2]) == pre and v[1:] != (ix, colors)
        ]
        if earlier:
            blocks += 1
            repeated += bool(same_rhythm)
            colored += bool(exact)
            answer += bool(not exact and answers)
            consecutive += any(v[0] == a - 4 for v in exact)
            source = exact or answers or same_rhythm
            if source:
                kind = (
                    "同リズム・同配色"
                    if exact
                    else "前半共通・後半変化"
                    if answers
                    else "同リズム・配色変化"
                )
                prev = source[-1]
                log(
                    "return", (kind,), events[0], distance=float(a - prev[0]), source=origins[prev[0]].bar
                )
        origins[a] = events[0]
        history.append((a, ix, colors))
    prefix_pairs = []
    bybar = defaultdict(list)
    for e in notes:
        bybar[e.bar].append(e)
    for j in range(1, len(c.measures) + 1):
        row = bybar[j]
        prefix_pairs.append(
            len(row) >= 2
            and row[0].phase == 0
            and row[1].phase == F(1, 4)
            and (len(row) == 2 or row[2].phase > F(1, 2))
        )
    pair_streak = max([len(list(g)) for v, g in groupby(prefix_pairs) if v], default=0)
    stat = dict(
        title=c.title,
        course=c.course,
        level=c.level,
        route=c.route,
        bpm=rnd(c.bpm),
        tempo_min=rnd(min(x.bpm for x in notes)),
        tempo_max=rnd(max(x.bpm for x in notes)),
        note_bpm=mid([n.bpm for n in notes]),
        notes=count,
        bars=len(c.measures),
        duration=rnd(span),
        density=rnd((count - 1) / span) if span else None,
        peak4=peak,
        rim_pct=pct(sum(x.color == "K" for x in notes), count),
        big=len(big),
        big_pct=pct(len(big), count),
        big_rim_pct=pct(sum(e.color == "K" for e in big), len(big)),
        big_head_pct=pct(sum(e.phase == 0 for e in big), len(big)),
        big_onbeat_pct=pct(sum(e.phase % 1 == 0 for e in big), len(big)),
        big_near128_pct=pct(within, len(big)),
        big_nearest_ms=mid([v * 1000 for v in big_dist if v is not None]),
        big_echo_pct=pct(sum(0 < b.sec - a.sec < 1 - 1e-7 for a, b in zip(big, big[1:])), len(big) - 1),
        drumrolls=sum(e.code in "56" for e in c.events),
        balloons=sum(e.code == "7" for e in c.events),
        kusudama=sum(e.code == "9" for e in c.events),
        roll_seconds=rnd(sum(sustain)),
        after_roll_ms=mid([t * 1000 for t in roll_gaps if t is not None]),
        eighth_pct=pct(freq[F(1, 2)], len(gaps)),
        sixteenth_pct=pct(freq[F(1, 4)], len(gaps)),
        twelfth_pct=pct(freq[F(1, 3)], len(gaps)),
        twentyfourth_pct=pct(freq[F(1, 6)], len(gaps)),
        thirtysecond_pct=pct(freq[F(1, 8)], len(gaps)),
        fortyeighth_pct=pct(freq[F(1, 12)], len(gaps)),
        rapid_switch=transitions_grid,
        rest375_pct=pct(sum(v >= 0.375 - 1e-7 for v in times), len(times)),
        change_pct=pct(sum(a.color != b.color for a, b, d in gaps), len(gaps)),
        quick_moves100=rnd(100 * changes / count),
        reverse_pct=pct(reverse, len(dense)),
        n16=len(f),
        pair16=sum(r["n"] == 2 for r in f),
        triple16=len(s),
        four16=sum(r["n"] == 4 for r in f),
        five16=sum(r["n"] == 5 for r in f),
        seven16=sum(r["n"] == 7 for r in f),
        long16=sum(r["n"] >= 5 for r in f),
        over10=sum(r["n"] >= 11 for r in f),
        max16=max((r["n"] for r in f), default=0),
        even_pct=pct(sum(r["n"] % 2 == 0 for r in f), len(f)),
        mixed_pct=pct(sum(r["mixed"] for r in f), len(f)),
        cross_pct=pct(sum(r["cross"] for r in f), len(f)),
        triple_upbeat_pct=pct(sum(r["phase"] == "8分裏" for r in s), len(s)),
        triple_downbeat_pct=pct(sum(r["land"] == "拍頭" for r in s), len(s)),
        triple_resolve_pct=pct(sum(family(r["code"]) == "手前2打同色" for r in s), len(s)),
        triple_types=len(trip),
        triple_entropy=entropy(trip),
        triple_10=expected(trip, 10),
        pair_streak=pair_streak,
        links=sum(transitions_seen.values()),
        link_types=len(transitions_seen),
        link_20=expected(transitions_seen, 20),
        n12=len(runs[12]),
        n24=len(runs[24]),
        max12=max((r["n"] for r in runs[12]), default=0),
        max24=max((r["n"] for r in runs[24]), default=0),
        n32=len(runs[32]),
        max32=max((r["n"] for r in runs[32]), default=0),
        n48=len(runs[48]),
        max48=max((r["n"] for r in runs[48]), default=0),
        windows=sum(two.values()),
        rhythm_types=len(rhythms),
        color_types=len(two),
        rhythm_40=expected(rhythms, 40),
        color_40=expected(two, 40),
        color_entropy=entropy(two),
        blocks=blocks,
        repeat_rhythm_pct=pct(repeated, blocks),
        repeat_color_pct=pct(colored, blocks),
        tail_change_pct=pct(answer, blocks),
        consecutive_pct=pct(consecutive, blocks),
        hot_note_pct=pct(sum(e.hot for e in notes), count),
        hot16_pct=pct(sum(a.hot and d == F(1, 4) for a, b, d in gaps), hot),
        cold16_pct=pct(sum(not a.hot and d == F(1, 4) for a, b, d in gaps), len(gaps) - hot),
        hot_rim_pct=section_rate(c, True),
        cold_rim_pct=section_rate(c, False),
        flags=",".join(sorted(c.flags)),
    )
    stat.update(
        triple_kdk=trip["KDK"],
        triple_kdk_pct=pct(trip["KDK"], sum(trip.values())),
        triple_ddk=trip["DDK"],
        triple_kkd=trip["KKD"],
        triple_mono=trip["DDD"] + trip["KKK"],
        starts_off_pair_pct=pct(sum(r["phase"] == "8分裏" for r in f if r["n"] == 2), stat["pair16"]),
        fast_switch100=rnd(transitions_grid * 100 / count),
        head_don_pct=pct(
            sum(n.phase == 0 and n.color == "D" for n in notes), sum(n.phase == 0 for n in notes)
        ),
    )
    if "overlap" in c.flags:
        for field in (
            "duration",
            "density",
            "peak4",
            "quick_moves100",
            "rest375_pct",
            "big_echo_pct",
            "big_nearest_ms",
            "big_near128_pct",
            "after_roll_ms",
        ):
            stat[field] = None
    return stat


def compare(a, b):
    first = sorted(a.notes, key=lambda e: e.sec)
    second = sorted(b.notes, key=lambda e: e.sec)
    common = []
    i = j = 0
    while i < len(first) and j < len(second):
        x, y = first[i], second[j]
        if abs(x.sec - y.sec) <= 0.01000001:
            common.append((x, y))
            i += 1
            j += 1
        elif x.sec < y.sec:
            i += 1
        else:
            j += 1
    n = len(common)
    equal = sum(x.color == y.color for x, y in common)
    return dict(
        title=a.title,
        route=b.route,
        oni_star=a.level,
        edit_star=b.level,
        oni=len(first),
        edit=len(second),
        difference=len(second) - len(first),
        shared=n,
        only_oni=len(first) - n,
        only_edit=len(second) - n,
        kept_pct=pct(n, len(first)),
        same_color_pct=pct(equal, n),
        changed_color=n - equal,
        changed_size=sum(x.big != y.big for x, y in common),
        common_big=sum(x.big and y.big for x, y in common),
    )
