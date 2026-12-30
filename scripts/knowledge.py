"""Bounded empirical priors from aggregate TJA placement statistics.

Only the reference side of the dictionary is training data. No exemplar rows or
audio from the catalogue are used as a source of notes.
"""

from collections import Counter, defaultdict
from math import exp, isfinite, log, sqrt
from statistics import median


def clip(x, limit):
    return max(-limit, min(x, limit))


def phase(k, sub):
    rem = k % sub
    return "拍頭" if not rem else "8分裏" if rem * 2 == sub else "16分裏" if sub == 4 else "その他"


def interval(gap):
    return {3: "16分", 4: "12分", 6: "8分", 9: "付点8分", 12: "4分"}.get(
        gap, "1拍超" if gap > 12 else "その他"
    )


def shape(code):
    parts = []
    for c in code:
        if parts and parts[-1][0] == c:
            parts[-1][1] += 1
        else:
            parts.append([c, 1])
    return "-".join(str(x[1]) for x in parts) if len(code) <= 15 else "16打以上"


def plain(s):
    return s.translate(str.maketrans("DK", "12"))


class Library:
    def __init__(self, data):
        if data["version"] not in (1, 2, 3) or data["unit"] != "quarter_note":
            raise ValueError("配置辞典の版が不正です")
        ref = data["reference"]
        # The bundled v3 table uses local row numbers. Only user-compiled
        # catalogues carry a file inventory and can be matched against a folder.
        compact = data["version"] == 3
        self.hashes = frozenset()
        if compact:
            songs, courses = ref["songs"], ref["courses"]
            if not 0 < songs <= courses or courses != len(ref["stats"]):
                raise ValueError("配置辞典の件数が不正です")
        else:
            self.hashes = frozenset(song["sha256"] for song in ref["inventory"])
            if not self.hashes or len(self.hashes) != len(ref["inventory"]):
                raise ValueError("収録曲の重複")
            songs = len(self.hashes)
            courses = sum(len(item["courses"]) for item in ref["inventory"])
        self.charts = {c: {} for c in ("Oni", "Edit")}
        for index, row in enumerate(ref["stats"]):
            course = row["course"]
            if course not in self.charts or (not compact and row["route"]):
                continue
            if not 1 <= row["level"] <= 10 or not 0 < row["note_bpm"] < 10000:
                raise ValueError("譜面情報")
            self.charts[course][str(index) if compact else row["title"]] = row
        self.rows = defaultdict(list)
        for entry in data["patterns"]:
            c = entry["course"]
            if c not in self.charts:
                continue
            counts = entry["counts"]
            if (
                not counts
                or not counts.keys() <= self.charts[c].keys()
                or not all(type(v) is int and v > 0 for v in counts.values())
                or len(counts) != entry["songs"]
                or sum(counts.values()) != entry["total"]
            ):
                raise ValueError("配置の集計値が一致しません")
            if entry["group"] == "cell":
                ticks = entry["ticks"]
                unit = entry["ticks_per_beat"]
                if (
                    unit not in (12, 48)
                    or entry["length"] not in (1, 2)
                    or len(entry["colors"]) != len(ticks)
                    or set(entry["colors"]) - set("DK")
                    or not all(type(t) is int for t in ticks)
                    or not ticks
                    or sorted(set(ticks)) != ticks
                    or min(ticks) < 0
                    or max(ticks) >= entry["length"] * unit
                ):
                    raise ValueError("拍の分割が不正です")
            self.rows[c].append(entry)
        if not any(self.rows.values()):
            raise ValueError("配置データがありません")
        self.summary = dict(
            songs=songs,
            patterns=sum(map(len, self.rows.values())),
            courses=courses,
            eligible={c: len(t) for c, t in self.charts.items()},
        )

    def for_course(self, course, level, bpm, meter, genre="auto"):
        if meter != 4 or level < 6 or not self.charts.get(course) or not self.rows.get(course):
            return None
        prior = Prior(self.charts[course], self.rows[course], level, bpm)
        if getattr(self, "population", None) is not None:
            self.population.apply(prior, course, level, bpm, genre)
        return prior


class Prior:
    def __init__(self, charts, rows, level, bpm):
        # A frequent refrain in one chart carries less weight than independent songs.
        nearby = [r for r in charts.values() if r["level"] == level and abs(r["note_bpm"] - bpm) <= 15]
        weights = {
            title: 0.20 + 0.80 * exp(-0.95 * abs(row["level"] - level) - abs(row["note_bpm"] - bpm) / 45)
            for title, row in charts.items()
        }
        self.confidence = len(charts) / (len(charts) + 3)

        def statistic(field, default):
            values = [(r.get(field), weights[k]) for k, r in charts.items() if r.get(field) is not None]
            if not values:
                return default
            if not all(isfinite(v) for v, w in values):
                raise ValueError("配置の統計が不正です")
            return sum(v * w for v, w in values) / sum(w for v, w in values)

        self.repeat = statistic("repeat_color_pct", 20) / 100
        self.tail = statistic("tail_change_pct", 15) / 100
        self.big = statistic("big_pct", 4)
        self.hot = statistic("hot16_pct", 40)
        self.cold = statistic("cold16_pct", 35)
        self.tuplet = statistic("twelfth_pct", 0) + statistic("twentyfourth_pct", 0)
        self.switch = statistic("fast_switch100", 0)
        self.streak = max(1, round(statistic("pair_streak", 1)))
        # Single marathon streams should not determine the usual recovery point.
        same_star = [r["max16"] for r in charts.values() if r["level"] == level and r.get("max16")]
        self.maxrun = median(same_star) if len(same_star) >= 3 else statistic("max16", 9)
        self.report = dict(
            samples=len(charts),
            same_star_near_bpm=len(nearby),
            patterns=len(rows),
            repeat_pct=round(self.repeat * 100, 2),
            tail_change_pct=round(self.tail * 100, 2),
            big_pct=round(self.big, 2),
            ternary_pct=round(self.tuplet, 2),
            extra_returns=[],
            tuplets_held=[],
        )
        self.colors = {}
        self.context = {}
        self.rhythm = {}
        self.cells = {}
        self.links = {}
        self.lengths = {}
        self.grouping = {}
        self.accents = {}
        self.distances = {}
        self.rolls = {}
        pool = defaultdict(Counter)

        def observe(category, key, value):
            pool[category][key] += value

        for row in rows:
            typ = row["group"]
            # Counts at the same star and a nearby tempo get more influence.
            mass = sum(weights[title] * count**0.65 for title, count in row["counts"].items())
            mass *= 0.45 + 0.55 * min(1, row["songs"] / 3)
            if typ == "cell":
                for sub in (3, 4):
                    ticks = row["ticks"]
                    unit = row["ticks_per_beat"]
                    if any(t * sub % unit for t in ticks):
                        continue
                    mask = tuple(t * sub // unit for t in ticks)
                    width = row["length"]
                    observe(("shape", sub, width, len(mask)), mask, mass)
                    if width == 2:
                        observe(("cell", sub, mask), plain(row["colors"]), mass)
            elif typ == "run":
                code = plain(row["key"])
                if not 2 <= len(code) <= 9 or set(code) - set("12") or row["length"] != len(code):
                    raise ValueError("配色")
                observe(("color", row["step"], len(code)), code, mass)
                self.context[row["step"], code] = row
            elif typ == "length" and row["step"] == 16:
                observe(("length",), row["length"], mass)
            elif typ == "link":
                first, second = map(int, row["key"].split("→"))
                observe(("link", first), second, mass)
            elif typ == "long":
                observe(("groups",), row["key"], mass)
            elif typ == "accent":
                face, where = row["key"].split("・")
                self.accents[plain(face), where] = row
            elif typ == "return":
                self.distances[row["key"]] = float(row["median_distance_beats"]) / 4
            elif typ == "roll" and row["songs"] >= 2:
                self.rolls[row["key"]] = (row["duration_s"], row["after_s"])
        for key, counts in pool.items():
            total = sum(counts.values())
            kind = key[0]
            for token, weight in counts.items():
                prob = weight / total
                if kind == "color":
                    # Smoothed log evidence relative to uniform voicings of this length.
                    self.colors[key[1], token] = clip(log((0.30 + prob * 2 ** key[2]) / 1.30), 1.60)
                elif kind == "shape":
                    self.rhythm[key[1], key[2], token] = sqrt(prob)
                elif kind == "cell":
                    self.cells[key[1], key[2], token] = sqrt(prob) * min(1, total / 6)
                elif kind == "length":
                    self.lengths[token] = sqrt(prob)
                elif kind == "link":
                    self.links[key[1], token] = sqrt(prob)
                elif kind == "groups":
                    self.grouping[token] = sqrt(prob)
        self.report["preferred_return_bars"] = round(self.distances.get("同リズム・同配色", 2), 2)
        self.conditioned = {}
        self.triple_share = {}
        self.triple_context = {}
        self.population_weight = 0.0
        self.population_stats = {}
        self.run_sizes = {(s, len(code)) for s, code in self.colors}
        self.mark({})

    def mark(self, regions):
        self.issues = {i: v for i, v in regions.items() if v in ("sync", "space", "patterns")}
        self.approved = {i: v for i, v in regions.items() if i not in self.issues}
        self.report.update(
            review_bars=[i + 1 for i in sorted(self.issues)], kept_bars=[], skipped_bars=[]
        )

    def tune(self, target, rolls=(), bars=()):
        # Preserve difficulty planning and give the player the final say on quantity.
        target["big"] += self.confidence * clip((self.big - target["big"]) * 0.25, 1.15)
        target["prior"] = self
        # Do not move a sustain. Reward an audible re-entry near the usual gap.
        answers = {}
        for _, (i, k), kind, duration in rolls:
            length, rest = self.rolls.get(kind, (None, None))
            if not length or not rest:
                continue
            end = bars[i].time(k)
            for j in range(i, min(i + 2, len(bars))):
                for x, (q, _) in bars[j].hits.items():
                    gap = bars[j].time(x) - end
                    if 0.135 <= gap <= 0.70 and q >= 0.45:
                        answers[j, x] = (
                            0.16
                            * self.confidence
                            * exp(-abs(gap - rest) / 0.14 - abs(duration - length) / length)
                        )
        target["roll_answers"] = answers
        self.report["roll_candidates"] = len(answers)

    def beat_options(self, sub, mask, bar, beat, hot):
        if not mask:
            return 0.0
        bonus = 0.27 * self.rhythm.get((sub, 1, mask), 0)
        if sub == 4:
            # High subdivision counts need support even in climaxes.
            local = self.hot if hot else self.cold
            bonus += clip((local - 35) / 320, 0.08) * sum(k % 2 for k in mask)
            if mask == (0, 1) and beat == 0 and min(bar.hits.get(k, (0,))[0] for k in mask) < 0.38:
                bonus -= 0.20
        return self.confidence * bonus

    def run_palette(self, keys, bars, meter, left, right, hot, step=16):
        i, k = keys[0]
        j, z = keys[-1]
        onset = phase(k, bars[i].division // meter)
        landing = phase(z, bars[j].division // meter)

        def bonus(code):
            row = self.context.get((step, code))
            if row is None:
                return -0.72 * self.confidence if (step, len(code)) in self.run_sizes else 0.0
            context = 0.07 * ((row["onset"] == onset) + (row["landing"] == landing))
            context += 0.045 * ((row["left"] == left) + (row["right"] == right))
            context += 0.045 * (1 if hot else -1) * clip((row["gogo"] - 50) / 35, 1)
            if step == 16 and self.conditioned:
                from song_library import context_score

                context += context_score(self, code, onset, landing, i != j, hot)
            return self.confidence * (self.colors[step, code] + context)

        return bonus

    def accent(self, k, division, meter, code, before, after):
        ref = self.accents.get((code, phase(k, division // meter)))
        if not ref:
            return 0.0
        space = min(before / max(0.01, ref["before_s"] or 0.2), after / max(0.01, ref["after_s"] or 0.2))
        return self.confidence * clip(0.11 * (space - 0.9), 0.075) * min(1, ref["songs"] / 3)

    def rank(self, events, bars, meter):
        """Read only aggregate probabilities. Do not introduce or move a hit here."""
        if not events:
            return 0.0
        runs = []
        cells = defaultdict(dict)
        last = None
        repeated_pairs = 0
        rowmap = defaultdict(list)
        for (i, k), c in sorted(events.items()):
            sub = bars[i].division // meter
            at = i * 48 + k * 12 // sub
            x = "1" if c in "13" else "2"
            if last is None or at - last != 3:
                runs.append([at, at, ""])
            runs[-1][1] = at
            runs[-1][2] += x
            cells[i, k // (2 * sub)][k % (2 * sub)] = x
            rowmap[i].append(k)
            last = at
        lengths = []
        links = []
        patterns = []
        answers = []
        for j, (a, b, s) in enumerate(runs):
            if len(s) >= 2:
                lengths.append(self.lengths.get(len(s), 0))
                if len(s) <= 9:
                    patterns.append(self.colors.get((16, s), -0.72))
                if len(s) >= 5:
                    patterns.append(self.grouping.get(shape(s), 0))
            if j and a - runs[j - 1][1] == 6:
                z = len(runs[j - 1][2])
                if z > 1 or len(s) > 1:
                    links.append(self.links.get((z, len(s)), 0))
        for (i, _), cell in cells.items():
            sub = bars[i].division // meter
            answers.append(self.cells.get((sub, tuple(cell), "".join(cell.values())), 0))
        streak = 0
        prior = None
        for i, slots in rowmap.items():
            if prior != i - 1:
                streak = 0
            if bars[i].division == 16 and slots[:2] == [0, 1] and 2 not in slots:
                streak += 1
                if streak > self.streak + 1:
                    repeated_pairs += 1
            else:
                streak = 0
            prior = i

        def avg(values):
            return sum(values) / max(1, len(values))

        return self.confidence * (
            0.046 * avg(patterns)
            + 0.06 * avg(links)
            + 0.055 * avg(lengths)
            + 0.09 * avg(answers)
            - 0.10 * repeated_pairs / max(1, len(rowmap))
        )

    def echoes(self, links, bars, similarity, roles, hot):
        """Search only in this recording, near the observed recurrence distance."""
        updated = links.copy()
        preferred = self.distances.get("同リズム・同配色", 2)
        for i, b in enumerate(bars):
            if len(b.hits) < 4:
                continue
            score = updated.get(i, (0, 0.736))[1]
            best = None
            for j in range(max(0, i - 16), i):
                if bars[j].division != b.division or len(bars[j].hits) < 4 or roles[i] != roles[j]:
                    continue
                sim = float(similarity[i, j])
                if sim < 0.74:
                    continue
                rank = sim + self.confidence * min(0.06, self.repeat * 0.15) / (
                    1 + abs(i - j - preferred)
                )
                if hot[i] == hot[j]:
                    rank += 0.009
                if rank > score:
                    score = rank
                    best = (j, sim)
            if best is not None:
                updated[i] = best
        return updated

    def finish(self, events, bars, f, meter, prior, level, locked, hot, endurance):
        """Reconsider runs formed by late merges. Keep the note grid and audible accents."""
        from collections import deque
        import phrasing
        import vocal

        keys = sorted(events)
        ticks = [i * 48 + k * 48 // bars[i].division for i, k in keys]
        groups = []
        for j, key in enumerate(keys):
            if not j or ticks[j] - ticks[j - 1] != 3:
                groups.append([j, j])
            groups[-1][1] = j
        changes = []
        cuts = []
        history = deque(maxlen=12)
        limit = max(10, round(self.maxrun * 0.70))
        # Look for weak bridges only when the number of long streams is unusual
        # for this course and tempo. Strong beats, vocals and protected runs stay.
        excess = 0
        if self.population_weight >= 0.2 and "long_rate" in self.population_stats:
            expected = self.population_stats["long_rate"] * len(keys) / 1000
            excess = max(0, sum(b - a >= 10 for a, b in groups) - round(expected + 0.5))
        for start, end in groups:
            length = end - start + 1
            if length < 2:
                continue
            run = keys[start : end + 1]
            if any(i in locked or events[i, k] in "34" for i, k in run):
                continue
            flagged = any(self.issues.get(i) == "space" for i, k in run)
            crowded_stream = excess > 0 and length >= 11
            if (
                (length > (8 if flagged else limit) or crowded_stream)
                and (flagged or not endurance)
                and len(cuts) < len(keys) // 65
            ):
                opts = []
                for p, (i, k) in enumerate(run[3:-3], 3):
                    b = bars[i]
                    if b.division != 16 or k % 2 == 0 or (i, k) in prior:
                        continue
                    q = b.hits.get(k, (0,))[0]
                    if (
                        q > (0.52 if flagged else 0.42 if crowded_stream else 0.32)
                        or vocal.at(f, b.time(k))[0] > 0.40
                    ):
                        continue
                    a, x = run[p + 1]
                    strength = bars[a].hits.get(x, (0,))[0]
                    if strength > (0.40 if flagged else 0.46):
                        opts.append((strength - q - 0.04 * abs(length / 2 - p), i, k))
                if opts:
                    _, i, k = max(opts)
                    del events[i, k]
                    cuts.append([i + 1, k])
                    if crowded_stream:
                        excess -= 1
                continue
            if not 3 <= length <= (7 if self.population_weight else 5):
                continue
            base = "".join(events[key] for key in run)
            weights = [min(1.0, bars[i].hits.get(k, (0.04,))[0]) for i, k in run]
            left = ticks[start] - ticks[start - 1] if start else 100
            right = ticks[end + 1] - ticks[end] if end + 1 < len(ticks) else 100
            i = run[0][0]
            palette = self.run_palette(run, bars, meter, interval(left), interval(right), hot[i])
            tempo = 60 * meter / bars[i].length
            # A distinct recurring motif is fine. Only audition a different short
            # answer when this same three-hit cell dominates the immediate history.
            threshold = 1 if self.population_weight >= 0.35 else 2
            crowded = (
                length == 3
                and history.count(base) >= threshold
                and self.colors.get((16, base), 0) < -0.35
            )
            if length == 3 and not crowded:
                history.append(base)
                continue

            def rate(code):
                changes = [p for p in range(length) if base[p] != code[p]]
                if len(changes) > (1 if crowded or length > 5 else 2):
                    return -100.0
                cost = 0.0
                for p in changes:
                    a, k = run[p]
                    if (
                        weights[p] >= 0.78
                        or (length > 5 and (p in (0, length - 1) or weights[p] > 0.48))
                        or k == 0
                        or (a, k) in prior
                        and prior[a, k] == base[p]
                        and weights[p] > 0.54
                    ):
                        return -100.0
                    cost += 0.31 + 0.45 * weights[p] + 0.08 * (p in (0, length - 1))
                travel = sum(a != b for a, b in zip(code, code[2:]))
                cost += max(0, travel - 1) * (0.16 if tempo >= 185 or level <= 7 else 0.06)
                cost += 0.14 * max(0, history.count(code) - 2)
                amount = 0.43 + 0.43 * self.population_weight if crowded else 0.76
                if length > 5:
                    # Favor a playable grouping on a weak interior hit. Preserve both ends.
                    amount = 0.64
                    cost -= self.population_weight * 0.75 * self.grouping.get(shape(code), 0)
                return amount * palette(code) - cost

            result = max(phrasing.short_patterns(length), key=rate)
            if result != base and rate(result) > rate(base) + 0.16:
                for p, key in enumerate(run):
                    events[key] = result[p]
                changes.append([i + 1, run[0][1], base, result])
            history.append("".join(events[k] for k in run))
        self.report["revoiced"] = changes
        self.report["run_breaks"] = cuts

    def reprise(self, events, bars, meter, links, excluded, prior, locked):
        """Recognize a repeated opening; let a different sung answer keep its own rhythm."""
        candidates = []
        content = [{} for _ in bars]
        for (i, k), color in events.items():
            content[i][k] = "1" if color in "13" else "2"
        count = 0
        for i, row in enumerate(content):
            if len(row) >= 4 and row in content[max(0, i - 16) : i]:
                count += 1
        budget = max(0, round(self.repeat * sum(len(r) >= 4 for r in content)) - count)
        for i, (j, sim) in links.items():
            if (
                i in locked
                or i - j > 16
                or j >= i
                or sim < 0.745
                or bars[i].division != bars[j].division
            ):
                continue
            a, b = content[j], content[i]
            if min(len(a), len(b)) < 4 or a == b:
                continue
            if abs(len(a) - len(b)) > 1:
                continue
            if any((i, k) in excluded or (j, k) in excluded for k in range(bars[i].division)):
                continue
            half = bars[i].division // 2
            # Exact echoes and half-bar answers have distinct recognition distances.
            tail = any(k >= half for k in b.keys() ^ a.keys()) or any(
                k >= half and a[k] != b[k] and bars[i].hits.get(k, (0,))[0] > 0.75
                for k in a.keys() & b.keys()
            )
            if tail and self.tail < 0.04:
                continue
            distance = self.distances.get("前半共通・後半変化" if tail else "同リズム・同配色", 2)
            candidates.append((sim + 0.06 / (1 + abs(i - j - distance)), i, j, tail))
        changed = []
        for _, i, j, tail in sorted(candidates, reverse=True):
            if len(changed) >= budget:
                break
            limit = bars[i].division // 2 if tail else bars[i].division
            here = {k for k in content[i] if k < limit}
            original = {k for k in content[j] if k < limit}
            if len(here) < 2 or here != original:
                continue
            # Additional repetitions change only color. Never overwrite a fresh accented hit.
            changed_keys = [k for k in here if content[j][k] != content[i][k]]
            if not changed_keys or len(changed_keys) > max(3, len(here) // 2):
                continue
            if any(
                events[i, k] in "34"
                or events[j, k] in "34"
                or bars[i].hits.get(k, (0,))[0] > 0.88
                or (
                    (i, k) in prior
                    and prior[i, k] == events[i, k]
                    and bars[i].hits.get(k, (0,))[0] > 0.6
                )
                for k in changed_keys
            ):
                continue
            for k in changed_keys:
                events[i, k] = content[i][k] = content[j][k]
            changed.append(
                dict(bar=i + 1, source=j + 1, beats=limit * meter // bars[i].division, answer=tail)
            )
        self.report["extra_returns"] = changed
        return changed
