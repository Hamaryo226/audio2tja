"""Review overlapping bursts on the finalized Edit grid, without retiming hits."""

from collections import defaultdict

import numpy as np

import hand_balance
import hands


class Windows:
    """Half-open windows starting at every hit, independent of bars and BPM changes."""

    def __init__(self, score):
        self.keys = list(score.ink)
        self.at = {key: j for j, key in enumerate(self.keys)}
        self.us = np.array([round(1e6 * score.bars[i].time(k)) for i, k in self.keys], dtype=np.int64)
        self.stops = {s: np.searchsorted(self.us, self.us + s * 1_000_000) for s in (1, 2, 4)}
        n = len(self.keys)
        self.prev = np.arange(n)
        self.rapid = np.zeros(n, dtype=bool)
        self.cost = np.zeros(n)
        self.fixed = np.zeros(n)
        self.side = np.zeros(n, dtype=int)
        for j, (_, side, other, gap) in enumerate(hands.strokes(score.ink, score.bars, 4, False)):
            self.side[j] = side
            if other is None:
                continue
            self.prev[j] = self.at[other]
            self.rapid[j] = gap < 0.27
            self.cost[j] = hands.switch_cost(gap)
            self.fixed[j] = max(0.0, (0.19 - gap) / 0.09)

    def sums(self, values):
        prefix = np.r_[0, values.cumsum()]
        return {s: prefix[stop] - prefix[:-1] for s, stop in self.stops.items()}

    def switches(self, score):
        rim = np.array([score.ink[k] == "2" for k in self.keys])
        return self.rapid & (rim != rim[self.prev])

    def measure(self, score):
        changes = self.switches(score)
        return self.sums(changes), self.sums(self.fixed + changes * self.cost)

    def summary(self, counts, load, swaps):
        peak = int(counts[2].max())
        at = int(counts[2].argmax())
        return dict(
            moves={str(s): int(v.max()) for s, v in counts.items()},
            strain={str(s): round(float(v.max()), 4) for s, v in load.items()},
            start=round(float(self.us[at]) * 1e-6, 6),
            bar=self.keys[at][0] + 1,
            busy_seconds=busy_seconds(self.us[swaps], self.us[-1]),
            hand_max=[int(self.sums(swaps & (self.side == h))[2].max()) for h in (0, 1)],
            windows=int(np.count_nonzero(counts[2] == peak)) if peak else 0,
        )

    def clips(self, base, strain, current, load):
        """Report comparable intervals, including the remaining worst case at its own time."""
        clips = []
        for kind, seconds, values in (
            ("peak", 2, base[2]),
            ("remaining", 2, current[2]),
            ("burst", 1, base[1]),
            ("sustained", 4, base[4]),
            ("effort", 2, load[2]),
        ):
            if not values.any():
                continue
            j = int(values.argmax())
            last = int(self.stops[seconds][j]) - 1
            clips.append(
                dict(
                    kind=kind,
                    seconds=seconds,
                    start=float(self.us[j]) / 1e6,
                    first=self.keys[j][0] + 1,
                    last=self.keys[last][0] + 1,
                    before=int(base[seconds][j]),
                    after=int(current[seconds][j]),
                    pressure_before=round(float(strain[seconds][j]), 4),
                    pressure_after=round(float(load[seconds][j]), 4),
                )
            )
        return clips

    def timeline(self, base, current):
        """Compare the same 2s interval at each bar's original peak."""
        bars = {}
        for j, (i, _) in enumerate(self.keys):
            if i not in bars or base[2][j] > base[2][bars[i]]:
                bars[i] = j
        return [
            [i + 1, float(self.us[j]) / 1e6, int(base[2][j]), int(current[2][j])]
            for i, j in bars.items()
        ]


def busy_seconds(switches, last):
    """Duration until the final hit with at least ten switches in the preceding two seconds."""
    if len(switches) < 10:
        return 0.0
    # Each block of ten contributes [tenth switch, first switch + 2s).
    # Merge overlaps so several shifts of the same window are never counted twice.
    total = 0
    end = 0
    for a, b in zip(switches[9:], switches[:-9] + 2_000_000):
        stop = min(int(b), int(last))
        total += max(0, stop - max(int(a), end))
        end = max(end, stop)
    return round(total / 1e6, 3)


def linked_changes(seed, links):
    group = set(seed)
    todo = list(group)
    while todo:
        for other in links[todo.pop()] - group:
            group.add(other)
            todo.append(other)
    return group


def preserves_shape(code, positions):
    new = "".join(c if p not in positions else "1" if c == "2" else "2" for p, c in enumerate(code))
    if len(set(new)) < 2:
        return False
    # Count overlapping windows: extending four rims to five is still a regression.
    for token in ("11111", "2222", "1212121", "2121212"):
        n = len(token)
        if any(
            new.startswith(token, i) and not code.startswith(token, i)
            for i in range(max(0, min(positions) - n + 1), max(positions) + 1)
        ):
            return False
    return True


def proposals(score, linked, report):
    """Try a weak interior note or a pair of coordinated weak notes on one hand."""
    frozen = score.frozen.copy()
    frozen.update((i - 1, k) for i, k, _ in report["hands"]["changes"])
    index = {}
    for run in score.runs:
        # Also inspect weak connectors between runs, including ternary subdivisions.
        # An independent triple or the boundary of a long run stays as charted.
        if len(run) == 3:
            continue
        for pos, key in enumerate(run):
            if len(run) >= 4 and pos in (0, len(run) - 1):
                continue
            if key in frozen:
                continue
            i, k = key
            if k * 4 % score.bars[i].division == 0:
                continue
            if len(run) < 3 and (score.sound(key)[0] > 0.5 or score.sound(key)[2] > 0.45):
                continue
            index[key] = (run, pos)
    seen = set()
    for key, (run, pos) in index.items():
        seeds = [(key,)]
        if pos + 2 < len(run) - 1 and run[pos + 2] in index:
            seeds.append((key, run[pos + 2]))
        for seed in seeds:
            group = frozenset(linked_changes(seed, linked))
            if group in seen:
                continue
            seen.add(group)
            if any(k not in index for k in group):
                continue
            affected = defaultdict(set)
            for k in group:
                line, p = index[k]
                affected[line[0]].add(p)
            if any(len(pos) > 2 for pos in affected.values()):
                continue
            cost = hand_balance.choice_cost(score, group)
            if cost is None or cost > (0.55 if len(seed) == 1 else 0.42):
                continue
            yield (
                group,
                cost,
                [(index[k][0], affected[index[k][0][0]]) for k in group if len(index[k][0]) >= 4],
            )


def relief(score, windows, group):
    """Disallow any new rapid switch on either hand, even outside the target window."""
    removed = set()
    for mode, links in enumerate(score.sticking):
        for k in group:
            for other, _ in links[k]:
                if other in group:
                    continue
                if score.ink[other] == score.ink[k]:
                    return None
                if mode == 0:
                    removed.add(max(windows.at[k], windows.at[other]))
    return sorted(removed) if removed else None


def overlaps(windows, counts, load):
    """Prioritize the highest remaining 2s plateau, fast bursts and sustained pressure."""
    priority = np.zeros(len(windows.keys))
    for seconds, floor, scale in ((1, 5, 0.4), (2, 7, 1.0), (4, 12, 0.25)):
        moves = counts[seconds]
        effort = load[seconds]
        threshold = max(floor, int(moves.max()) - (1 if seconds == 1 else 2))
        crowded = np.maximum(0, moves - threshold + 1)
        hard = np.where(moves >= floor - 1, np.maximum(0.0, effort - 0.80 * effort.max()), 0.0)
        weights = scale * (crowded**2 + hard)
        if seconds == 2 and moves.max() >= floor:
            weights += 12 * (moves == moves.max())
        # A switch contributes to every window containing its destination.
        starts = np.searchsorted(windows.stops[seconds], np.arange(len(moves)), side="right")
        sums = np.r_[0.0, weights.cumsum()]
        priority += (sums[1:] - sums[starts]) / seconds
    return priority


def refine(score, similarity, report):
    if not score.ink:
        return
    grid = Windows(score)
    base, strain = grid.measure(score)
    switches = grid.switches(score)
    linked = hand_balance.keep_calls(score, similarity, report["returns"])
    choices = list(proposals(score, linked, report))
    current, load = base, strain
    changes = []
    occupied = set()
    budget = max(1, len(grid.keys) // 115)
    while choices and budget > 0:
        heat = overlaps(grid, current, load)
        if not heat.any():
            break
        best = None
        for group, cost, parts in choices:
            if len(group) > budget or occupied.intersection(group):
                continue
            removed = relief(score, grid, group)
            if not removed:
                continue
            if any(not preserves_shape(score.code(line), positions) for line, positions in parts):
                continue
            gain = sum(heat[j] * (1.0 + grid.cost[j]) for j in removed)
            if gain <= 1e-6:
                continue
            # Never concentrate more than two corrections in any two seconds.
            edits = sorted(grid.us[grid.at[k]] for k in group | occupied)
            if any(b - a < 2_000_000 for a, b in zip(edits, edits[2:])):
                continue
            rank = gain / len(group) / (1.0 + max(-0.3, cost))
            if best is None or rank > best[0]:
                best = rank, group
        if best is None:
            break
        group = best[1]
        changes.extend([i + 1, k, score.ink[i, k]] for i, k in sorted(group))
        score.flip(group)
        occupied.update(group)
        budget -= len(group)
        current, load = grid.measure(score)
    report["peaks"] = dict(
        before=grid.summary(base, strain, switches),
        after=grid.summary(current, load, grid.switches(score)),
        clips=grid.clips(base, strain, current, load),
        changes=sorted(changes),
        timeline=grid.timeline(base, current),
    )
    report["hands"]["after"] = hand_balance.metrics(score)
