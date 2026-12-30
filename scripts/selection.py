"""Compare complete proposals and their best connected path."""

from itertools import groupby

import hands
import planning
import director
import coach
import nuance
import numpy as np
import stems
import listening
import duels

NAMES = director.DIRECTIONS


def _measure(events, bars, f, meter, roles, prior, target, budget, links, start, stop):
    notes = sorted(key for key in events if start <= key[0] < stop)
    total = max(1, len(notes))
    # Compare every variant against the same foreground and the same density.
    candidates = {}
    for i in range(start, stop):
        b = bars[i]
        for k, (strength, _) in b.hits.items():
            part = stems.salience(stems.at(f, b.time(k)), roles[i]) if f.parts is not None else strength
            candidates[i, k] = min(1.0, 0.5 * strength + 0.6 * part)
    salient = {key for key, q in candidates.items() if q > 0.59}
    support = sum(candidates.get(key, 0) for key in notes) / total
    coverage = len(salient.intersection(notes)) / max(1, len(salient))
    anchors = {k for k in prior if start <= k[0] < stop}
    preserved = len(anchors.intersection(notes)) / max(1, len(anchors)) if anchors else 1.0
    agreement = []
    for i, k in notes:
        if i in links:
            j = links[i][0]
            if (j, k) in events:
                agreement.append(int(events[j, k]) % 2 == int(events[i, k]) % 2)
    echo = sum(agreement) / len(agreement) if agreement else 0.5
    times = np.array([bars[i].time(k) for i, k in notes])
    ticks = np.array([i * meter + k * meter / bars[i].division for i, k in notes])
    colors = np.array([int(events[key]) % 2 for key in notes])
    peak = max(np.searchsorted(times, times + 3.999999) - np.arange(len(notes)), default=0) / 4
    cost = 0.0
    if len(notes) > 2:
        # Two hits back is the same hand. Penalize sustained, rapid travel,
        # not the occasional deliberate crossing.
        moving = (times[2:] - times[:-2] < 0.23) & (colors[2:] != colors[:-2])
        cost += sum(max(0, len(list(g)) - 3) for yes, g in groupby(moving) if yes) / total
        regular = 0
        long_count = 0
        for run in np.split(colors, np.where(~np.isclose(np.diff(ticks), 0.25))[0] + 1):
            if len(run) < 5:
                continue
            long_count += 1
            if all(a == b for a, b in zip(run[::2], run[1::2])):
                regular += 1
            cost += max(0, len(run) - max(5, target["run16"] * 1.25)) / total
        # Repeated two-note cells are useful in moderation. Penalize a whole
        # phrase of them, not an individual easy-to-read figure.
        if long_count >= 3:
            allowance = 0.42 if target["run16"] < 14 else 0.24
            cost += 0.15 * max(0, regular / long_count - allowance)
    goal = sum(budget[start:stop])
    difference = abs(len(notes) - goal) / max(4, goal)
    overload = max(0, peak / target["peak"] - 1)
    unsupported = sum(k not in candidates for k in notes) / total
    sticking = hands.compare({key: events[key] for key in notes}, bars, meter)
    # A single lead hand can be overloaded by a long succession of eighths
    # even if perfectly alternating hands barely move.
    pressure = max(x["pressure"] for x in sticking.values())
    score = (
        1.5 * support
        + 0.85 * coverage
        + 0.6 * preserved
        + 0.22 * echo
        - 1.08 * cost
        - 0.85 * difference
        - 0.6 * overload
        - 0.42 * unsupported
        - 0.22 * pressure
    )
    if not notes and goal:
        score -= 3
    return float(score), notes


def _join(left, right, events, bars, meter, level):
    """Boundary penalty for abrupt hand changes, crowded accents and joined fills."""
    if not left or not right:
        return 0.0
    a, b = left[-1], right[0]
    gap = bars[b[0]].time(b[1]) - bars[a[0]].time(a[1])
    cost = 0.7 if gap < 0.145 and (events[0][a] in "34" or events[1][b] in "34") else 0.0
    if gap > 0.28:
        return cost
    notes = left[-24:] + right[:24]
    split = min(len(left), 24)
    times = [bars[i].time(k) for i, k in notes]
    colors = [int(events[int(idx >= split)][key]) % 2 for idx, key in enumerate(notes)]
    for j in (split, split + 1):
        if 2 <= j < len(notes) and times[j] - times[j - 2] < 0.225 and colors[j] != colors[j - 2]:
            cost += 0.085
    ticks = [i * meter + k * meter / bars[i].division for i, k in notes]
    first, last = split - 1, split
    if ticks[last] - ticks[first] <= 0.25001:
        while first > 0 and ticks[first] - ticks[first - 1] <= 0.25001:
            first -= 1
        while last + 1 < len(notes) and ticks[last + 1] - ticks[last] <= 0.25001:
            last += 1
        cost += 0.035 * max(0, last - first + 1 - {6: 4, 7: 5, 8: 9, 9: 16, 10: 24}[level])
    return cost + director.transitions_cost(left, right, events, bars, meter, level)


def best_path(scores, transitions):
    """Viterbi over phrase proposals. Earlier proposals win exact ties."""
    best = np.array(scores[0])
    parents = []
    for score, cost in zip(scores[1:], transitions):
        options = best[:, None] - cost
        parents.append(np.argmax(options, axis=0))
        best = np.max(options, axis=0) + score
    path = [int(np.argmax(best))]
    for parent in reversed(parents):
        path.append(int(parent[path[-1]]))
    return path[::-1]


def select(
    proposals,
    bars,
    f,
    meter,
    roles,
    prior,
    target,
    budget,
    links,
    spans,
    level,
    log,
    alternatives=None,
    personal=None,
    report=None,
):
    if alternatives is None:
        alternatives = [roles] * len(proposals)
    if personal is None:
        personal = np.zeros(len(coach.METRICS))
    scores = []
    transitions = []
    groups = []
    choice_bonuses = []
    for a, b in spans:
        batch = [
            _measure(events, bars, f, meter, roles, prior, target, budget, links, a, b)
            for events in proposals
        ]
        row = [s for s, _ in batch]
        if target.get("duels"):
            votes = [
                duels.bonus(
                    target["duels"], events, bars, meter, alternatives[j], a, b, target["player_hot"][a]
                )
                for j, events in enumerate(proposals)
            ]
            choice_bonuses.append(votes)
            row = [value + vote for value, vote in zip(row, votes)]
        guide = target.get("prior")
        bonuses = []
        if guide:
            for j, (_, notes) in enumerate(batch):
                value = guide.rank({k: proposals[j][k] for k in notes}, bars, meter)
                bonuses.append(round(value, 5))
                row[j] += value
            guide.report.setdefault("phrase_scores", []).append(bonuses)
        detail = target.get("player_detail")
        if detail:
            for j, proposal in enumerate(proposals):
                row[j] += nuance.phrase_bonus(
                    detail, proposal, bars, meter, a, b, target["player_hot"][a]
                )
        if np.any(personal):
            for j, (_, notes) in enumerate(batch):
                local = {k: proposals[j][k] for k in notes}
                row[j] += float(0.35 * (personal @ coach.traits(local, bars, meter, alternatives[j])))
        if "proof" in target:
            # Keep a common reference for each phrase. A different part may win
            # on its own attacks, but not at the expense of either sticking style.
            incumbent = int(np.argmax(row))
            proof = target["proof"]
            support = [
                listening.fit(notes, proof, alternatives[j]) for j, (_, notes) in enumerate(batch)
            ]
            cost = [
                hands.compare({k: proposals[j][k] for k in notes}, bars, meter)
                for j, (_, notes) in enumerate(batch)
            ]
            for j in range(len(row)):
                extra = sum(
                    max(0.0, cost[j][kind]["pressure"] - cost[incumbent][kind]["pressure"])
                    for kind in cost[j]
                )
                row[j] += support[j] - 0.35 * extra
        scores.append(row)
        keys = [k for _, k in batch]
        if groups:
            costs = [
                [
                    _join(left, right, (proposals[i], proposals[j]), bars, meter, level)
                    for j, right in enumerate(keys)
                ]
                for i, left in enumerate(groups[-1])
            ]
            costs = np.array(costs)
            if target.get("plan_seams"):
                costs += planning.crossings(groups[-1], keys, proposals, bars)
            transitions.append(costs)
        groups.append(keys)
    lengths = np.array([b - a for a, b in spans])
    path = best_path(np.array(scores) * lengths[:, None] / lengths.mean(), transitions)
    whole = []
    for j, events in enumerate(proposals):
        mean = np.average([row[j] for row in scores], weights=lengths)
        mean -= sum(cost[j, j] for cost in transitions) / len(path)
        whole.append(
            float(mean + director.judge(events, bars, meter, alternatives[j], target, budget, personal))
        )
    combo = {k: proposals[choice][k] for g, choice in zip(groups, path) for k in g[choice]}
    parts = [role for (a, b), choice in zip(spans, path) for role in alternatives[choice][a:b]]
    mixed = float(np.average([row[w] for row, w in zip(scores, path)], weights=lengths))
    mixed += director.judge(combo, bars, meter, parts, target, budget, personal)
    mixed -= sum(transitions[j - 1][path[j - 1], path[j]] for j in range(1, len(path))) / len(path)
    best = int(np.argmax(whole))
    if whole[best] > mixed:
        path = [best] * len(spans)
    if report is not None:
        report.update(
            scores={NAMES[j]: round(s, 5) for j, s in enumerate(whole)},
            combined=round(float(mixed), 5),
            choice=NAMES[path[0]] if len(set(path)) == 1 else "combined",
            unique=len({tuple(sorted(p.items())) for p in proposals}),
            personalized=bool(np.any(personal) or target.get("player_detail") or target.get("duels")),
            duel_scores=choice_bonuses,
            detail_enabled=bool(target.get("player_detail")),
        )
    selected = {}
    for i, w in enumerate(path):
        selected.update((k, proposals[w][k]) for k in groups[i][w])
        if log is not None:
            log.append(
                dict(
                    choice=NAMES[w],
                    scores={key: round(s, 4) for key, s in zip(NAMES, scores[i])},
                    boundary_cost=round(float(transitions[i - 1][path[i - 1], w]), 4) if i else 0.0,
                )
            )
    return selected
