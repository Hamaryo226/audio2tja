"""Follow returns in the recording while keeping the last response free to change."""

import numpy as np


def plan(bars, hot, similarity):
    # Align the grid of phrases to a change of section, not to the length of leading silence.
    start = next((i for i, b in enumerate(bars) if len(b.hits) >= 3), 0)
    boundaries = [start] + [i for i in range(start + 1, len(bars)) if hot[i] != hot[i - 1]] + [len(bars)]
    blocks = []
    for start, stop in zip(boundaries, boundaries[1:]):
        i = start
        while i < stop:
            found = None
            for size in (16, 8, 4):
                if stop - i < size:
                    continue
                for j in range(i - size, -1, -1):
                    # Compare whole phrases, including peaks separated by a verse.
                    if hot[i] != hot[j] or hot[j + size - 1] != hot[j]:
                        continue
                    values = similarity.diagonal(i - j)[j : j + size]
                    if min(values[0], values[1]) < 0.68 or np.mean(values[:-1]) < 0.76:
                        continue
                    strength = float(np.mean(values[:-1]))
                    if not found or strength > found[0]:
                        found = (
                            strength,
                            j,
                            size,
                            values[-1] < 0.73
                            or abs(bars[i + size - 1].power - bars[j + size - 1].power) > 0.3,
                        )
                if found:
                    break
            if found:
                strength, j, width, answer = found
                entry = dict(
                    source=j + 1, similarity=round(strength, 4), kind="answer" if answer else "return"
                )
            else:
                width = min(4, stop - i)
                entry = dict(source=None, kind="opening" if i == start else "develop")
            blocks.append(dict(first=i + 1, last=i + width, **entry))
            i += width
    return blocks


def connect(links, blocks, bars, roles, similarity):
    result = links.copy()
    for part in blocks:
        if part["source"] is None:
            continue
        for i in range(part["first"] - 1, part["last"]):
            j = part["source"] - 1 + i - (part["first"] - 1)
            score = float(similarity[i, j])
            if part["kind"] == "answer" and i == part["last"] - 1:
                if score < 0.73 and result.get(i, (None,))[0] == j:
                    result.pop(i)
                continue
            if roles[i] != roles[j] or bars[i].division != bars[j].division or score < 0.79:
                continue
            if score + 0.025 >= result.get(i, (None, 0))[1]:
                result[i] = (j, score)
    return result


def breath(bars, blocks, hot, budgets, lower, roles, endurance):
    """Reduce only optional material where the recording itself leaves space."""
    if endurance:
        return budgets, []
    result = budgets.copy()
    eased = []
    for part in blocks:
        i = part["last"] - 1
        if i < 1 or i + 1 >= len(bars) or result[i] <= max(3, lower[i]):
            continue
        if part["kind"] == "return" or (hot[i] and hot[i + 1]):
            continue
        b = bars[i]
        if roles[i] not in ("vocal", "lead") and not hot[i + 1]:
            continue
        if any(k >= 0.75 * b.division and q >= 0.32 for k, (q, _) in b.hits.items()):
            continue
        if b.power > bars[i - 1].power * 0.87 and b.power > bars[i + 1].power * 0.78:
            continue
        result[i] -= 1
        eased.append(i + 1)
    return result, eased
