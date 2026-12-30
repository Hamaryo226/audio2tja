"""Vary repeated short fills only where the music changes."""

from collections import defaultdict

import hand_balance
import knowledge
import motifs


def develop(score, guide, links, similarity):
    history = defaultdict(list)
    edits = []
    budget = len(score.ink) // 120
    for run in score.runs:
        if not 4 <= len(run) <= 9:
            continue
        i, k = run[0]
        code = score.code(run)
        earlier = history[code]
        local = [j for j in earlier if 0 < i - j <= 32]
        earlier.append(i)
        if not local or len(edits) >= budget or motifs.cycle(code):
            continue
        if max(float(similarity[i, j]) for j in local) >= 0.78:
            continue
        original = guide.colors.get((16, code), -0.72)
        choices = []
        for n, key in enumerate(run[1:-1], 1):
            if key in score.frozen or links[key]:
                continue
            if key[1] * 4 % score.bars[key[0]].division == 0:
                continue
            cost = hand_balance.choice_cost(score, {key})
            if cost is None or cost > 0.5 or not hand_balance.keeps_shape(code, n):
                continue
            relief = hand_balance.gains(score, {key})
            if relief is None:
                continue
            alt = code[:n] + ("2" if code[n] == "1" else "1") + code[n + 1 :]
            if any(0 <= i - j <= 8 for j in history[alt]):
                continue
            if (16, alt) not in guide.colors:
                continue
            fit = guide.colors[16, alt] + guide.grouping.get(knowledge.shape(alt), 0)
            gain = min(0.84, 0.38 * len(local)) + 0.24 * (fit - original) + 0.16 * relief[0][0] - cost
            if gain > 0.12:
                choices.append((gain, key, alt))
        if choices:
            _, key, alt = max(choices)
            score.flip({key})
            score.frozen.add(key)
            earlier.pop()
            history[alt].append(i)
            edits.append(dict(bar=key[0] + 1, slot=key[1], before=code, after=alt))
    return edits
