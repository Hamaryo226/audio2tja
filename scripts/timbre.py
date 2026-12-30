"""Conservative instrument-led color corrections, before the final movement pass."""

import instruments
import stems


def contrast(score, key, role):
    """A coincident cymbal and kick are ambiguous, not two strikes."""
    i, k = key
    b = score.bars[i]
    f = score.f
    q, j = b.hits.get(k, (0, None))
    if j is None or q < 0.25 or abs(f.times[j] - b.time(k)) > 0.026:
        return None
    data = instruments.at(f, b.time(k))
    kick, snare, hat, tom, crash, bass, _, pluck = data[:8]
    center = dict(kick=kick, tom=0.80 * tom, bass=bass * (1 if role == "bass" else 0.65))
    rim = dict(
        snare=snare,
        hat=0.82 * hat,
        crash=0.75 * crash,
        pluck=0.65 * pluck if role in ("lead", "fx") else 0.0,
    )
    low = max(center.values())
    high = max(rim.values())
    if max(low, high) < 0.67 or min(low, high) > 0.47 or abs(high - low) < 0.48:
        return None
    if role == "vocal" and stems.at(f, b.time(k))[0] > 0.62:
        return None
    tones = center if low > high else rim
    source = max(tones, key=tones.get)
    return ("2" if high > low else "1"), source, float(abs(high - low))


def adjust(score, roles, links):
    if getattr(score.f, "details", None) is None:
        return []
    choices = []
    inside = {key for run in score.runs if len(run) > 1 for key in run[1:-1]}
    for key, ink in score.ink.items():
        if key in score.frozen or links[key] or key in score.containing or key in inside:
            continue
        i, k = key
        signal = contrast(score, key, roles[i])
        if signal and ink != signal[0]:
            choices.append((signal[2], key, signal[1]))
    edits = []
    seen = set()
    for margin, key, source in sorted(choices, reverse=True):
        i, k = key
        if len(edits) >= len(score.ink) // 100:
            break
        if i in seen or any(
            score.ink[key] == score.ink[other]
            for neighbors in score.sticking
            for other, _ in neighbors[key]
        ):
            continue
        old = score.ink[key]
        score.flip({key})
        score.frozen.add(key)
        seen.add(i)
        edits.append(
            dict(bar=i + 1, slot=k, source=source, old=old, new=score.ink[key], margin=round(margin, 3))
        )
    return edits
