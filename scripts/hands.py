"""Estimate sticking for two playing styles. These are models, not observed inputs."""


def strokes(events, bars, meter, reset):
    """Yield the hand and its preceding stroke, including links across bar lines."""
    last = [None, None]
    hand = 0
    previous = None
    for key in events:
        i, k = key
        b = bars[i]
        beat = i * meter + k * meter / b.division
        time = b.time(k)
        if previous is None or beat - previous > 0.5001 or (reset and beat - previous >= 0.4999):
            hand = 0
        other, t = last[hand] or (None, time)
        yield key, hand, other, time - t
        last[hand] = key, time
        hand = 1 - hand
        previous = beat


def switch_cost(gap):
    return max(0.0, (0.26 - gap) / 0.13)


def evaluate(events, bars, meter, reset):
    """A lead-hand player restarts after eighths. A strict player alternates to a rest."""
    count = [0, 0]
    moves = [0, 0]
    quick = 0
    worst = 0.0
    cost = 0.0
    at = None
    for key, hand, other, gap in strokes(events, bars, meter, reset):
        count[hand] += 1
        if other is not None:
            switched = (events[other] in "24") != (events[key] in "24")
            moves[hand] += int(switched and gap < 0.27)
            quick += int(gap < 0.15)
            strain = max(0.0, (0.19 - gap) / 0.09) + switched * switch_cost(gap)
            cost += strain
            if strain > worst:
                worst = strain
                at = key[0] + 1
    return dict(
        lead_hits=count[0],
        other_hits=count[1],
        rapid_moves=moves,
        short_intervals=quick,
        pressure=round(cost / max(1, sum(count)), 4),
        peak_bar=at,
    )


def compare(events, bars, meter):
    return {
        name: evaluate(events, bars, meter, reset)
        for name, reset in [("alternate", False), ("lead", True)]
    }
