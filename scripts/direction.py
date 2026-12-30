"""Choose a musical direction for the song and a foreground part per phrase."""

import numpy as np
import stems

STYLES = ("auto", "song", "drive", "stream", "technical", "swing", "accent")
ROLES = ("vocal", "drums", "lead", "bass", "fx")


def describe(bars, f, meter, spans, requested):
    if requested not in STYLES:
        raise ValueError(f"未知の作譜タイプ — {requested}")
    evidence = []
    for b in bars:
        sub = b.division // meter
        for k, (q, j) in b.hits.items():
            bass, mid, lead, air = f.bands[j]
            evidence.append(
                (q, sub == 3, k % sub == 0, sub == 4 and k % 2 == 1, bass, mid + lead, air, b.time(k))
            )
    data = np.array(evidence)
    if not len(data):
        raise ValueError("有効な発音がありません")
    q, triplet, beat, fine, bass, lead, air, _ = data.T
    strong = q > np.percentile(q, 65)
    sync = float(np.average(fine, weights=q))
    shuffle = float(np.average(triplet, weights=q))
    pulse = float(np.mean(beat[strong])) if strong.any() else float(np.mean(beat))
    active = [b for b in bars if b.hits]
    rate = float(sum(q > 0.24) / max(1.0, sum(b.length for b in active)))
    contrast = float(np.std([b.power for b in bars]) / max(0.05, np.mean([b.power for b in bars])))
    bpm = float(np.median([60 * meter / b.length for b in active]))
    # The vocal stem must be active in many beats; a single shout is not a vocal song.
    parts = np.zeros((len(bars), 6))
    if f.parts is not None:
        for i, b in enumerate(bars):
            lo = max(0, round(b.start * stems.FPS))
            hi = round((b.start + b.length) * stems.FPS)
            if hi > lo and lo < len(f.parts):
                parts[i] = np.mean(f.parts[lo:hi], axis=0)
    voice = float(np.mean(parts[:, 0] > 0.10))
    scores = {
        "song": 0.25 + 0.77 * voice
        if f.separation == "demucs"
        else 0.30 + 0.28 * float(np.mean(lead > bass + air)),
        "drive": 0.18 + 0.67 * pulse + 0.22 * (bpm >= 165) - 0.58 * sync,
        "stream": 0.15 + 0.41 * (bpm >= 175) + 0.55 * min(1, max(0.0, (rate - 5) / 3)) - 0.35 * contrast,
        "technical": 0.14 + 2.02 * sync + 0.25 * contrast,
        "swing": 0.06 + min(1.0, shuffle * 3.4),
        "accent": 0.10 + 0.92 * contrast + 0.32 * float(np.mean(q > 0.95)),
    }
    order = sorted(scores, key=scores.get, reverse=True)
    style = order[0] if requested == "auto" else requested
    second = next(k for k in order if k != style)
    analysis = dict(
        style=style,
        secondary=second,
        style_scores={k: round(float(v), 3) for k, v in scores.items()},
        pulse=round(pulse, 3),
        syncopation=round(sync, 3),
        triplet=round(shuffle, 3),
        vocal_activity=round(voice, 3) if f.separation == "demucs" else None,
    )
    return analysis, parts


def roles_for(parts, spans, name, style, focus, f, secondary=None):
    edit = name == "Edit"
    roles = []
    normal = np.maximum(np.percentile(parts, 80, axis=0), 0.055)
    preferences = {
        "song": "vocal",
        "technical": "bass",
        "swing": "lead",
        "accent": "fx",
        "stream": "drums",
        "drive": "drums",
    }
    for a, b in spans:
        v, k, s, low, mel, fx = parts[a:b].mean(axis=0) / normal
        # Calibrate each part to its own activity scale. Hats should not
        # dominate just because they attack more often than the singer.
        weight = {"vocal": v, "drums": (k + s) / 2, "bass": low, "lead": mel, "fx": fx * 0.8}
        if edit:
            weight["drums"] *= 1.22
            weight["bass"] *= 1.08
            weight["vocal"] *= 0.72
        else:
            weight["vocal"] *= 1.35
            weight["lead"] *= 1.18
        preference = preferences[style]
        weight[preference] *= 1.17
        if secondary:
            weight[preferences[secondary]] *= 1.10
        role = max(weight, key=weight.get)
        if f.parts is None or max(weight.values()) < 0.025:
            role = "drums" if edit else "lead"
        if focus != "auto":
            role = focus
        if role == "vocal" and f.separation != "demucs":
            role = "lead"
        roles.extend([role] * (b - a))
    return roles


def shape(target, style):
    # Soft changes only. The star still determines the base load.
    if style == "stream":
        target["run16"] *= 1.18
        target["sixteenth"] += 5
    elif style == "drive":
        target["eighth"] += 8
        target["sixteenth"] -= 4
    elif style in ("technical", "swing"):
        target["sixteenth"] += 3
        target["run16"] *= 0.86
    elif style == "accent":
        target["big"] *= 1.6
    elif style == "song":
        target["density"] *= 0.98
        target["big"] *= 1.15
    target["style"] = style


EDIT_STYLES = ("auto", "reinforce", "alternate", "technical", "endurance", "reinterpret", "showcase")


def edit_mode(plan, requested):
    if requested not in EDIT_STYLES:
        raise ValueError(f"未知の裏譜面タイプ — {requested}")
    if requested != "auto":
        return requested
    return {
        "song": "alternate",
        "stream": "reinforce",
        "drive": "endurance",
        "technical": "technical",
        "swing": "reinterpret",
        "accent": "showcase",
    }[plan["style"]]


def edit_plan(mode, target, previous, roles, front, parts, spans, bars, meter, focus):
    """Keep the front course intact. Decide which strikes the other arrangement inherits."""
    target["edit_mode"] = mode
    if mode == "reinforce":
        if focus == "auto" and front:
            roles[:] = front
        return previous
    if mode == "alternate" and focus == "auto" and front:
        for a, b in spans:
            if roles[a] != front[a]:
                continue
            _, kick, snare, bass, lead, fx = parts[a:b].mean(axis=0)
            weight = {"drums": (kick + snare) * 0.5, "bass": bass, "lead": lead, "fx": fx * 0.60}
            weight.pop(front[a], None)
            alt = max(weight, key=weight.get)
            if weight[alt] > 0.035:
                roles[a:b] = [alt] * (b - a)
    if mode == "technical":
        target["sixteenth"] += 5
        target["run16"] *= 0.87
    elif mode == "endurance":
        target["run16"] *= 1.15
        target["eighth"] += 6
    elif mode == "showcase":
        target["big"] *= 1.55
    if mode in ("alternate", "reinterpret", "technical"):
        # Keep a small set of shared structural accents.
        return {
            (i, k): c
            for (i, k), c in previous.items()
            if k == 0
            or (k % (bars[i].division // meter) == 0 and bars[i].hits.get(k, (0,))[0] > 0.57)
            or bars[i].hits.get(k, (0,))[0] >= (0.92 if mode == "alternate" else 1.03)
        }
    return previous


# A musical treatment, not a claim about the artist's genre.
GENRES = ("auto", "anime", "pop", "vocaloid", "edm", "rock", "jazz", "hardcore", "traditional")
# Preferred front part, preferred response, relative amount of fast/large notes.
TREATMENT = {
    "anime": ("vocal", "drums", 1, 1.20),
    "pop": ("vocal", "bass", -2, 0.95),
    "vocaloid": ("vocal", "lead", 5, 0.90),
    "edm": ("drums", "bass", 2, 1.14),
    "rock": ("drums", "lead", 3, 1.00),
    "jazz": ("lead", "bass", 1, 0.85),
    "hardcore": ("drums", "fx", 6, 0.94),
    "traditional": ("lead", "drums", -2, 1.45),
}


def treatment(genre, plan, parts, duration):
    if genre not in GENRES:
        raise ValueError("ジャンル指定が不正です")
    if genre != "auto":
        return genre
    voice = plan.get("vocal_activity") or 0
    style = plan["style"]
    if style == "swing" or plan["triplet"] > 0.26:
        return "jazz"
    if voice > 0.38:
        if style == "stream" and plan["syncopation"] > 0.29:
            return "vocaloid"
        return "anime" if 80 <= duration <= 103 else "pop"
    if style == "stream" and plan["pulse"] > 0.42:
        return "hardcore"
    if style == "drive":
        return "rock"
    if style == "accent" and plan["pulse"] > 0.48:
        return "traditional"
    if parts[:, 3].mean() > parts[:, 4].mean() or style == "technical":
        return "edm"
    return "pop"


def apply_genre(genre, target, roles, parts, spans, edit, focus, f):
    main, answer, fast, big = TREATMENT[genre]
    target["genre"] = genre
    target["sixteenth"] += fast
    target["big"] *= big
    if focus != "auto" or f.parts is None:
        return
    preferred = answer if edit else main
    if preferred == "vocal" and f.separation != "demucs":
        return
    for a, z in spans:
        average = parts[a:z].mean(axis=0)
        q = stems.salience(average, preferred)
        if q >= max(0.045, stems.salience(average, roles[a]) * 0.85):
            roles[a:z] = [preferred] * (z - a)
