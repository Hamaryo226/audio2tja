"""Run with python -B scripts/test_generate.py. No game files or external music required."""

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from functools import partial
from pathlib import Path
from unittest.mock import patch

import direction
import director
import coach
import nuance
import reference_source
import knowledge
import regions
import instruments
import revisions
import difficulty
import expression
import hands
import learn
import motifs
import preference
import vocal
import numpy as np
import phrasing
import phrase_color
import hand_balance
import peaks
import triple_color
import refine
import sections
import selection
import soundfile as sf
import stems
from analysis import FPS, Features, pitch_track
from arrange import Bar, climaxes, find_rolls
from difficulty import COURSES, TABLE, profile, statistics
from generate import generate as make_chart
from generate import generate_batch as make_batch

# Run the default regression suite offline, independently of model caches.
generate = partial(make_chart, separation="off")
generate_batch = partial(make_batch, separation="off")


def song(path, tempos=(120,), meter=4, swing=False, rest=False):
    rate = 22050
    t = 0.35
    events = []
    for bpm in tempos:
        for beat in range(8 * meter):
            if not rest or not 3 * meter <= beat < 4 * meter:
                events.append((t, 95 if beat % meter == 0 else 380, 0.85 if beat % meter == 0 else 0.46))
                events.append((t + (2 / 3 if swing else 0.5) * 60 / bpm, 2500, 0.19))
            t += 60 / bpm
    y = np.zeros(round(rate * t), dtype="float32")
    x = np.arange(int(0.07 * rate)) / rate
    for tick, pitch, gain in events:
        i = round(tick * rate)
        y[i : i + len(x)] += gain * np.sin(x * 2 * np.pi * pitch) * np.exp(-x * 48)
    sf.write(path, y, rate)
    return events


class Tests(unittest.TestCase):
    def band(self, n=8):
        bars = [Bar(0.1 + 1.6 * i, 1.6, 16, {}, 0.8) for i in range(n)]
        size = round((bars[-1].start + 1.6) * FPS)
        f = Features(
            np.array([]),
            np.array([]),
            np.zeros((0, 4)),
            np.ones(size),
            size / FPS,
            np.zeros((size, 6)),
            "demucs",
        )

        def hit(i, k, part=1, q=0.75):
            b = bars[i]
            t = b.time(k)
            b.hits[k] = (q, len(f.times))
            f.times = np.append(f.times, t)
            f.strength = np.append(f.strength, q)
            f.bands = np.vstack((f.bands, [q, 0, 0, 0]))
            f.parts[round(t * FPS) - 1, part] = q

        return bars, f, hit

    def test_short_groups_follow_timbre_and_recent_history(self):
        self.assertEqual(len(phrasing.short_patterns(5)), 32)
        keys = [(0, k) for k in range(3)]
        simple = phrasing._voice_run(keys, "221", [0.25] * 3, {}, 9, 155, False)
        other = phrasing._voice_run(keys, "221", [0.25] * 3, {}, 9, 155, False, history=["221"] * 9)
        self.assertEqual(simple, "221")
        self.assertNotEqual(other, simple)
        self.assertIn(other, phrasing.short_patterns(3))

    def test_changed_answer_survives_a_familiar_opening(self):
        bars, f, hit = self.band(5)
        for i in range(5):
            for k in (0, 2, 4, 8, 12):
                hit(i, k)
        events = {(i, k): "1" for i, b in enumerate(bars) for k in b.hits}
        events[4, 12] = "2"
        decisions = motifs.reuse(
            events, bars, f, 4, [(3, 1, 2)], np.full((5, 5), 0.87), set(), {}, 9, set()
        )
        self.assertTrue(decisions[-1]["answer"])
        self.assertEqual(events[4, 12], "2")

    def test_alternate_exchanges_only_supported_hits(self):
        bars, f, hit = self.band(1)
        hit(0, 2, 0, 0.50)
        hit(0, 3, 1, 0.92)
        front = {(0, 2): "2"}
        events = front.copy()
        args = (events, front, ["drums"], ["vocal"], bars, f, 4, set(), set())
        self.assertEqual(expression.alternate(*args, "reinforce"), [])
        self.assertEqual(expression.alternate(*args, "alternate"), [[1, 2, 3]])
        self.assertEqual(events, {(0, 3): "1"})
        self.assertEqual(front, {(0, 2): "2"})

    def test_vocal_envelope_uses_seconds_not_truncated_sample_hop(self):
        t = np.arange(44100 * 10) / 44100
        voice = np.sin(2 * np.pi * 220 * t) * (((t > 7) & (t < 8)) | ((t > 8.4) & (t < 9.4)))
        cues = vocal.analyze(voice, 44100, timings=[(1.0, False), (7.0, True), (8.4, False)])
        self.assertEqual(len(cues["attack"]), 2000)
        self.assertTrue(cues["hold"][1500])
        self.assertTrue(cues["breath"][1640])
        self.assertEqual(cues["report"]["confirmed_words"], 2)
        self.assertEqual(cues["report"]["repeated_words"], 1)
        self.assertNotIn("text", cues["report"])

    def test_vocal_opening_can_match_a_later_chorus(self):
        bars, f, hit = self.band()
        for i in (0, 1, 5, 6):
            for k in (0, 2, 4, 6, 8, 10):
                hit(i, k, 0, 0.85)
        f.vocals = {}
        self.assertEqual(refine.hook_groups(f, bars, [(5, 8)], 4), [[0, 5]])
        self.assertEqual(refine.hook_groups(f, bars, [(0, 3)], 4), [])

    def test_explicit_word_timing_cannot_fall_back_silently(self):
        with patch.dict("os.environ", {"TJA_WHISPER_MODEL": str(self.root / "missing")}):
            with self.assertRaises(RuntimeError):
                vocal.words(np.ones(8000), 8000, "whisper")
            self.assertEqual(vocal.words(np.ones(8000), 8000, "auto")[1], "acoustic")
        song(self.src)
        with self.assertRaises(ValueError):
            generate(self.src, self.dest, lyrics="whisper")

    def test_vocal_return_uses_local_spectrum_without_text(self):
        bars, f, hit = self.band(5)
        bins = np.random.default_rng(3).random((500, 18)).astype("float32")
        bins[245:325] = bins[5:85]
        f.vocals = {"spectrum": bins}
        self.assertEqual(vocal.returns(f, bars).get(3), 0)
        f.vocals = {"spectrum": np.zeros_like(bins)}
        self.assertFalse(vocal.returns(f, bars))

    def test_less_familiar_song_can_reuse_an_audible_reply(self):
        bars, f, hit = self.band(6)
        pred = {"sources": np.array([0, 0, 1, 2, 3, 1]), "repeat": np.array([0, 0, 0, 0, 0, 0.6])}
        ev = {(i, k): "1" for i in range(6) for k in range(i, i + 4)}
        self.assertEqual(motifs.single_returns(ev, bars, pred, []), [(5, 1, 1)])
        self.assertFalse(motifs.single_returns(ev, bars, pred, [dict(beats=4, bar=6)]))

    def test_learning_improves_a_held_out_signal(self):
        x = np.column_stack((np.ones(60), np.arange(60) % 2))
        y = x[:, 1]
        beta = learn.fit(x[:40], y[:40], np.ones(40))
        self.assertLess(np.mean((preference.predict(x[40:], beta) - y[40:]) ** 2), 0.02)
        self.assertTrue(all(np.isfinite(beta)))
        with self.assertRaises(ValueError):
            learn.fit(np.full((2, 1), np.nan), np.zeros(2), np.ones(2))

    def test_reference_reader_accounts_for_skipped_bars(self):
        bars = learn.measurements(
            "1000,\n5008,\n#MEASURE 2/4\n10,\n#MEASURE 4/4\n#BPMCHANGE 150\n#GOGOSTART\n3004,", 120, 0.0
        )
        self.assertEqual(len(bars), 2)
        self.assertEqual(bars[1][:3], (5.0, 150.0, True))
        self.assertEqual((bars[1][3][0], bars[1][3][12]), (1, 2))
        self.assertEqual(learn.measurements("1000,\n#BRANCHSTART p,0,0\n1000,", 120, 0), [])

    def test_model_dimensions_and_no_training_material_in_profile(self):
        doc = json.loads(preference.DEFAULT.read_text("utf8"))
        self.assertEqual(set(doc), {"features", "repeat_features", "sample", "validation", "weights"})
        for task in ("play", "don", "burst", "repeat"):
            self.assertLess(doc["validation"][task]["audio"], doc["validation"][task]["constant"])
        bad = self.root / "bad.json"
        doc["weights"]["don"] = []
        bad.write_text(json.dumps(doc), encoding="utf8")
        with self.assertRaises(ValueError):
            preference.load(bad)

    def test_learned_guidance_cannot_add_hits_to_silence(self):
        bars, f, hit = self.band(4)
        for i in (0, 2, 3):
            for k in range(0, 16, 2):
                hit(i, k)
        target = profile("Oni", 8, 150)
        target["learned"] = preference.evaluate(f, bars, 8, False, [False] * 4, 4, preference.load())
        self.assertEqual(target["learned"]["play"].shape, (4, 16))
        output = phrasing.choose(
            bars, f, 4, "Oni", 8, [False] * 4, set(), {}, target, "auto", [8] * 4, {}
        )
        self.assertFalse(output[1])
        self.assertIsNone(preference.evaluate(f, bars, 8, False, [False] * 4, 3, preference.load()))

    def test_real_rest_across_measures_preserves_landing_and_roll(self):
        bars, f, hit = self.band(12)
        for i, b in enumerate(bars):
            for k in range(0, 16, 2):
                hit(i, k, 1, 0.95 if k == 0 else 0.18)
        ev = {(i, k): "1" for i in range(len(bars)) for k in bars[i].hits}
        old = expression.real_time(ev, bars, [])["seconds"]
        pauses = expression.recovery(
            ev, bars, ["drums"] * 12, f, 7, [], [(0, 6), (6, 12)], False, {}, set()
        )
        self.assertTrue(pauses)
        self.assertTrue(all((i, 0) in ev for i in range(12)))
        self.assertLess(expression.real_time(ev, bars, [])["seconds"], old)
        rolls = [((0, 2), (0, 14), "5", 1.2)]
        self.assertEqual(expression.real_time({(0, 0): "1", (1, 0): "2"}, bars, rolls)["gaps"], 0)

    def test_upbeat_crosses_the_comma_as_one_figure(self):
        bars, f, hit = self.band(2)
        for i, k in ((0, 14), (0, 15), (1, 0)):
            hit(i, k)
        ev = {(0, 14): "2", (1, 0): "1"}
        self.assertFalse(expression.pickups(ev, bars, 4, {(0, 15)}, f, ["drums"] * 2, 9))
        self.assertEqual(expression.pickups(ev, bars, 4, set(), f, ["drums"] * 2, 9), [1])
        self.assertEqual(
            difficulty.vocabulary(dict(sorted(ev.items())), bars, 4)["short_patterns"], {"221": 1}
        )

    def test_sustained_vowel_stops_before_following_voice(self):
        bars, f, hit = self.band(2)
        hit(0, 0, 0)
        f.vocals = {key: np.zeros(len(f.energy)) for key in ("attack", "hold", "breath")}
        f.vocals["attack"][20] = 1
        f.vocals["hold"][40:250] = 1
        rolls, blocked, log = expression.held_notes(f, bars, [], set(), [False, True], False, False)
        self.assertEqual(len(rolls), 1)
        self.assertIn((0, 0), blocked)
        self.assertEqual(log[0]["action"], "held_voice")
        self.assertLess(bars[0].time(rolls[0][1][1]), 1.25)
        self.assertFalse(expression.held_notes(f, bars, [], set(), [False, True], True, False)[0])

    def test_genre_options_and_diagnostics(self):
        song(self.src)
        seen = set()
        for genre in direction.GENRES[1:]:
            result = generate(
                self.src, self.root / genre, course="pair", levels={"Oni": 8, "Edit": 9}, genre=genre
            )
            self.assertEqual(result["arrangement"]["genre"], genre)
            self.assertEqual(result["arrangement"]["genre_source"], "specified")
            self.assertEqual(len(result["courses"]["Edit"]["workload"]), 7)
            self.assertGreater(result["courses"]["Edit"]["workload"]["speed_p95"], 0)
            seen.add((self.root / genre / "chart.tja").read_bytes())
        self.assertGreater(len(seen), 1)

    def test_meter_does_not_erase_an_exposed_snare(self):
        bars, f, hit = self.band()
        hit(0, 0, 1, 0.9)
        hit(1, 0, 2, 1.0)
        f.bands[1] = [0, 0, 1, 0]
        self.assertLess(phrasing.pulse_bias(bars[0], 0, 4, f), -0.5)
        self.assertGreater(phrasing.pulse_bias(bars[1], 0, 4, f), 0.0)
        self.assertEqual(phrasing.pulse_bias(bars[0], 2, 4, f), 0.0)

    def test_two_bar_return_preserves_changed_ending(self):
        bars, f, hit = self.band(4)
        for i in range(4):
            for k in (0, 2, 4, 6, 8, 12):
                hit(i, k)
        hit(3, 14, q=1.3)
        sim = motifs.similarity(f, bars, 4)
        links = motifs.returns(bars, sim)
        self.assertEqual(links, [(2, 0, 2)])
        events = {(i, k): "1" if i < 2 else "2" for i, b in enumerate(bars) for k in b.hits}
        del events[2, 6]
        motifs.reuse(events, bars, f, 4, links, sim, set(), {}, 9, set())
        self.assertEqual(events[2, 6], "1")
        self.assertEqual(events[3, 14], "2")
        del events[2, 6]
        motifs.reuse(events, bars, f, 4, links, sim, {(2, 6)}, {}, 9, set())
        self.assertNotIn((2, 6), events)

    def test_echo_does_not_drop_inherited_landings(self):
        bars, f, hit = self.band(4)
        for i in range(4):
            for k in (0, 2, 4, 6, 8, 12):
                hit(i, k, q=0.5)
        ev = {(i, k): "1" for i, b in enumerate(bars) for k in b.hits}
        del ev[0, 4]
        motifs.reuse(ev, bars, f, 4, [(2, 0, 2)], np.ones((4, 4)), set(), {(2, 4): "1"}, 9, set())
        self.assertIn((2, 4), ev)

    def test_theme_links_a_short_run_to_a_later_fill(self):
        bars, f, hit = self.band()
        ev = {}
        for i, row in [(0, "112"), (2, "112"), (6, "11121")]:
            for k, c in enumerate(row):
                hit(i, k, q=0.35)
                ev[i, k] = c
        plan, protected = motifs.develop(ev, bars, 4, [False] * 6 + [True] * 2, set())
        self.assertEqual((plan["figure"], plan["introduction"], plan["development"]), ("112", 1, 7))
        self.assertEqual(ev[6, 2], "2")
        self.assertEqual(plan["practice"], 3)
        self.assertIn((6, 2), protected)
        self.assertEqual(ev[6, 4], "1")

    def test_intentional_loop_survives_alternating_hand_cleanup(self):
        bars, f, hit = self.band(1)
        rows = ["1221" * 4]
        self.assertEqual(phrasing._long_colors(rows[0], [0.4] * 16, 160, 9), rows[0])
        self.assertTrue(motifs.cycle("12112" * 3))
        self.assertFalse(motifs.cycle("1122" * 4))
        for k in range(16):
            hit(0, k, q=0.4)
        result = refine.movement(rows, bars, 9, adjust=True, f=f)
        self.assertEqual(rows, ["1221" * 4])
        self.assertEqual(result["deliberate_hits"], 16)
        self.assertGreater(result["rapid_switch_windows"], 0)

    def test_edit_directions_do_not_change_oni(self):
        song(self.src, (150,) * 2)
        first = None
        for mode in direction.EDIT_STYLES[1:]:
            dest = self.root / mode
            info = generate(self.src, dest, course="pair", levels={"Oni": 8, "Edit": 9}, edit_style=mode)
            self.assertEqual(info["arrangement"]["edit_style"], mode)
            chart = (dest / "chart.tja").read_text("cp932").split("#END")[0]
            if first is None:
                first = chart
            self.assertEqual(first, chart)
            for c in info["courses"].values():
                for test in c["sticking"].values():
                    self.assertEqual(test["lead_hits"] + test["other_hits"], c["notes"])

    def test_edit_selects_real_alternate_part_and_strong_anchors(self):
        bars, f, hit = self.band(2)
        hit(0, 0)
        hit(0, 1, q=0.2)
        parts = np.tile([0.05, 0.8, 0.6, 0.4, 0.1, 0.2], (2, 1))
        prev = {(0, 0): "1", (0, 1): "2"}
        roles = ["drums"] * 2
        prior = direction.edit_plan(
            "alternate", {}, prev, roles, roles.copy(), parts, [(0, 2)], bars, 4, "auto"
        )
        self.assertEqual(roles, ["bass"] * 2)
        self.assertEqual(prior, {(0, 0): "1"})
        self.assertEqual(len(prev), 2)

    def test_grid_reference_breaks_tie_only(self):
        sim = np.ones((4, 4))
        evidence = [(2.0, 0.3), (0.2, 1.0), (1.0, 1.0), (0.8, 2.0)]
        self.assertEqual(motifs.grid_choice(2, evidence, sim), (3, 0))
        self.assertEqual(motifs.grid_choice(3, evidence, sim), (4, None))
        self.assertEqual(motifs.grid_choice(2, evidence, np.eye(4)), (4, None))

    def test_arc_reassigns_only_supported_notes(self):
        bars, f, hit = self.band(8)
        for i, b in enumerate(bars):
            b.power = 0.3 if i < 4 else 0.9
            for k in range(0, 16, 2):
                hit(i, k)
        spans = [(0, 4), (4, 8)]
        plan = sections.arc(bars, spans, [False] * 4 + [True] * 4)
        self.assertEqual([x["section"] for x in plan], ["break", "peak"])
        new = sections.shape_arc(bars, spans, plan, np.full(8, 5), np.array([5] + [2] * 7))
        self.assertEqual(new[0], 5)
        self.assertEqual(new.sum(), 40)
        self.assertGreater(sum(new[4:]), 20)

    def test_balloons_need_an_arrival(self):
        bars, f, hit = self.band(2)
        rolls = [((0, 0), (0, 13), "7", 1.3)]
        self.assertEqual(refine.ornaments(rolls, bars, f, [False, True], 4, False)[0][2], "5")
        hit(1, 0, q=1.0)
        self.assertEqual(refine.ornaments(rolls, bars, f, [False, True], 4, False)[0][2], "7")

    def test_tonal_contour_never_fills_an_empty_slot(self):
        rate = 16000
        x = np.arange(rate) / rate
        y = np.where(x < 0.4, np.sin(2 * np.pi * 250 * x), np.sin(2 * np.pi * 375 * x))
        track = pitch_track(y[:, None], rate)
        self.assertAlmostEqual(np.nanmedian(track[30:45]) - np.nanmedian(track[5:15]), 7, delta=0.4)
        self.assertTrue(np.isnan(pitch_track(np.zeros((rate, 1)), rate)).all())
        bars, f, hit = self.band(1)
        hit(0, 0, 0)
        hit(0, 5, 0)
        f.pitch = track
        cues = phrasing.contour(f, bars, ["vocal"], 4)
        self.assertEqual(list(cues), [(0, 5)])
        self.assertGreater(cues[0, 5], 0.0)
        self.assertFalse(phrasing.contour(f, bars, ["drums"], 4))

    def test_local_windows_exclude_right_edge_and_cross_tempo_changes(self):
        bars, f, _ = self.band(3)
        bars[1].division = 48
        bars[2].division = 12
        bars[2].length = 1.2
        rows = ["1122" * 4, "100100200200" * 4, "1122" * 3]
        score = phrase_color.Score(rows, bars, f, set(), set())
        grid = peaks.Windows(score)
        counts, load = grid.measure(score)
        self.assertEqual(counts[2][2], 20)
        self.assertEqual(counts[1][2], 10)
        self.assertEqual(counts[2][26], 18)
        self.assertGreater(load[1][2], 0)
        for width in (1, 2, 4):
            for i, t in enumerate(grid.us):
                expected = sum(t <= a < t + width * 1_000_000 for a in grid.us[2:])
                self.assertEqual(counts[width][i], expected)

    def test_local_high_load_duration_merges_overlaps(self):
        t = np.arange(12) * 100_000
        self.assertEqual(peaks.busy_seconds(t[:9], 3_000_000), 0)
        self.assertAlmostEqual(peaks.busy_seconds(t, 3_000_000), 1.3)
        self.assertAlmostEqual(peaks.busy_seconds(t, 1_100_000), 0.2)
        self.assertAlmostEqual(peaks.busy_seconds(np.r_[t, t + 5_000_000], 9_000_000), 2.6)

    def test_peak_release_never_moves_a_switch_to_another_window(self):
        bars, f, _ = self.band(2)
        rows = ["1122" * 4, "0" * 16]
        score = phrase_color.Score(rows, bars, f, set(), set())
        before = score.ink.copy()
        grid = peaks.Windows(score)
        counts, pressure = grid.measure(score)
        report = {"returns": [], "ddk": {"strokes": []}, "hands": {"changes": []}}
        peaks.refine(score, np.eye(2), report)
        after, load = grid.measure(score)
        self.assertEqual(set(before), set(score.ink))
        self.assertLess(after[2].max(), counts[2].max())
        for width in (1, 2, 4):
            self.assertTrue(np.all(after[width] <= counts[width]))
            self.assertTrue(np.all(load[width] <= pressure[width] + 1e-8))
        for reset in (False, True):

            def changes(ink):
                return {
                    (key, hand)
                    for key, hand, prev, gap in hands.strokes(ink, bars, 4, reset)
                    if prev and gap < 0.27 and ink[key] != ink[prev]
                }

            self.assertTrue(changes(score.ink) <= changes(before))
        for a, k, c in report["peaks"]["changes"]:
            self.assertEqual(before[a - 1, k], c)
            self.assertNotIn(k, (0, 15))
        self.assertEqual(report["peaks"]["before"]["moves"]["2"], 14)
        self.assertTrue(report["peaks"]["clips"])

    def test_peaks_protect_real_accents_anchors_and_existing_corrections(self):
        bars, f, hit = self.band(3)
        rows = ["1122112211221122", "1122112211221122", "1122112211221122"]
        for k, c in enumerate(rows[0]):
            hit(0, k, part=int(c), q=0.99)
        fixed = {(2, k) for k in range(16) if k != 5}
        score = phrase_color.Score(rows, bars, f, {1}, fixed)
        original = score.ink.copy()
        report = {"returns": [], "hands": {"changes": [[3, 5, "2"]]}, "ddk": {"strokes": []}}
        peaks.refine(score, np.eye(3), report)
        self.assertEqual(score.ink, original)
        self.assertFalse(report["peaks"]["changes"])
        self.assertFalse(peaks.preserves_shape("122221", {5}))
        self.assertFalse(peaks.preserves_shape("1211121", {3}))

    def test_peak_relief_does_not_trade_one_hand_for_the_other(self):
        bars, f, _ = self.band(1)
        bars[0].length = 1.2
        score = phrase_color.Score(["1012" + "0" * 12], bars, f, set(), set())
        self.assertIsNone(peaks.relief(score, peaks.Windows(score), {(0, 0)}))
        # A closure contains every linked copy, including an indirect link.
        links = {0: {1}, 1: {0, 2}, 2: {1}}
        self.assertEqual(peaks.linked_changes({0}, links), {0, 1, 2})

    def test_hands_edits_match_the_full_cost_on_multiple_grids(self):
        bars, f, _ = self.band(3)
        for b, slots in zip(bars, (16, 48, 12)):
            b.division = slots
        rows = ["1000102010201012", "200100200100" + "0" * 33 + "200", "121021001020"]
        score = phrase_color.Score(rows, bars, f, set(), set())
        before = hands.compare(score.ink, bars, 4)
        keys = list(score.ink)
        checks = 0
        for a in keys:
            for b in keys:
                flip = {a, b}
                gain = hand_balance.gains(score, flip)
                if gain is None:
                    continue
                checks += 1
                score.flip(flip)
                after = hands.compare(score.ink, bars, 4)
                score.flip(flip)
                for style, (load, n) in zip(("alternate", "lead"), gain):
                    self.assertEqual(
                        n, sum(before[style]["rapid_moves"]) - sum(after[style]["rapid_moves"])
                    )
                    self.assertAlmostEqual(
                        load / len(keys),
                        before[style]["pressure"] - after[style]["pressure"],
                        delta=0.000101,
                    )
        self.assertGreater(checks, 10)

    def test_hands_reject_unfavorable_lead_hand_tradeoff(self):
        bars, f, _ = self.band(1)
        bars[0].length = 1.2
        score = phrase_color.Score(["1012" + "0" * 12], bars, f, set(), set())
        before = hands.compare(score.ink, bars, 4)
        self.assertIsNone(hand_balance.gains(score, {(0, 0)}))
        score.flip({(0, 0)})
        after = hands.compare(score.ink, bars, 4)
        self.assertLess(after["alternate"]["pressure"], before["alternate"]["pressure"])
        self.assertGreater(after["lead"]["pressure"], before["lead"]["pressure"])

    def test_ddk_protects_rim_accents_and_other_triples(self):
        bars, f, hit = self.band(10)
        rows = []
        for i, ink in enumerate(["112"] * 7 + ["212", "222", "111"]):
            k = i + 1
            rows.append("0" * k + ink + "0" * (13 - k))
            for ix in range(k, k + 3):
                hit(i, ix, part=(2 if ix == k + 2 else 1) if not i else 4, q=1 if not i else 0.2)
        guide = self.color_guide()
        guide.triple_share.update({"111": 0.25, "121": 0.10, "122": 0.08})
        score = phrase_color.Score(rows, bars, f, {1}, {(2, 4)})
        result = {"returns": []}
        hand_balance.refine(score, guide, [False] * 10, np.eye(10), result)
        codes = [score.code(r) for r in score.triples.values()]
        self.assertEqual(codes[:3], ["112"] * 3)
        self.assertEqual(codes[-3:], ["212", "222", "111"])
        self.assertEqual(result["ddk"]["before"], 7)
        self.assertEqual(result["ddk"]["after"], codes.count("112"))
        self.assertLess(codes.count("112"), 7)
        self.assertEqual((codes.count("212"), codes.count("222")), (1, 1))
        for name in ("alternate", "lead"):
            self.assertLessEqual(
                result["hands"]["after"][name]["pressure"], result["hands"]["before"][name]["pressure"]
            )

    def test_ddk_leaves_a_single_or_already_balanced_call(self):
        bars, f, _ = self.band(8)
        for n in (1, 2, 3):
            rows = ["0011200000000000"] * n + ["0011100000000000"] * (8 - n)
            guide = self.color_guide()
            guide.triple_share.update({"112": 0.4, "111": 0.4})
            score = phrase_color.Score(rows, bars, f, set(), set())
            before = score.ink.copy()
            report = hand_balance.adjust_ddk(score, guide, [False] * 8, defaultdict(set), np.eye(8))
            self.assertFalse(report["changes"])
            self.assertEqual(before, score.ink)

    def test_stream_relief_excludes_big_hits_and_protected_bars(self):
        bars, f, _ = self.band(18)
        rows = ["0" + "12211" + "0" * 10] * 18
        rows[0] = rows[0].replace("122", "124")
        score = phrase_color.Score(rows, bars, f, {1}, {(2, 3)})
        before = score.ink.copy()
        changes = hand_balance.ease_streams(score, defaultdict(set))
        self.assertTrue(changes)
        self.assertEqual(set(before), set(score.ink))
        self.assertTrue(all(i >= 4 and k == 3 for i, k, _ in changes))
        self.assertFalse(hand_balance.keeps_shape("11221", 1))
        self.assertFalse(hand_balance.keeps_shape("12221", 2))

    def test_eighths_have_distinct_sticking_costs(self):
        bars, f, hit = self.band(1)
        ev = {(0, k): ("1" if k % 4 == 0 else "2") for k in range(0, 16, 2)}
        data = hands.compare(ev, bars, 4)
        self.assertEqual(data["alternate"]["rapid_moves"], [0, 0])
        self.assertEqual(data["lead"]["rapid_moves"], [7, 0])
        self.assertGreater(data["lead"]["pressure"], data["alternate"]["pressure"])

    def test_stream_relief_keeps_real_attacks(self):
        bars, f, hit = self.band(2)
        ev = {(i, k): "1" for i in range(2) for k in range(16)}
        for i, k in ev:
            if (i, k) != (0, 13):
                hit(i, k)
        self.assertEqual(refine.relieve_bridges(ev, bars, 4, 10, {}, set()), [[1, 13]])
        self.assertEqual(len(ev), 31)

    def test_quiet_edges_keep_pickups_and_interior_rests(self):
        bars, f, hit = self.band()
        f.energy[:] = 0.1
        for k in range(0, 16, 2):
            hit(0, k, q=0.72 if k == 2 else 0.12)
        hit(6, 0, 0, 0.74)
        hit(7, 4, 4, 0.10)
        self.assertEqual(refine.quiet_edges(f, bars), {(0, 0), (7, 4)})
        f.parts[round(bars[-1].time(4) * FPS) - 1, 1] = 1.0
        self.assertEqual(refine.quiet_edges(f, bars), {(0, 0)})

    def test_roll_and_drum_reentry(self):
        bars, f, hit = self.band()
        rolls = [((0, 0), (0, 13), "7", 1.3)]
        occupied = {(0, k) for k in range(14)}
        self.assertEqual(refine.parts_under_roll(f, bars, rolls, occupied, True)[0], rolls)
        for k in (8, 9, 11, 12):
            hit(0, k)
        front, blocked, _ = refine.parts_under_roll(f, bars, rolls, occupied, False)
        self.assertEqual(front[0][1], (0, 6))
        self.assertIn((0, 6), blocked)
        self.assertNotIn((0, 8), blocked)
        self.assertEqual(refine.parts_under_roll(f, bars, rolls, occupied, True)[:2], ([], set()))
        self.assertEqual(len(occupied), 14)

    def test_hook_alignment_retains_response_and_respects_roll(self):
        bars, f, hit = self.band()
        for i in (0, 1, 4, 5):
            for k in (0, 1, 2, 4, 5, 6):
                hit(i, k, 0)
        groups = refine.hook_groups(f, bars, [(0, 2), (4, 6)], 4)
        self.assertEqual(groups, [[0, 4]])
        ev = {
            (0, 0): "1",
            (0, 4): "2",
            (0, 10): "2",
            (4, 0): "2",
            (4, 1): "1",
            (4, 4): "1",
            (4, 12): "1",
        }
        self.assertFalse(refine.align_hooks(f, bars, groups, ev, {(4, 2)}, 4, 8))
        self.assertEqual(refine.align_hooks(f, bars, groups, ev, set(), 4, 8), {0, 4})
        self.assertEqual([ev.get((0, k)) for k in range(8)], [ev.get((4, k)) for k in range(8)])
        self.assertEqual((ev[0, 10], ev[4, 12]), ("2", "1"))
        f.parts[:, 0] = 0
        f.parts[:, 1] = 1
        self.assertFalse(refine.hook_groups(f, bars, [(0, 2), (4, 6)], 4))

    def test_density_recovery_uses_only_real_attacks(self):
        bars, f, hit = self.band(10)
        for k in (1, 3, 9):
            hit(5, k)
        ev = {(i, k): "1" for i in range(10) for k in (0, 2, 4, 12)}
        target = profile("Edit", 10, 150)
        added = refine.restore_attacks(ev, bars, f, ["drums"] * 10, {(5, 1)}, target, 4, 10)
        self.assertEqual(added, [[6, 3]])
        self.assertNotIn((5, 9), ev)
        target["low"] = 1.0
        self.assertFalse(refine.restore_attacks(ev, bars, f, ["drums"] * 10, set(), target, 4, 10))

    def test_return_after_break_and_final_hits(self):
        bars, f, hit = self.band()
        bars[1].power = 0.1
        for k in (6, 9, 12):
            hit(2, k)
        hit(7, 12)
        hit(7, 14)
        events = {(1, 0): "1", (2, 6): "2", (7, 8): "2"}
        refine.landings(f, bars, events, {(2, 9)}, 9, 4)
        self.assertNotIn((2, 9), events)
        self.assertEqual(events[2, 6], "2")
        for k in ((2, 12), (7, 12), (7, 14)):
            self.assertIn(k, events)

    def test_rapid_switches_across_barline_keep_time_and_accents(self):
        bars, f, hit = self.band(2)
        rows = ["0000000011221122", "1122112200000000"]
        for k in range(8, 16):
            hit(0, k, q=1.0)
        original = rows.copy()
        before = refine.movement(rows, bars, 10)
        self.assertGreater(before["rapid_switch_windows"], 0)
        after = refine.movement(rows, bars, 10, adjust=True)
        self.assertLess(after["rapid_switch_windows"], before["rapid_switch_windows"])
        self.assertEqual(rows[0], original[0])
        self.assertEqual([i for i, c in enumerate(rows[1]) if c != "0"], list(range(8)))
        locked = original.copy()
        self.assertFalse(refine.movement(locked, bars, 10, {1}, True)["changes"])
        self.assertEqual(locked, original)

    def test_stream_preserves_uniform_timbre_but_answers_snare(self):
        bars, f, hit = self.band(1)
        rows = ["1111111100000000"]
        self.assertFalse(refine.movement(rows, bars, 10, adjust=True, f=f)["contrast_accents"])
        hit(0, 4, 2, 0.95)
        result = refine.movement(rows, bars, 10, adjust=True, f=f)
        self.assertEqual(result["contrast_accents"], [[1, 4]])
        self.assertEqual(rows[0], "1111211100000000")

    def test_locked_opening_does_not_requantize(self):
        f = Features(np.arange(6) / 12, np.ones(6), np.ones((6, 4)), np.ones(2 * FPS), 2)
        bars = [Bar(0, 2, 16, {}, 1)]
        charts = {"Edit": (["1110111000000000"], [], dict(level=10))}
        self.assertEqual(phrasing.tuplets(f, bars, 4, charts, {"Edit": {0}}), [])
        self.assertEqual(charts["Edit"][0][0], "1110111000000000")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        local = patch.object(reference_source, "LOCAL", self.root / "local.json")
        local.start()
        self.addCleanup(local.stop)
        self.src = self.root / "練習.wav"
        self.dest = self.root / "out"

    def test_seventh_rating_and_legacy_profile(self):
        song(self.src)
        generate(self.src, self.dest, course="pair", levels={"Oni": 8, "Edit": 9})
        path = self.dest / "chart.tja"
        legacy = coach.rating(path, "Edit", [4] * 6)
        new = coach.rating(path, "Edit", [4] * 6 + [5])
        self.assertNotIn("detail", legacy)
        self.assertEqual(new["ratings"]["big"], 5)
        self.assertEqual(len(new["detail"]["bars"]), len(revisions.rows_of(path)["Edit"]))
        result = coach.profile([legacy, new])["Edit"]
        self.assertEqual(result["samples"], 1)
        self.assertEqual(result["detail"]["big_mean"], 5)
        self.assertFalse(any(result["bias"]))
        with self.assertRaises(ValueError):
            coach.rating(path, "Edit", [4] * 6 + [0])

    def sample_library(self):
        # Deliberately opposite course distributions. The generated side must never be learned.
        titles = [f"song{i}" for i in range(6)]
        inventory = [dict(sha256=str(i), courses={"Oni": 8, "Edit": 9}) for i in range(6)]
        entries = []
        stats = []
        for c, color, lv in [("Oni", "DDKKD", 8), ("Edit", "KKDDK", 9)]:
            for name in titles:
                stats.append(
                    dict(
                        title=name,
                        course=c,
                        route="",
                        level=lv,
                        note_bpm=150,
                        repeat_color_pct=60,
                        tail_change_pct=25,
                    )
                )
            counts = dict.fromkeys(titles, 6)
            shared = dict(course=c, total=36, songs=6, counts=counts, gogo=50)
            entries.append(
                dict(
                    shared,
                    group="run",
                    key=color,
                    step=16,
                    length=5,
                    onset="拍頭",
                    landing="拍頭",
                    left="8分",
                    right="8分",
                    generated=999999,
                )
            )
            entries.append(
                dict(
                    shared,
                    group="cell",
                    key="D.K.|D.K.",
                    length=2,
                    ticks_per_beat=48,
                    ticks=[0, 24, 48, 72],
                    colors="DKDK",
                )
            )
        return dict(
            version=2,
            unit="quarter_note",
            patterns=entries,
            reference=dict(stats=stats, inventory=inventory),
        )

    def test_collection_blend_is_source_and_course_specific(self):
        import song_library

        def group(src, n, ink):
            return dict(
                source=src,
                n=n,
                course="Oni",
                level=8,
                genre="pop",
                bpm=160,
                stats=dict(big_pct=6, long_rate=1),
                evidence=dict(
                    colors={"16:" + ink: 3 * n},
                    up={ink: 3 * n},
                    rhythm={"1011": 3 * n},
                    before_mass={"D:拍頭": n},
                    after_mass={"D:拍頭": n},
                    before_time={"D:拍頭": 0.3 * n},
                    after_time={"D:拍頭": 0.4 * n},
                    big={"D:拍頭": n},
                ),
            )

        sample = dict(
            version=1,
            charts=1100,
            counts={"official": {"Oni": 1000}, "creative": {"Oni": 100}},
            groups=[group("official", 1000, "DDK"), group("creative", 100, "KKD")],
        )
        library = knowledge.Library(self.sample_library())
        reference = library.for_course("Oni", 8, 160, 4)
        for mode, inks in [("auto", {"112", "221"}), ("official", {"112"}), ("creative", {"221"})]:
            library.population = song_library.Population(sample, mode)
            prior = library.for_course("Oni", 8, 160, 4, "pop")
            self.assertEqual(set(prior.conditioned), inks)
            self.assertIn((4, 1, (0, 2, 3)), prior.rhythm)
            self.assertGreater(prior.accents["1", "拍頭"]["after_s"], 0.2)
            self.assertLessEqual(prior.population_weight, 0.68)
            self.assertFalse(library.for_course("Edit", 9, 160, 4).population_weight)
            self.assertFalse(library.for_course("Oni", 6, 160, 3))
            if mode == "auto":
                _, freq, _, _ = library.population.select("Oni", 8, 160, "pop")
                ratio = freq["colors"]["16:DDK"] / freq["colors"]["16:KKD"]
                self.assertTrue(2 < ratio < 2.5)
                a = song_library.context_score(prior, "112", "8分裏", "拍頭", False, False)
                b = song_library.context_score(prior, "112", "拍頭", "拍頭", False, False)
                self.assertGreater(a, b)
        self.assertFalse(reference.conditioned)
        sample["groups"][0]["source"] = "other"
        with self.assertRaises(ValueError):
            song_library.Population(sample, "auto")

    def test_collection_fixed_reference_and_missing_model(self):
        import song_library

        ref = self.root / "fixed.json"
        ref.write_text(json.dumps(self.sample_library()), "utf8")
        with (
            patch.object(song_library, "MODEL", self.root / "missing.json"),
            patch.object(reference_source, "DEFAULT", ref),
        ):
            self.assertEqual(reference_source.resolve(ref).report["collection"]["mode"], "off")
            self.assertEqual(
                reference_source.resolve(collection="off").report["collection"]["mode"], "off"
            )
            fallback = reference_source.resolve()
            self.assertEqual(fallback.report["collection"]["mode"], "unavailable")
            self.assertTrue(fallback.warnings)
            with self.assertRaises(ValueError):
                reference_source.resolve(collection="creative")
            with self.assertRaises(ValueError):
                reference_source.resolve(knowledge="off", collection="official")

    def test_collection_recovery_preserves_anchors(self):
        guide = knowledge.Library(self.sample_library()).for_course("Oni", 8, 150, 4)
        guide.population_weight = 0.6
        guide.population_stats = {"long_rate": 0}
        guide.maxrun = 24
        bars, f, hit = self.band(9)
        events = {}
        for i in range(9):
            for k in range(11):
                hit(i, k, q=0.36 if k == 5 else 0.9)
                events[i, k] = "1"
        events[0, 2] = "3"
        prior = {(1, 5): "1"}
        for endurance in (True, False):
            out = events.copy()
            guide.finish(out, bars, f, 4, prior, 8, {2}, [False] * 9, endurance)
            self.assertEqual(events.keys() - out.keys(), set() if endurance else {(3, 5)})
            self.assertEqual(out[0, 2], "3")

    def color_guide(self):
        guide = knowledge.Library(self.sample_library()).for_course("Edit", 9, 150, 4)
        guide.population_weight = 0.6
        guide.triple_share = {"212": 0.04, "112": 0.22, "222": 0.11, "211": 0.07}
        return guide

    def test_triple_balance_keeps_real_contrasts_locks_and_timing(self):
        bars, f, hit = self.band(6)
        rows = []
        for i, k in enumerate((0, 2, 4, 6, 8, 10)):
            rows.append("0" * k + "212" + "0" * (13 - k))
            for off, part in enumerate([2, 1, 2]):
                hit(i, k + off, part=part if i == 0 else 4, q=0.97 if i == 0 else 0.15)
        original = rows.copy()
        guide = self.color_guide()
        guide.approved = {1: rows[1]}
        phrase_color.resolve(
            rows, bars, f, guide, "Edit", ["vocal"] * 6, [False] * 6, np.eye(6), {2}, {(3, 6)}
        )
        r = guide.report["phrase_color"]["kdk"]
        self.assertEqual(r["before"], 6)
        self.assertEqual(r["after"], 4)
        self.assertEqual(rows[:4], original[:4])
        for x, y in zip(rows, original):
            self.assertEqual(x.replace("2", "1"), y.replace("2", "1"))
            self.assertLessEqual(sum(a != b for a, b in zip(x, y)), 1)

    def test_triple_balance_scope_and_lone_gesture(self):
        bars, f, _ = self.band(3)
        guide = self.color_guide()
        rows = ["0021200000000000", "0000212000000000", "0000002120000000"]
        original = rows.copy()
        for course, weight in [("Oni", 0.6), ("Edit", 0), ("Edit", 0.1)]:
            guide.population_weight = weight
            phrase_color.resolve(
                rows, bars, f, guide, course, ["vocal"] * 3, [False] * 3, np.eye(3), set(), set()
            )
            self.assertEqual(rows, original)
        report = phrase_color.balance(
            phrase_color.Score(rows[:1], bars[:1], f, set(), set()), self.color_guide()
        )
        self.assertFalse(report["changes"])

    def test_triple_balance_spans_barlines_and_excludes_longer_streams(self):
        bars, f, _ = self.band(4)
        rows = ["0" * 14 + "21", "2" + "0" * 15, "0021212000000000", "0000041200000000"]
        rows[1] = rows[1][0] + "0" * 47
        bars[1].division = 48
        score = phrase_color.Score(rows, bars, f, set(), set())
        self.assertEqual(len(score.triples), 2)
        self.assertEqual(score.triples[0, 14], ((0, 14), (0, 15), (1, 0)))
        phrase_color.balance(score, self.color_guide())
        self.assertEqual(score.code(score.triples[3, 5]), "212")

    def test_joint_triples_do_not_swap_one_excess_for_the_other(self):
        bars, f, hit = self.band(8)
        rows = []
        for i in range(8):
            k = 2 + i % 4 * 3
            sequence = "212" if i < 4 else "222"
            rows.append("0" * k + sequence + "0" * (13 - k))
            for z in range(k, k + 3):
                hit(i, z, part=4, q=0.12)
        guide = self.color_guide()
        guide.triple_share.update({"111": 0.19, "221": 0.21, "122": 0.07, "121": 0.09})
        original = rows.copy()
        phrase_color.resolve(
            rows, bars, f, guide, "Edit", ["mix"] * 8, [False] * 8, np.eye(8), set(), set()
        )
        info = guide.report["phrase_color"]
        actual = {
            (i + 1, k)
            for i, (a, b) in enumerate(zip(original, rows))
            for k, (x, y) in enumerate(zip(a, b))
            if x != y
        }
        reported = set()
        for field in ("kdk", "kkk"):
            report = info[field]
            self.assertEqual(report["before"], 4)
            self.assertLess(report["after"], 4)
            for (_, _, code), keys in zip(report["changes"], report["strokes"], strict=True):
                self.assertNotIn(code, ("212", "222"))
                self.assertIn(len(keys), (1, 2))
                reported.update(map(tuple, keys))
        self.assertEqual(actual, reported)
        self.assertEqual([r.replace("2", "1") for r in original], [r.replace("2", "1") for r in rows])

    def test_rim_triples_keep_real_snare_and_protected_notes(self):
        bars, f, hit = self.band(6)
        rows = []
        for i, k in enumerate((0, 2, 4, 6, 8, 10)):
            rows.append("0" * k + ("422" if i == 4 else "222") + "0" * (13 - k))
            for j in range(k, k + 3):
                hit(i, j, part=2 if not i else 4, q=0.99 if not i else 0.15)
        original = rows.copy()
        guide = self.color_guide()
        guide.approved = {1: rows[1]}
        phrase_color.resolve(
            rows, bars, f, guide, "Edit", ["mix"] * 6, [False] * 6, np.eye(6), {2}, {(3, 6)}
        )
        self.assertEqual(rows[:5], original[:5])
        self.assertNotEqual(rows[5], original[5])
        self.assertFalse(any("212" in row for row in rows))

    def test_rim_conversion_needs_audible_middle_and_headroom(self):
        bars, f, hit = self.band(2)
        guide = self.color_guide()
        guide.triple_share = {"212": 0.03, "222": 0.55, "112": 0.42}
        for i in range(2):
            for k in (2, 4):
                hit(i, k, part=2, q=1)
        rows = ["0021200000000000", "0021200100000000"]

        def changed():
            score = phrase_color.Score(rows, bars, f, set(), set())
            return triple_color.balance(score, guide)["212"]["changes"]

        self.assertFalse(changed())
        hit(0, 3, part=2, q=0.8)
        self.assertEqual(changed(), [[1, 3, "222"]])
        # Identical calls stay together, even if only one has a strong snare.
        rows[1] = "0021200000100000"
        self.assertFalse(changed())
        rows[1] = "0021200100000000"
        guide.triple_share["222"] = 0.08
        self.assertFalse(changed())

    def test_triple_context_crossing_padded_grid_and_neighbors(self):
        bars, f, _ = self.band(2)
        bars[1].division = 48
        rows = ["0" * 12 + "1021", "2" + "0" * 5 + "1" + "0" * 41]
        score = phrase_color.Score(rows, bars, f, set(), set())
        run = score.triples[0, 14]
        ticks = {i * 48 + k for i, row in enumerate(score.rowkeys) for k in row}
        self.assertEqual(triple_color.context(score, run, [True, False], ticks), "11111")

    def test_same_call_different_verses_and_crossing_answer(self):
        bars, f, _ = self.band(5)
        # The last two strokes are shared, but the next bar starts differently.
        rows = [
            "1000100020000022",
            "2000100000000000",
            "1000100020000022",
            "1000100000000000",
            "0022200000000000",
        ]
        sim = np.eye(5)
        sim[0, 2] = sim[2, 0] = 0.96
        guide = self.color_guide()
        phrase_color.resolve(rows, bars, f, guide, "Edit", ["mix"] * 5, [False] * 5, sim, set(), set())
        self.assertEqual(rows[0], rows[2])
        a, b, c = ((i, 2) for i in (0, 2, 4))
        groups = list(triple_color.recurring_groups({0: [(a,), (b,), (c,)]}, defaultdict(set), sim))
        self.assertEqual(sorted(map(len, groups)), [1, 2])

    def test_rare_triples_normalized_per_source_and_audited(self):
        import song_library

        def group(src, n, cases):
            return dict(
                source=src,
                n=n,
                course="Edit",
                level=9,
                genre="pop",
                bpm=160,
                stats={},
                evidence={},
                triples=cases,
            )

        groups = [
            group("official", 20, {"10011:KDK": 5, "00000:DDD": 95}),
            group("creative", 20, {"10011:KDK": 100, "00000:DDD": 900}),
        ]
        model = dict(
            version=1,
            charts=40,
            groups=groups,
            counts={s: {"Edit": 20} for s in ("official", "creative")},
        )
        for mode, share in [("official", 0.05), ("creative", 0.1), ("auto", 0.066)]:
            g = self.color_guide()
            song_library.Population(model, mode).apply(g, "Edit", 9, 160, "pop")
            self.assertAlmostEqual(g.triple_share["212"], share)
            self.assertGreater(g.triple_context["10011"]["212"], share)
            self.assertLess(g.triple_context["00000"]["212"], share)
        groups[0]["triples"] = {"11114:KDK": 5}
        with self.assertRaises(ValueError):
            song_library.Population(model, "auto")

    def test_recurring_call_does_not_erase_the_reply(self):
        bars, f, hit = self.band(2)
        rows = ["1000200010002000", "1000100020102000"]
        for i in range(2):
            for k in (0, 4, 8, 12):
                hit(i, k, part=4, q=0.6)
        guide = self.color_guide()
        before = rows.copy()
        phrase_color.resolve(
            rows, bars, f, guide, "Oni", ["vocal"] * 2, [False] * 2, np.ones((2, 2)), set(), set()
        )
        self.assertEqual(rows[0][:8], rows[1][:8])
        self.assertEqual([r[8:] for r in rows], [r[8:] for r in before])
        self.assertEqual(guide.report["phrase_color"]["returns"][0]["beats"], 2)

    def test_phrase_color_rejects_one_sided_or_unrelated_cues(self):
        bars, f, hit = self.band(2)
        a, b = "1000200010002000", "1000100010002000"
        guide = self.color_guide()
        for sim in (np.eye(2), np.ones((2, 2))):
            if sim[0, 1]:
                hit(0, 4, part=2, q=1)
                hit(1, 4, part=1, q=1)
            rows = [a, b]
            phrase_color.resolve(
                rows, bars, f, guide, "Oni", ["mix"] * 2, [False] * 2, sim, set(), set()
            )
            self.assertEqual(rows, [a, b])
        for code in "5678":
            row = code + b[1:]
            self.assertIn(0, phrase_color.Score([row], bars[:1], f, set(), set()).blocked)

    def test_distant_reprise_needs_a_recurring_phrase(self):
        bars, f, _ = self.band(21)
        guide = self.color_guide()
        a, b = "1000200010002000", "1000100010002000"
        sim = np.eye(21)
        sim[19, 0] = sim[0, 19] = 0.96
        for spans in [[], [(19, 0, 2)]]:
            rows = [a] + ["0" * 16] * 18 + [b, "0" * 16]
            phrase_color.resolve(
                rows, bars, f, guide, "Oni", ["mix"] * 21, [False] * 21, sim, {0}, set(), spans
            )
            self.assertEqual(rows[0], a)
            self.assertEqual(rows[19], a if spans else b)

    def test_repeated_phrase_cannot_recreate_kdk(self):
        bars, f, _ = self.band(2)
        rows = ["0021200010002000", "0011200010002000"]
        original = rows.copy()
        phrase_color.resolve(
            rows,
            bars,
            f,
            self.color_guide(),
            "Oni",
            ["mix"] * 2,
            [False] * 2,
            np.ones((2, 2)),
            set(),
            set(),
        )
        self.assertEqual(rows, original)

    def test_reference_palette_is_course_specific_and_isolated(self):
        sample = self.sample_library()
        book = knowledge.Library(sample)
        self.assertIsNone(book.for_course("Oni", 8, 150, 3))
        self.assertIsNone(book.for_course("Easy", 3, 150, 4))
        bars, _, _ = self.band(2)
        for c, n, expected in [("Oni", 8, "11221"), ("Edit", 9, "22112")]:
            prior = book.for_course(c, n, 150, 4)
            self.assertEqual(prior.report["same_star_near_bpm"], 6)
            self.assertIn((4, 2, (0, 2, 4, 6)), prior.rhythm)
            self.assertNotIn((3, 2, (0, 2, 4, 6)), prior.rhythm)
            keys = [(0, k) for k in range(4, 9)]
            palette = prior.run_palette(keys, bars, 4, "8分", "8分", False)
            self.assertEqual(max(phrasing.short_patterns(5), key=palette), expected)
            # Preserve a completely different string of strong notes.
            self.assertEqual(
                phrasing._voice_run(
                    keys, "12121", [1] * 5, {}, n, 150, False, palette=palette, amount=0.6
                ),
                "12121",
            )
        sample["patterns"][1]["ticks"] = [512]
        bad = self.root / "invalid.json"
        bad.write_text(json.dumps(sample), "utf8")
        with self.assertRaises(ValueError):
            reference_source.resolve(bad)

    def test_reference_revoice_keeps_times_accents_and_hook_locks(self):
        bars, f, hit = self.band(4)
        guide = knowledge.Library(self.sample_library()).for_course("Oni", 8, 150, 4)
        e = {}
        for i in range(3):
            for j, x in enumerate("11211"):
                hit(i, j + 4, q=0.26)
                e[i, j + 4] = x
        e[2, 7] = "3"
        original = e.copy()
        guide.finish(e, bars, f, 4, {}, 8, {1}, [False] * 4, False)
        self.assertEqual(e.keys(), original.keys())
        self.assertEqual(e[0, 7], "2")
        self.assertEqual(e[1, 7], "1")
        self.assertEqual(e[2, 7], "3")
        self.assertEqual(len(guide.report["revoiced"]), 1)

    def test_reference_repeat_keeps_a_changed_tail(self):
        bars, _, hit = self.band(5)
        e = {}
        for i in (0, 2, 4):
            for k in [0, 2, 4, 8, 12]:
                hit(i, k, q=0.4)
                e[i, k] = "1"
        e[2, 2] = "2"
        e[4, 2] = "2"
        e[4, 14] = e.pop((4, 12))
        guide = knowledge.Library(self.sample_library()).for_course("Oni", 8, 150, 4)
        original = set(e)
        decisions = guide.reprise(e, bars, 4, {2: (0, 0.91), 4: (0, 0.93)}, set(), {}, set())
        self.assertEqual(original, set(e))
        self.assertEqual((e[2, 2], e[4, 2]), ("1", "1"))
        self.assertEqual({d["beats"] for d in decisions}, {2, 4})

    def test_guide_mode_off_and_portable_fallback(self):
        song(self.src)
        a = generate(self.src, self.dest, course="pair", knowledge="off")
        self.assertEqual(a["knowledge"]["status"], "off")
        self.assertIsNone(a["courses"]["Oni"]["knowledge"])
        with patch.object(reference_source, "DEFAULT", self.root / "missing.json"):
            b = generate(self.src, self.root / "fallback", course="pair")
            self.assertEqual(b["knowledge"]["status"], "unavailable")
            self.assertTrue(b["warnings"])
            self.assertEqual(
                (self.dest / "chart.tja").read_bytes(),
                (self.root / "fallback" / "chart.tja").read_bytes(),
            )
            with self.assertRaises(OSError):
                reference_source.resolve(self.root / "missing.json")

    def test_guide_learns_only_available_courses_and_refreshes_after_addition(self):
        if not reference_source.BUILDER.exists():
            self.skipTest("repository dictionary compiler")
        src = self.root / "reference"
        src.mkdir()

        def chart(name, course):
            data = f"TITLE:{name}\nBPM:150\nCOURSE:{course}\nLEVEL:8\n#START\n1122100010102020,\n#END\n"
            (src / (name + ".tja")).write_text(data, "cp932")

        chart("A", "3")
        with patch.object(reference_source, "CACHE", self.root / "cache"):
            a = reference_source.resolve(reference_dir=src)
            self.assertEqual(a.report["status"], "rebuilt")
            self.assertEqual(a.report["eligible"], dict(Oni=1, Edit=0))
            self.assertIsNone(a.library.for_course("Edit", 9, 150, 4))
            self.assertEqual(reference_source.resolve(reference_dir=src).report["status"], "cached")
            base = next((self.root / "cache").glob("*.json"))
            old = base.read_bytes()
            reference_source.LOCAL.write_text(json.dumps(dict(reference_dir=str(src))), "utf8")
            with patch.object(reference_source, "DEFAULT", base):
                self.assertEqual(reference_source.resolve().report["status"], "current")
                chart("B", "edit")
                b = reference_source.resolve()
                self.assertEqual(b.report["status"], "rebuilt")
                self.assertEqual(b.report["eligible"], dict(Oni=1, Edit=1))
                self.assertEqual(reference_source.resolve().report["status"], "cached")
                (src / "invalid.tja").write_text("TITLE:bad", "utf8")
                self.assertTrue(reference_source.resolve().warnings)
                self.assertEqual(reference_source.resolve().report["status"], "fallback")
                with self.assertRaises(ValueError):
                    reference_source.resolve(reference_dir=src)
                self.assertEqual(old, base.read_bytes())

    def test_guide_and_player_for_one_audio_match_only(self):
        song(self.src)
        first = generate(
            self.src, self.dest, course="pair", levels={"Oni": 8, "Edit": 9}, knowledge="off"
        )
        chart = self.dest / "chart.tja"
        rating = coach.rating(chart, "Edit", [4] * 7)
        rating["marks"] = [dict(first=1, last=2, axis="sync", vote="like")]
        player = self.root / "player.json"
        archive = self.root / "archive.json"
        player.write_text(json.dumps(coach.profile([rating])), "utf8")
        archive.write_text(json.dumps([rating]), "utf8")
        index = regions.link(archive, [self.dest])
        bars = [Bar(x["start"], 240 / x["bpm"], x["slots"], {}, 1.0) for x in first["bars"]]
        wave = self.dest / "song.wav"
        feedback = regions.for_audio(index, wave, bars, 4, {"Edit": 9})
        self.assertEqual(set(feedback["Edit"]), {0, 1})
        self.assertFalse(regions.for_audio(index, wave, bars, 4, {"Edit": 8}))
        bars[0].start += 0.1
        self.assertNotIn(0, regions.for_audio(index, wave, bars, 4, {"Edit": 9})["Edit"])
        wave.write_bytes(b"not the same mix")
        self.assertFalse(regions.for_audio(index, wave, bars, 4, {"Edit": 9}))

    def test_batch_resolves_catalogue_once_and_reports_selection(self):
        catalog = self.root / "knowledge.json"
        catalog.write_text(json.dumps(self.sample_library()), "utf8")
        source = self.root / "batch"
        source.mkdir()
        song(source / "a.wav")
        song(source / "b.wav")
        with patch.object(reference_source, "load", wraps=reference_source.load) as load:
            generate_batch(
                source, self.dest, course="pair", knowledge=catalog, levels={"Oni": 8, "Edit": 9}
            )
        self.assertEqual(load.call_count, 1)
        for name in ("a", "b"):
            info = json.loads((self.dest / name / "analysis.json").read_text("utf8"))
            self.assertEqual(info["knowledge"]["songs"], 6)
            self.assertTrue(info["courses"]["Edit"]["knowledge"]["phrase_scores"])

    def test_accent_context_and_spacing(self):
        a = nuance.accent(0, 16, 4, "3", 0.8, 1, True)
        b = nuance.accent(6, 16, 4, "4", 0.4, 0.5, False)
        r = dict(
            kind="rating",
            chart="A",
            course="Edit",
            ratings={},
            traits=[0] * 6,
            detail=dict(
                bars=[[0] * 6],
                accents=[
                    dict(bar=1, slot=0, code="3", values=a.tolist()),
                    dict(bar=1, slot=6, code="4", values=b.tolist()),
                ],
            ),
            marks=[
                dict(first=1, last=1, axis="big", vote="like", slot=0),
                dict(first=1, last=1, axis="big", vote="issue", slot=6),
            ],
        )
        info = coach.profile([r])["Edit"]["detail"]
        self.assertGreater(nuance.accent_bonus(info, a), nuance.accent_bonus(info, b))
        self.assertEqual(info["quantity"], 0)
        self.assertEqual(info["marks"]["big"], {"like": 1, "issue": 1})
        self.assertLess(coach.profile([dict(r, amount="less")])["Edit"]["detail"]["quantity"], 0)
        with self.assertRaises(ValueError):
            coach.profile([dict(r, marks=[dict(r["marks"][0], slot=8)])])

    def test_region_only_feedback_is_separate_and_revisable(self):
        mark = dict(first=2, last=2, axis="patterns", vote="issue", memo="この区間")
        r = dict(
            kind="rating",
            chart="B",
            course="Oni",
            ratings={},
            traits=[0.4] * 6,
            detail=dict(bars=[[0] * 6, [0.5, 0.5, 0.6, 1, 0, 0]]),
            marks=[mark],
        )
        d = coach.profile([r, r])
        self.assertNotIn("Edit", d)
        self.assertEqual(d["Oni"]["samples"], 0)
        self.assertNotIn(mark["memo"], json.dumps(d, ensure_ascii=False))
        self.assertLess(d["Oni"]["detail"]["sections"]["body"][3], 0)
        self.assertEqual(d["Oni"]["detail"]["sections"]["intro"], [0] * 6)
        latest = dict(r, marks=[dict(mark, vote="like")])
        updated = coach.profile([r, latest])["Oni"]["detail"]
        self.assertGreater(updated["sections"]["body"][3], 0)
        self.assertEqual(updated["marks"]["patterns"], {"like": 1, "issue": 0})
        with self.assertRaises(ValueError):
            coach.profile([dict(r, marks=[dict(mark, last=3)])])

    def test_contextual_profile_applies_only_to_selected_course(self):
        song(self.src)
        r = dict(
            kind="rating",
            chart="C",
            course="Edit",
            ratings={"big": 4},
            traits=[0.5] * 6,
            detail=dict(bars=[[0] * 6, [0.5, 0.5, 0.6, 1, 0, 0]]),
            amount="more",
            marks=[dict(first=1, last=1, axis="sync", vote="issue")],
        )
        p = self.root / "p.json"
        p.write_text(json.dumps(coach.profile([r])))
        data = generate(
            self.src, self.dest, course="pair", levels={"Oni": 8, "Edit": 9}, player=p, review=True
        )
        self.assertFalse(data["courses"]["Oni"]["arrangements"]["detail_enabled"])
        self.assertTrue(data["courses"]["Edit"]["arrangements"]["detail_enabled"])
        self.assertGreater(nuance.settings(p, "Edit")["quantity"], 0)
        self.assertEqual(nuance.settings(p, "Oni"), {})

    def test_vote_for_candidates_and_offline_view(self):
        song(self.src)
        result = generate(
            self.src,
            self.dest,
            course="pair",
            review=True,
            make_preview=True,
            levels={"Oni": 8, "Edit": 9},
            title="<曲&>",
        )
        page = (self.dest / "review.html").read_text("utf8")
        self.assertNotIn("<曲&>", page)
        data = json.loads(page.split("const data=", 1)[1].split(";\n", 1)[0])
        self.assertEqual(data["title"], "<曲&>")
        for name, part in data["courses"].items():
            self.assertTrue((self.dest / part["track"]).is_file())
            scores = part["summary"]["arrangements"]["scores"]
            self.assertEqual(tuple(scores), director.DIRECTIONS)
            self.assertEqual(part["rate"]["chart"], coach.signature(self.dest / "chart.tja"))
            self.assertEqual(
                part["summary"]["notes"], len(coach.chip_map(self.dest / "chart.tja", name))
            )
        self.assertTrue(all(p["function"] for p in result["arrangement"]["phrases"]))
        self.assertEqual(result["instrument_cues"], [])

    def test_three_variants_without_edit_model(self):
        song(self.src, meter=3)
        d = generate(
            self.src,
            self.dest,
            course="pair",
            meter=3,
            candidates=3,
            corrections=None,
            levels={"Oni": 8, "Edit": 9},
            review=True,
        )
        self.assertEqual(len(d["courses"]["Edit"]["arrangements"]["scores"]), 3)
        self.assertFalse(list(self.dest.glob("preview*")))
        with self.assertRaises(ValueError):
            revisions.rows_of(self.dest / "chart.tja")
        with self.assertRaises(ValueError):
            generate(self.src, self.root / "bad", candidates=0)

    def test_editorial_validation_and_model_format(self):
        x = np.zeros((60, len(revisions.FIELDS)))
        x[:, 0] = 1
        x[30:, 1] = 1
        y = np.zeros((60, 3))
        y[30:, 0] = 1
        data = revisions.train([(x, y)] * 3)
        self.assertLess(data["validation"]["presence"]["predicted"], 0.1)
        self.assertFalse(any(data["coefficients"]["size"]))
        with self.assertRaises(ValueError):
            revisions.train([(x, y)] * 2)
        self.assertTrue(np.isfinite(revisions.model(revisions.DEFAULT)).all())
        path = self.root / "bad.json"
        path.write_text("{}")
        with self.assertRaises(ValueError):
            revisions.model(path)

    def test_editorial_dataset_checks_audio(self):
        song(self.src)
        generate(self.src, self.dest, course="pair", bpm=120, offset=-0.35, meter=4)
        alt = self.root / "other"
        shutil.copytree(self.dest, alt)
        a = self.dest / "chart.tja"
        b = alt / "chart.tja"
        _, (_, y) = revisions.dataset(a, b)
        self.assertEqual(np.nansum(abs(y)), 0)
        (alt / "song.wav").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "音源"):
            revisions.dataset(a, b)

    def test_chip_numbers_span_all_courses_and_nonjudged_digits(self):
        path = self.root / "chart.tja"
        path.write_text(
            "COURSE:Oni\n#START\n1000,\n0,\n#END\nCOURSE:Edit\n#START\n#BPMCHANGE 120\n0200,\n5081,\n#END\n",
            encoding="cp932",
        )
        self.assertEqual(coach.chip_map(path, "Edit"), {6: 1, 12: 2})
        data = dict(
            version=2,
            chartHash=coach.signature(path),
            course=4,
            judgements=[
                dict(chipNumber=6, judgement="お手付き"),
                dict(chipNumber=6, judgement="良"),
                dict(chipNumber=9, judgement=3, note="Roll"),
                dict(chipNumber=12, judgement=1),
                dict(chipNumber=12, judgement=1),
            ],
        )
        p = self.root / "replay.json"
        p.write_text(json.dumps(data))
        result = coach.replay_report(path, "Edit", p)
        self.assertEqual(result["bars"], [dict(bar=1, great=1), dict(bar=2, miss=1)])
        with self.assertRaises(ValueError):
            coach.replay_report(path, "Oni", p)
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            coach.replay_report(path, "Edit", p)

    def test_score_and_misses_are_not_preferences(self):
        p = self.root / "Score.dat"
        p.write_text(
            ' "Oni"\n  {\n Score=10\n Great=1\n Good=2\n Miss=3\n RollCount=4\n MaxCombo=5\n }\n "Edit"\n Score=20\n',
            encoding="cp932",
        )
        stats = coach.score_report("Oni", p)
        self.assertEqual(stats["Score"], 10)
        self.assertFalse(stats["chart_verified"])
        self.assertEqual(
            coach.profile([stats, dict(kind="best_replay", course="Oni", bars=[dict(miss=9)])]), {}
        )

    def test_only_explicit_contrasting_ratings_bias_matching_course(self):
        song(self.src)
        generate(self.src, self.dest, course="pair")
        chart = self.dest / "chart.tja"
        a = coach.rating(chart, "Oni", [1] * 6)
        b = dict(a, chart="second", traits=[1.0] * 6, ratings=dict.fromkeys(coach.QUESTIONS, 5))
        obj = coach.profile([a, a, b])
        p = self.root / "taste.json"
        p.write_text(json.dumps(obj))
        self.assertEqual(obj["Oni"]["samples"], 2)
        self.assertTrue(any(coach.bias(p, "Oni") > 0))
        self.assertFalse(coach.bias(p, "Edit").any())
        self.assertFalse(any(coach.profile([a])["Oni"]["bias"]))
        with self.assertRaises(ValueError):
            coach.rating(chart, "Oni", [0] * 6)
        chart.write_bytes(chart.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "変更"):
            coach.rating(chart, "Oni", [5] * 6)

    def test_follow_crossbar_runs_and_sticking(self):
        bars, _, _ = self.band(2)
        events = {k: "1" for k in [(0, 15), (1, 0), (1, 2), (1, 4), (1, 5)]}
        out = director.transitions(events, bars, 4)
        self.assertEqual(out["across_bars"], 1)
        self.assertEqual(out["two_one_two"], [2])
        self.assertEqual(out["connections"], {"2-1": 1, "1-2": 1})
        rows = ["0" * 13 + "112", "110" + "0" * 13]
        old = list(rows)
        director.retry_links(rows, bars, 4, {0}, set(), 8)
        self.assertEqual(old, rows)
        log = director.retry_links(rows, bars, 4, set(), set(), 8)
        self.assertEqual(log["kept"], [[1, 15]])
        self.assertEqual(rows[0][-1], "1")

    def test_last_syllable_or_independent_drum(self):
        bars, f, hit = self.band(2)
        hit(0, 0)
        hit(1, 12, 0, 0.80)
        hit(1, 13, 0, 0.43)
        f.vocals = {k: np.zeros(len(f.energy)) for k in ("attack", "hold", "breath")}
        f.vocals["attack"][round(FPS * bars[1].time(12))] = 1
        for drum in [False, True]:
            if drum:
                f.parts[round(FPS * bars[1].time(13)) - 1, 1] = 0.88
            e = {(0, 0): "1", (1, 12): "1", (1, 13): "1"}
            director.refine_edges(e, bars, f, 4, set(), [False] * 2, set(), 8, False, None)
            self.assertEqual((1, 13) in e, drum)
            if not drum:
                self.assertEqual(e[1, 12], "3")

    def test_subband_evidence_stays_silent_without_signal(self):
        sources = {k: np.zeros(16000, np.float32) for k in ("other", "bass", "drums", "vocals")}
        data = instruments.describe(sources, 16000)
        self.assertEqual(data.shape[1], len(instruments.NAMES))
        self.assertFalse(data.any())

    def test_review_index_and_personal_scoring(self):
        source = self.root / "input"
        source.mkdir()
        song(source / "sample #1 & 2.wav")
        p = self.root / "profile.json"
        p.write_text(json.dumps({"Edit": {"bias": [0.1] * 6}}))
        generate_batch(
            source, self.dest, course="pair", review=True, player=p, levels={"Oni": 7, "Edit": 9}
        )
        html = (self.dest / "index.html").read_text("utf8")
        self.assertIn("sample%20%231%20%26%202/review.html", html)
        self.assertIn("sample #1 &amp; 2", html)
        data = json.loads((self.dest / "sample #1 & 2" / "analysis.json").read_text("utf8"))["courses"]
        self.assertFalse(data["Oni"]["arrangements"]["personalized"])
        self.assertTrue(data["Edit"]["arrangements"]["personalized"])

    def test_audio_only(self):
        song(self.src, rest=True)
        original = self.src.read_bytes()
        result = generate(self.src, self.dest, make_preview=True)
        self.assertAlmostEqual(result["bpm"], 120, delta=0.2)
        self.assertAlmostEqual(result["offset"], -0.35, delta=0.02)
        self.assertEqual(result["meter"], 4)
        self.assertEqual(len(result["bars"]), 8)
        self.assertIsNone(result["bars"][3]["placed_error_ms"])
        self.assertLess(result["bars"][0]["placed_error_ms"], 20)
        self.assertEqual(len(result["courses"]), 4)
        self.assertLess(result["courses"]["Easy"]["notes"], result["courses"]["Oni"]["notes"])
        self.assertTrue(any(b["repeat_of"] for b in result["bars"]))
        chart = (self.dest / "chart.tja").read_text(encoding="cp932")
        self.assertIn("TITLE:練習", chart)
        self.assertTrue((self.dest / "preview.wav").is_file())
        for section in chart.split("#START")[1:]:
            rows = [s for s in section.splitlines() if s.endswith(",")]
            self.assertEqual(set(rows[3]), {"0", ","})
        with self.assertRaises(FileExistsError):
            generate(self.src, self.dest)
        self.assertEqual(original, self.src.read_bytes())

    def test_non_integer(self):
        song(self.src, (137.5,) * 3)
        result = generate(self.src, self.dest, course="Oni")
        self.assertEqual(list(result["courses"]), ["Oni"])
        self.assertAlmostEqual(result["bpm"], 137.5, delta=0.05)
        self.assertLess(abs(result["bars"][23]["start"] - (0.35 + 92 * 60 / 137.5)), 0.02)

    def test_tempo_change(self):
        song(self.src, (120, 150))
        bars = generate(self.src, self.dest)["bars"]
        self.assertAlmostEqual(bars[0]["bpm"], 120, delta=0.3)
        self.assertAlmostEqual(bars[9]["bpm"], 150, delta=0.3)
        self.assertAlmostEqual(bars[14]["start"], 16.35 + 6 * 1.6, delta=0.03)
        self.assertIn("#BPMCHANGE", (self.dest / "chart.tja").read_text(encoding="cp932"))

    def test_waltz(self):
        song(self.src, meter=3)
        result = generate(self.src, self.dest)
        self.assertEqual(result["meter"], 3)
        self.assertIn("#MEASURE 3/4", (self.dest / "chart.tja").read_text(encoding="cp932"))

    def test_shuffle_and_override(self):
        song(self.src, swing=True)
        auto = generate(self.src, self.root / "auto")
        self.assertEqual(auto["bars"][1]["slots"], 12)
        result = generate(self.src, self.dest, bpm=120, meter=4, offset=-0.35)
        self.assertEqual(result["offset"], -0.35)
        self.assertEqual(result["bars"][1]["slots"], 12)

    def test_sustained_note_and_balloon(self):
        song(self.src)
        audio, rate = sf.read(self.src)
        # A held tone leading into the second measure, in place of the initial hats.
        t = np.arange(2 * rate) / rate
        start = round(0.35 * rate)
        audio[start : start + len(t)] = 0.45 * np.sin(2 * np.pi * 330 * t)
        sf.write(self.src, audio, rate)
        result = generate(self.src, self.dest, bpm=120, meter=4, offset=-0.35)
        self.assertEqual(result["courses"]["Oni"]["balloons"], 1)
        self.assertTrue(result["courses"]["Easy"]["rolls"])

    def test_ogg_and_title(self):
        song(self.src, (90,))
        ogg = self.root / "demo.ogg"
        sf.write(ogg, *sf.read(self.src), subtype="VORBIS")
        result = generate(ogg, self.dest, title="練習🥁")
        self.assertEqual(result["title"], "練習?")
        self.assertAlmostEqual(result["bpm"], 90, delta=0.2)
        self.assertEqual((self.dest / "song.ogg").read_bytes(), ogg.read_bytes())
        self.assertTrue(result["warnings"])

    def test_level_drives_positions_and_preserves_anchors(self):
        song(self.src, (150,) * 3)
        levels = dict(Easy=3, Normal=4, Hard=6, Oni=8)
        result = generate(self.src, self.dest, levels=levels)
        charts = result["courses"]
        self.assertEqual([charts[k]["level"] for k in COURSES], list(levels.values()))
        self.assertTrue(
            all(charts[b]["notes"] > charts[a]["notes"] for a, b in zip(COURSES, COURSES[1:]))
        )
        for name in COURSES[1:]:
            self.assertGreaterEqual(charts[name]["shared_pct"], 95)
        self.assertLess(charts["Easy"]["density"], 1.5)
        self.assertGreater(charts["Normal"]["eighth_pct"], 0)
        single = generate(self.src, self.root / "single", course="Oni", levels=levels)
        self.assertEqual(single["courses"]["Oni"], charts["Oni"])
        low = generate(self.src, self.root / "low", course="Oni", levels={"Oni": 5})
        self.assertLess(low["courses"]["Oni"]["notes"], charts["Oni"]["notes"])

    def test_tempo_evidence(self):
        for tempo in (75, 90, 100, 180, 200):
            with self.subTest(tempo=tempo):
                song(self.src, (tempo,) * 2)
                result = generate(self.src, self.root / str(tempo))
                self.assertAlmostEqual(result["bpm"], tempo, delta=0.2)
                self.assertAlmostEqual(result["offset"], -0.35, delta=0.015)
        self.assertLess(profile("Oni", 7, 208)["mixed"], profile("Oni", 7, 135)["mixed"])

    def test_edit_and_terminal_gogo(self):
        song(self.src)
        result = generate(self.src, self.dest, levels={"Edit": 9}, ranges=[(1, 2), (5, 8)])
        self.assertEqual(result["gogo_ranges"], [[1, 2], [5, 8]])
        s = (self.dest / "chart.tja").read_text("cp932")
        self.assertEqual(s.count("#GOGOSTART"), 10)
        self.assertEqual(s.count("#GOGOEND\n0,\n#END"), 5)
        self.assertIn("COURSE:Edit\nLEVEL:9", s)
        with self.assertRaises(ValueError):
            generate(self.src, self.root / "bad", ranges=[(2, 5), (4, 7)])
        with self.assertRaises(ValueError):
            generate(self.src, self.root / "bad", levels={"Easy": 6})

    def test_distinguish_8ths_from_16ths_at_high_bpm(self):
        bars = [Bar(i * 240 / 193, 240 / 193, 16, {}, 1) for i in range(2)]
        events = {(0, 10): "1", (0, 12): "2", (0, 14): "1", (0, 15): "2", (1, 0): "2", (1, 2): "1"}
        stats = statistics(events, {}, 4, bars, 9, TABLE["Oni", 9], [])
        self.assertEqual(stats["max16"], 3)
        self.assertEqual(stats["fast_run"], 6)
        self.assertEqual(stats["mixed16_pct"], 50)

    def test_roll_spans_barline_and_stops_before_break(self):
        hits = [0, 4, 8, 12, 26, 28, 32, 36, 40, 44]
        bars = [
            Bar(i * 2.0, 2.0, 16, {k % 16: (1.0, j) for j, k in enumerate(hits) if k // 16 == i}, 1.0)
            for i in range(3)
        ]
        energy = np.ones(FPS * 6)
        f = Features(np.array(hits) / 8, np.ones(len(hits)), np.ones((len(hits), 4)), energy, 6.0)
        rolls, blocked = find_rolls(f, bars)
        self.assertEqual(len(rolls), 1)
        self.assertEqual(rolls[0][0], (0, 12))
        self.assertEqual(rolls[0][1][0], 1)
        self.assertIn((1, 0), blocked)
        f.separation = "demucs"
        f.parts = np.zeros((6 * FPS, 6))
        f.parts[2 * FPS, 0] = 1.1
        self.assertEqual(find_rolls(f, bars)[0], [])
        f.separation = "off"
        f.parts = None
        energy[2 * FPS : 3 * FPS] = 0
        self.assertEqual(find_rolls(f, bars)[0], [])

    def test_separated_climaxes(self):
        bars = [Bar(i * 2, 2, 16, {}, 1.0 if 8 <= i < 24 or 48 <= i < 64 else 0.15) for i in range(72)]
        self.assertEqual(len(climaxes(bars)), 2)
        for (a, b), peak in zip(climaxes(bars), [16, 56]):
            self.assertLessEqual(a, peak)
            self.assertGreater(b, peak)

    def test_folder_failure_isolated(self):
        folder = self.root / "album"
        folder.mkdir()
        song(folder / "ウ\u3099.wav")
        sf.write(folder / "silent.wav", np.zeros(120000), 22050)
        with self.assertRaisesRegex(ValueError, "1曲が失敗"):
            generate_batch(folder, self.dest)
        chart = next(self.dest.rglob("*.tja"))
        self.assertIn("TITLE:ヴ", chart.read_text("cp932"))
        with (self.dest / "summary.csv").open(encoding="utf-8-sig") as s:
            rows = list(csv.reader(s))
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(r[1] == "ERROR" for r in rows), 1)
        with self.assertRaises(FileExistsError):
            generate_batch(folder, self.dest)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for Vorbis encoding")
    def test_mp3_to_vorbis(self):
        song(self.src)
        mp3 = self.root / "曲.mp3"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(self.src), str(mp3)], check=True)
        r = generate(mp3, self.dest, ogg=True)
        self.assertEqual(sf.info(self.dest / "song.ogg").subtype, "VORBIS")
        self.assertAlmostEqual(r["bpm"], 120, delta=0.2)
        self.assertIn("WAVE:song.ogg", (self.dest / "chart.tja").read_text("cp932"))

    def test_cli_pair_and_legacy_levels(self):
        song(self.src, (150,) * 2)
        cli = Path(__file__).with_name("generate.py")
        for name, args, expected in [
            ("default", [], ["Oni", "Edit"]),
            ("pair", ["--levels", "7,9", "--preview"], ["Oni", "Edit"]),
            ("all", ["--levels", "3,4,6,8"], list(COURSES)),
            ("oni", ["--course", "Oni", "--level", "8"], ["Oni"]),
        ]:
            folder = self.root / name
            subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    str(cli),
                    str(self.src),
                    "-o",
                    str(folder),
                    "--separation",
                    "off",
                    "--reference-dir",
                    "off",
                    "--player",
                    "off",
                    *args,
                ],
                env={**os.environ, "AUDIO2TJA_HOME": str(self.root / "state")},
                check=True,
                stdout=subprocess.PIPE,
            )
            text = (folder / "chart.tja").read_text("cp932")
            self.assertEqual(
                [line[7:] for line in text.splitlines() if line.startswith("COURSE:")], expected
            )
            if name == "pair":
                self.assertIn("COURSE:Oni\nLEVEL:7", text)
                self.assertIn("COURSE:Edit\nLEVEL:9", text)
                for c in expected:
                    self.assertEqual(
                        sf.info(folder / f"preview-{c.lower()}.wav").frames, sf.info(self.src).frames
                    )

    def test_duplet_and_cross_bar_resolution(self):
        bars = [Bar(2 * i, 2, 16, {}, 1) for i in range(2)]
        ev = {(0, 2): "1", (0, 3): "2", (0, 14): "2", (0, 15): "2", (1, 0): "1", (1, 3): "1"}
        stats = phrasing.diagnostics(ev, bars, 4)
        self.assertEqual(
            (stats["pairs16"], stats["triples16"], stats["resolving_triples"], stats["upbeat_triples"]),
            (1, 1, 1, 1),
        )
        self.assertEqual(stats["even_run_pct"], 50)

    def test_recurring_beat_and_silence(self):
        hits = {k: (0.85, idx) for idx, k in enumerate((0, 2, 4, 6, 8, 10, 12, 14))}
        bars = [Bar(i * 2, 2, 16, hits if i != 2 else {}, 1 if i != 2 else 0) for i in range(6)]
        links = phrasing.phrase_links(bars)
        self.assertNotIn(2, links)
        self.assertIn(5, links)
        f = Features(np.arange(8) * 0.25, np.ones(8), np.ones((8, 4)), np.zeros(12 * FPS), 12.0)
        picks = phrasing.choose(
            bars,
            f,
            4,
            "Oni",
            8,
            [True] * 6,
            {(0, 0)},
            {},
            profile("Oni", 8, 120),
            "auto",
            [9] * 6,
            links,
        )
        self.assertEqual(picks[2], set())
        self.assertNotIn(0, picks[0])
        self.assertTrue(all(p <= hits.keys() for p in picks))

    def test_mixed_grid_preserves_roll_and_neighbor_times(self):
        f = Features(np.arange(6) / 12, np.ones(6), np.ones((6, 4)), np.ones(2 * FPS), 2)
        bars = [Bar(0, 2, 16, {}, 1)]
        charts = {
            "Oni": (["1010100050000080"], [], dict(level=8)),
            "Edit": (["1111100050000080"], [], dict(level=10)),
            "Hard": (["1000100050000080"], [], dict(level=5)),
        }
        phrasing.tuplets(f, bars, 4, charts)
        self.assertEqual(bars[0].division, 48)
        for name, (rows, _, _) in charts.items():
            self.assertEqual((rows[0][12], rows[0][24], rows[0][42]), ("1", "5", "8"))
            positions = [k for k, v in enumerate(rows[0][:12]) if v != "0"]
            self.assertEqual(
                positions, {"Oni": [0, 4, 8], "Edit": [0, 2, 4, 6, 8, 10], "Hard": [0]}[name]
            )

    def test_accent_response_without_crowding(self):
        bars = [Bar(0, 2, 16, {}, 1)]
        events = {(0, 0): "1", (0, 1): "1", (0, 4): "2", (0, 8): "1"}
        phrasing.accents(
            events,
            list(events),
            [0, 0.125, 0.50, 1.0],
            [(1.3, 0), (1.2, 1), (1.0, 2)],
            bars,
            4,
            {"big": 50},
        )
        self.assertEqual(list(events.values()), ["3", "1", "4", "1"])

    def test_high_tempo_and_audible_offbeats(self):
        song(self.src, (225,) * 3)
        result = generate(self.src, self.dest, course="pair", levels={"Oni": 8, "Edit": 10})
        self.assertAlmostEqual(result["bpm"], 225, delta=0.25)
        self.assertGreater(result["courses"]["Edit"]["shared_pct"], 80)

    def test_long_run_uses_accents_and_does_not_force_pairs(self):
        for length in range(4, 33):
            base = ("122121211" * 4)[:length]
            pattern = phrasing._long_colors(base, [1.0] * length, 165, 10, "1", "2")
            self.assertEqual(len(pattern), length)
            self.assertEqual(pattern[0:2], "12")
            self.assertTrue(set(pattern) <= set("12"))
        self.assertNotEqual(phrasing._long_colors("1111111", [0.1] * 7, 180, 9), "1111111")

    def test_recovery_protects_the_landing(self):
        bars = [
            Bar(i * 2.0, 2.0, 16, {k: (1.0 if k == 0 else 0.24, 0) for k in range(0, 16, 2)}, 0.9)
            for i in range(12)
        ]
        picks = [set(b.hits) for b in bars]
        spans = sections.phrases(bars, [False] * 12, {})
        self.assertEqual(sum(b - a for a, b in spans), 12)
        self.assertTrue(all(4 <= b - a <= 8 for a, b in spans))
        sections.breathe(picks, bars, 4, spans, {}, 8)
        self.assertTrue(all(0 in row for row in picks))
        self.assertTrue(any(len(row) < 8 for row in picks))
        self.assertLess(
            sections.continuous([(i, k) for i, row in enumerate(picks) for k in sorted(row)], bars, 4)[
                "seconds"
            ],
            12,
        )

    def test_hpss_and_candidates(self):
        song(self.src, (135,) * 2)
        r = generate(
            self.src,
            self.dest,
            course="pair",
            levels={"Oni": 8, "Edit": 9},
            separation="hpss",
            style="technical",
        )
        self.assertEqual(r["separation"], "hpss")
        self.assertEqual(r["arrangement"]["style"], "technical")
        sections_seen = []
        for part in r["arrangement"]["phrases"]:
            sections_seen.extend(range(part["first"], part["last"] + 1))
            for name in ["Oni", "Edit"]:
                self.assertNotEqual(part["roles"][name], "vocal")
                selected = part["selection"][name]
                self.assertEqual(set(selected["scores"]), set(selection.NAMES))
                self.assertIn(selected["choice"], selected["scores"])
        self.assertEqual(sections_seen, list(range(1, len(r["bars"]) + 1)))

    def test_masked_attacks_and_unchanged_clock(self):
        parts = np.zeros((301, 6))
        parts[99, 0] = 1.0
        parts[200, 1] = 1.0
        f = Features(
            np.array([0.0, 1.0]), np.ones(2), np.ones((2, 4)), np.ones(301), 1.5, parts, "demucs"
        )
        self.assertEqual(stems.add_onsets(f), 1)
        np.testing.assert_allclose(f.times, [0.0, 0.5, 1.0])
        self.assertGreater(
            stems.salience(stems.at(f, 0.5), "vocal"), stems.salience(stems.at(f, 0.5), "drums")
        )
        self.assertEqual(stems.add_onsets(f), 0)

    def test_boundary_can_outweigh_local_first_choice(self):
        scores = [[0.8, 0.9], [0.95, 0.2]]
        transitions = [np.array([[0.0, 0.0], [0.5, 0.0]])]
        self.assertEqual(selection.best_path(scores, transitions), [0, 0])

    def test_opt_in_demucs_overlap_seams(self):
        # Optional model-free DSP test using a known identity separator.
        from importlib.util import find_spec

        if find_spec("torch") is None:
            self.skipTest("torch not installed")

        class Identity:
            sources = ["mixture"]

            def __call__(self, signal):
                return signal[:, None]

        for size in [50, 800, 801, 1500, 1540]:
            x = np.linspace(-0.5, 0.5, size, dtype=np.float32)
            with patch("stems.model", return_value=(Identity(), 100)):
                parts, rate = stems.demix(x[:, None], 100)
            self.assertEqual(rate, 100)
            np.testing.assert_allclose(parts["mixture"], x, atol=1e-6)

    def test_role_switch_with_same_mix(self):
        import direction

        parts = np.array(
            [[1.0, 0.02, 0.01, 0.04, 0.04, 0.01]] * 4 + [[0.01, 0.7, 0.8, 0.06, 0.03, 0.04]] * 4
        )
        f = Features(np.array([]), np.array([]), np.array([]), np.array([]), 8.0, parts, "demucs")
        spans = [(0, 4), (4, 8)]
        roles = direction.roles_for(parts, spans, "Oni", "song", "auto", f)
        self.assertEqual(roles, ["vocal"] * 4 + ["drums"] * 4)
        self.assertEqual(direction.roles_for(parts, spans, "Edit", "drive", "bass", f), ["bass"] * 8)

    def test_crowded_accents_after_local_tuplets(self):
        from arrange import check_accent_spacing

        bars = [Bar(0, 2, 48, {}, 1), Bar(2, 2, 16, {}, 1)]
        rows = ["3" + "0" * 45 + "20", "4000100000000000"]
        self.assertEqual(check_accent_spacing(bars, rows, "Oni"), [[2, 0]])
        self.assertEqual(rows[0][0], "3")
        self.assertEqual(rows[1], "2000100000000000")

    def test_pair_ratio_ignores_last_odd_hit(self):
        bars = [Bar(0, 2, 16, {}, 1)]
        ev = {(0, k): c for k, c in enumerate("1122100012121") if c != "0"}
        self.assertEqual(phrasing.paired_long_pct(ev, bars, 4), 50)
        self.assertIsNone(phrasing.paired_long_pct({(0, 1): "1"}, bars, 4))

    def test_no_automatic_model_download(self):
        with patch("stems.cache_path", return_value=self.root / "absent.pt"):
            self.assertEqual(stems.backend("auto"), "hpss")
            with self.assertRaises(RuntimeError):
                stems.model.cache_clear()
                stems.model()

    def test_silence(self):
        sf.write(self.src, np.zeros(120000), 22050)
        with self.assertRaises(ValueError):
            generate(self.src, self.dest)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
