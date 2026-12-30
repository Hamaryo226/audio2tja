"""Synthetic counterexamples for paired and local rhythm decisions."""

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import listening
import rhythm
from arrange import Bar


def hit(strength=1.0, offset=0, part=0.5):
    return dict(
        onset=offset is not None,
        strength=strength,
        part=part,
        offset_ms=offset,
        pitch_change=False,
        voice=0.0,
        breath=False,
        held=False,
        source="mix",
    )


def sample(rows, *, moves=2, pressure=0.1, missed=3):
    return (
        rows,
        [],
        dict(
            bridges=0,
            hook_bars=[],
            evidence=[],
            alignment=dict(weak=0, missed=missed),
            sticking={
                k: dict(pressure=pressure, rapid_moves=[moves, 0])
                for k in ("alternate", "lead")
            },
            knowledge=dict(kept_bars=[]),
        ),
    )


def line(*ks):
    return "".join("1" if k in ks else "0" for k in range(16))


class LocalRhythm(unittest.TestCase):
    def recover(
        self, stable, proposal, lookup=None, held=(), shared=(), locked=(), rolls=()
    ):
        bars = [Bar(i * 1.6, 1.6, 16, {}, 0.72) for i in range(len(stable))]
        proof = SimpleNamespace(at=lambda i, k: (lookup or {}).get((i, k), hit()))
        stats = sample(stable)[2]
        stats["knowledge"]["kept_bars"] = list(locked)
        common = defaultdict(set)
        common[0].update(shared)
        return rhythm.recover(
            stable, proposal, stats, bars, proof, common, set(held), rolls
        )

    def test_rejecting_pair_does_not_discard_improved_attack(self):
        x = sample([line(0, 8)])
        y = sample([line(0, 4, 8)], missed=2)
        a = dict(Oni=x, Edit=sample([line(0, 8)]))
        b = dict(Oni=y, Edit=sample([line(0, 8)], pressure=0.105))
        verdict = listening.compare(a, b)
        self.assertEqual(verdict["whole_choice"], "stable")
        self.assertLess(verdict["proposed"], verdict["stable"])
        self.assertEqual(verdict["reasons"], ["Edit alternate", "Edit lead"])
        self.assertEqual(verdict["courses"]["Oni"]["cost_delta"]["missed"], -0.22)
        r = self.recover(x[0], y[0])
        self.assertEqual(r["accepted"][0]["added"], [4])
        self.assertEqual(x[0], y[0])

    def test_score_only_is_logged_and_hard_limits_stay(self):
        x = sample([line(0, 8)])
        y = sample([line(0, 8)], missed=5)
        self.assertEqual(
            listening.compare(dict(Oni=x), dict(Oni=y))["reasons"], ["score"]
        )
        y[2]["sticking"]["lead"]["pressure"] = 0.105
        self.assertCountEqual(
            listening.compare(dict(Oni=x), dict(Oni=y))["reasons"],
            ["score", "Oni lead"],
        )

    def test_partial_bar_preserves_colors_and_declines_weak_addition(self):
        rows = ["2000000010000000"]
        r = self.recover(rows, [line(0, 4, 8, 12)], {(0, 12): hit(0.51)})
        self.assertEqual(rows[0], "2000100010000000")
        self.assertEqual(r["rejected"], {"weak_addition": 1})
        self.assertEqual(r["accepted"][0]["evidence"][0]["slot"], 4)

    def test_tied_displacement_is_not_split(self):
        rows = [line(0, 4, 12)]
        self.assertEqual(len(list(rhythm.proposals(rows[0], line(0, 5, 12)))), 1)
        r = self.recover(rows, [line(0, 5, 12)])
        self.assertEqual(r["rejected"], dict(accent=1))
        self.assertEqual(rows, [line(0, 4, 12)])

    def test_weak_interpolation_can_be_released_but_not_an_anchor(self):
        a = line(0, 4, 8)
        b = line(0, 8)
        weak = {(0, 4): hit(0.1, None, 0.1)}
        for option in [
            dict(locked=[1]),
            dict(held={(0, 4)}),
            dict(shared={4}),
            dict(rolls=[((0, 2), (0, 9), "5", 0.7)]),
        ]:
            rows = [a]
            self.assertFalse(self.recover(rows, [b], weak, **option)["accepted"])
        rows = [a]
        self.assertEqual(self.recover(rows, [b], weak)["accepted"][0]["removed"], [4])

    def test_special_notes_boundaries_and_mixed_grids(self):
        for x, y, why in [
            (["3000000010000000"], [line(0, 1, 8)], "spacing"),
            ([line(0, 8)], [line(0, 8) + "0" * 32], "grid"),
            ([line(0, 4, 8)], [line(0, 8)], "accent"),
            (
                [line(0, 8), "3000000010000000"],
                [line(0, 8, 15), "3000000010000000"],
                "spacing",
            ),
        ]:
            original = x.copy()
            self.assertIn(why, self.recover(x, y)["rejected"])
            self.assertEqual(x, original)

    def test_protects_rest_and_repeated_measure(self):
        rows = [line(0, 2, 4, 8, 10, 12)]
        r = self.recover(rows, [line(0, 2, 4, 6, 8, 10, 12)])
        self.assertIn("rest", r["rejected"])
        rows = [line(0, 4, 8, 12)] * 2
        self.assertIn(
            "protected", self.recover(rows, [line(0, 2, 4, 8, 12), rows[1]])["rejected"]
        )

    def test_disallow_moving_a_switch_even_if_totals_do_not_change(self):
        stat = dict(
            moves={"1": 2, "2": 3, "4": 4},
            busy_seconds=0.0,
            strain={"1": 1.0, "2": 2.0, "4": 2.0},
        )
        hands = {"alternate": dict(pressure=0.1), "lead": dict(pressure=0.1)}
        before = stat, hands, dict(alternate={(0, 1)}, lead=set())
        after = stat, hands, dict(alternate={(0, 3)}, lead=set())
        with patch.object(rhythm, "performance", return_value=after):
            self.assertEqual(rhythm.risk({}, [], before), "alternate")

    def test_repeated_prefix_is_preserved(self):
        x = [line(0, 4, 8), line(0, 4, 12)]
        stats = sample(x)[2]
        b = [Bar(i * 1.6, 1.6, 16, {}, 0.7) for i in range(2)]
        r = rhythm.recover(
            x,
            [line(0, 2, 4, 8), x[1]],
            stats,
            b,
            SimpleNamespace(at=lambda *args: hit()),
            defaultdict(set),
            set(),
            [],
            np.ones((2, 2)),
        )
        self.assertEqual(r["rejected"], {"protected": 1})

    def test_crossbar_triplet(self):
        rows = ["0" * 14 + "12", "2" + "0" * 15]
        bars = [Bar(i * 1.6, 1.6, 16, {}, 0.7) for i in range(2)]
        self.assertEqual(rhythm.shape(rhythm.events(rows), bars), (3, {"122": 1}))

    def test_protected_empty_slots_cannot_gain_an_attack(self):
        rows = [line(0, 8)]
        bars = [Bar(0, 1.6, 16, {}, 0.7)]
        result = rhythm.recover(
            rows,
            [line(0, 4, 8)],
            sample(rows)[2],
            bars,
            None,
            defaultdict(set),
            set(),
            [],
            protected={0},
        )
        self.assertEqual(result["rejected"], {"protected": 1})
        self.assertEqual(rows, [line(0, 8)])

    def test_triples_are_recounted_even_without_peak_refinement(self):
        bars = [Bar(0, 1.6, 16, {}, 0.7)]
        history = dict(kdk={}, kkk={})
        rhythm.refresh_history(
            rhythm.events(["212" + "0" * 13]),
            bars,
            dict(knowledge=dict(phrase_color=history)),
        )
        self.assertEqual(history["kdk"], dict(total=1, before=1, after=1))
        self.assertEqual(history["kkk"], dict(total=1, before=0, after=0))

    def test_exact_quarter_point_is_inside_the_allowed_margin(self):
        a = dict(Oni=sample([line(0, 8)], moves=0))
        b = dict(Oni=sample([line(0, 8)], moves=5))
        b["Oni"][2]["sticking"]["lead"]["rapid_moves"] = [0, 0]
        self.assertEqual(listening.compare(a, b)["choice"], "proposed")
        b["Oni"][2]["sticking"]["lead"]["rapid_moves"] = [1, 0]
        self.assertEqual(listening.compare(a, b)["reasons"], ["score"])

    def test_strong_note_cannot_be_traded_for_an_unsupported_fill(self):
        x = [line(0, 4, 12)]
        for bad in [hit(0.1, None, 0.1), hit(0.96, 32), dict(hit(), breath=True)]:
            test = self.recover(
                x, [line(0, 5, 12)], {(0, 4): hit(0.2, None, 0.2), (0, 5): bad}
            )
            self.assertFalse(test["accepted"])
            self.assertEqual(x, [line(0, 4, 12)])

    def test_a_swap_is_counted_once_and_both_events_are_reported(self):
        x = [line(0, 4, 12)]
        r = self.recover(x, [line(0, 5, 12)], {(0, 4): hit(0.2, None, 0.1)})
        self.assertEqual(x, [line(0, 5, 12)])
        self.assertEqual(len(r["accepted"]), 1)
        self.assertEqual(len(r["accepted"][0]["evidence"]), 2)

    def test_same_timing_different_colors_is_not_adoption(self):
        a = [line(0, 4, 12)]
        r = self.recover(a, [a[0].replace("1", "2")])
        self.assertEqual(a, [line(0, 4, 12)])
        self.assertFalse(r["accepted"])


if __name__ == "__main__":
    unittest.main()
