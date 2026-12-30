"""Small audible and physical counterexamples for pre-selection planning."""

from types import SimpleNamespace
import unittest

import numpy as np

import planning
import rhythm
from arrange import Bar
from test_rhythm import hit


class Planning(unittest.TestCase):
    def setUp(self):
        self.bars = [Bar(i * 1.6, 1.6, 16, {}, 0.8) for i in range(4)]
        self.sim = np.eye(4)

    def compose(self, seed, alt, *, protected=(), anchors=(), links=None, blocks=(), sounds=None):
        proof = SimpleNamespace(at=lambda i, k: (sounds or {}).get((i, k), hit(0.3)))
        return planning.compose(
            seed,
            planning.palette([seed, alt, alt]),
            self.bars,
            ["drums"] * 4,
            anchors,
            proof,
            links or {},
            blocks,
            protected,
            [(0, 2), (2, 4)],
            self.sim,
        )

    def test_previous_bar_changes_the_cost_of_an_eighth(self):
        seed = {(0, 14): "1", (1, 0): "1", (1, 2): "2"}
        alt = dict(seed)
        alt[1, 2] = "1"
        result, log = self.compose(seed, alt)
        self.assertEqual(log["changes"][0]["reason"], "travel")
        self.assertEqual(result, alt)
        self.assertEqual(seed[1, 2], "2")

    def test_other_hand_cannot_pay_for_a_new_crossing(self):
        # Eighths restart on the lead hand but alternate in the other model.
        a = {(0, 0): "1", (0, 2): "2", (0, 4): "2"}
        b = {(0, 0): "1", (0, 2): "1", (0, 4): "2"}
        self.assertIsNone(planning.assess(a, b, self.bars))

    def test_adjacent_weak_attack_can_move_without_adding_notes(self):
        seed = {(0, 5): "1"}
        alt = {(0, 6): "2"}
        result, log = self.compose(seed, alt, sounds={(0, 6): hit(0.96, 4)})
        self.assertEqual(result, alt)
        self.assertEqual(log["changes"][0]["reason"], "attack")
        for kwargs in [dict(anchors=set(seed)), dict(protected={0})]:
            result, _ = self.compose(seed, alt, sounds={(0, 6): hit(0.96, 4)}, **kwargs)
            self.assertEqual(result, seed)

    def test_breath_strong_voice_and_late_attack_are_excluded(self):
        seed = {(0, 5): "1"}
        alt = {(0, 6): "2"}
        for source, dest in [
            (hit(0.3), dict(hit(), breath=True)),
            (hit(0.3), hit(1, 23)),
            (dict(hit(0.3), voice=0.8), hit()),
            (dict(hit(0.3), held=True), hit()),
        ]:
            self.assertEqual(
                self.compose(seed, alt, sounds={(0, 5): source, (0, 6): dest})[0], seed
            )

    def test_cadence_and_accent_spacing_survive_a_bar_line(self):
        source = {(1, 13): "1"}
        alt = {(1, 15): "1"}
        self.assertEqual(self.compose(source, alt, sounds={(1, 15): hit()})[0], source)
        source = {(0, 14): "1", (1, 0): "3"}
        alt = {(0, 15): "1", (1, 0): "3"}
        self.assertEqual(self.compose(source, alt, sounds={(0, 15): hit()})[0], source)

    def test_same_opening_different_ending_even_without_a_selected_link(self):
        self.sim[2, 0] = 0.90
        seed = {(0, 0): "1", (0, 2): "2", (0, 12): "2", (2, 0): "1", (2, 2): "2", (2, 10): "1"}
        locked, _ = planning.phrases(seed, self.bars, {}, [], ["lead"] * 4, self.sim)
        self.assertEqual(locked, {(0, 0), (0, 1), (2, 0), (2, 1)})
        self.assertEqual(self.compose(seed, {k: "1" for k in seed})[0][2, 2], "2")

    def test_return_restores_the_call_but_an_answer_is_not_forced(self):
        seed = {(0, 0): "1", (0, 2): "1", (2, 0): "1", (2, 2): "2"}
        found, log = self.compose(seed, {}, links={2: (0, 0.91)})
        self.assertEqual(found[2, 2], "1")
        self.assertEqual(log["changes"][0]["reason"], "return")
        blocks = [dict(source=1, first=3, last=3, kind="answer", similarity=0.94)]
        self.assertEqual(self.compose(seed, {}, links={2: (0, 0.91)}, blocks=blocks)[0], seed)

    def test_same_colors_or_silence_do_not_penalize_a_join(self):
        left = [[(0, 14)]] * 2
        right = [[(1, 0)]] * 2
        drafts = [{(0, 14): c, (1, 0): c} for c in "12"]
        cost = planning.crossings(left, right, drafts, self.bars)
        self.assertTrue(np.all(cost.diagonal() == 0))
        self.assertGreater(cost[0, 1], 0)
        self.assertEqual(planning.seam([], right[0], drafts, self.bars), 0)
        self.assertEqual(planning.seam(left[0], [(2, 0)], drafts, self.bars), 0)

    def test_mixed_grid_matches_normalized_opening(self):
        self.bars[1].division = 48
        self.sim[1, 0] = 0.85
        a = {(0, 0): "1", (0, 2): "2", (1, 0): "3", (1, 6): "2"}
        self.assertEqual(planning.calls(a, self.bars, self.sim), {(0, 1)})

    def test_guard_rejects_lost_rest_or_unselected_attack_even_when_cheaper(self):
        a = dict(
            bridges=0,
            max16=2,
            peak4=4,
            sticking={},
            vocabulary=dict(short_patterns={}),
            without_rest=dict(seconds=5),
            alignment=dict(weak=0, missed=0),
            repeated_bar_pct=None,
            arrangements={},
        )
        b = dict(a, without_rest=dict(seconds=7), alignment=dict(weak=0, missed=1))

        def assess(x, cost):
            return rhythm.evaluate_plan(
                {"Oni": (["10"], [], a)},
                {"Oni": (["10"], [], x)},
                dict(final=1, reasons=["score"], choice="stable"),
                dict(final=cost, reasons=[], courses={"Oni": {}}),
                self.bars,
                self.bars,
                self.sim,
            )

        self.assertCountEqual(assess(b, 0.5)["reasons"], ["Oni rest", "Oni missed"])
        self.assertFalse(assess(a, 1)["selected"])
        self.assertTrue(assess(a, 0.5)["selected"])

    def test_timing_and_color_are_distinguished_across_divisions(self):
        before = ["1020", "1020", "1020"]
        after = ["10002000", "20001000", "10020000"]
        self.assertEqual(rhythm.changed_bars(before, after), ([3], [2]))


if __name__ == "__main__":
    unittest.main()
