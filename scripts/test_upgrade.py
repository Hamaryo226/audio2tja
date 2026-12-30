"""Regression coverage using only deterministic synthetic recordings and short grids."""

from pathlib import Path
import tempfile
import json
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np

import ab
import audio_cache
import coach
import compare
import difficulty
import duels
import generate
import listening
import phrase_color
import phrases
import reference_source
import revisions
import timbre
import variety
from analysis import Features, FPS
from arrange import Bar
from test_generate import song


def grid(n=8):
    bars = [Bar(0.1 + i * 1.6, 1.6, 16, {}, 0.7) for i in range(n)]
    samples = int((n * 1.6 + 1) * FPS)
    f = Features(
        np.array([]),
        np.array([]),
        np.zeros((0, 4)),
        np.ones(samples),
        samples / FPS,
        np.zeros((samples, 6)),
        "demucs",
        details=np.zeros((samples, 11)),
    )

    def hit(i, k, q=0.8, part=0):
        t = bars[i].time(k)
        bars[i].hits[k] = (q, len(f.times))
        f.times = np.append(f.times, t)
        f.strength = np.append(f.strength, q)
        f.bands = np.vstack([f.bands, [q, 0, 0, 0]])
        f.parts[round(t * FPS) - 1, part] = q
        if part in (1, 2):
            f.details[round(t * FPS) - 1, part - 1] = q

    return f, bars, hit


class Upgrade(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        local = patch.object(reference_source, "LOCAL", self.root / "state/local.json")
        local.start()
        self.addCleanup(local.stop)
        self.src = self.root / "test.wav"
        song(self.src, tempos=(150, 150, 150))

    def make(self, out, **options):
        return generate.generate(
            self.src,
            self.root / out,
            course="pair",
            levels=dict(Oni=8, Edit=9),
            separation="off",
            lyrics="off",
            **options,
        )

    def test_whole_rhythm_policy_is_reproducible_and_cache_independent(self):
        a = self.make("baseline", rhythm_policy="whole")
        verdict = a["arrangement"]["rhythm_comparison"]
        self.assertEqual(verdict["choice"], verdict["whole_choice"])
        self.assertNotIn("local", verdict)
        b = self.make("hybrid", rhythm_policy="auto", cache="require", review=True)
        self.assertEqual(b["arrangement"]["rhythm_comparison"]["whole_choice"], verdict["choice"])
        self.assertIn("rhythmReview", (self.root / "hybrid/review.html").read_text("utf8"))
        for row in compare.compare(self.root / "baseline", self.root / "hybrid", self.root / "test.csv"):
            self.assertTrue(row["same_features"])
            self.assertIn("B_recovered_bars", row)
        with self.assertRaises(ValueError):
            self.make("badpolicy", rhythm_policy="invalid")

    def test_phrase_planner_runs_before_ranking_only_after_rejection(self):
        import planning
        classic = self.make("classic", planning="classic", candidates=3)
        self.assertNotIn("planning", classic["arrangement"]["rhythm_comparison"])
        compare_whole = listening.compare

        def decline(a, b):
            result = compare_whole(a, b)
            result.update(choice="stable", whole_choice="stable", reasons=["score"])
            return result

        with patch.object(listening, "compare", side_effect=decline), patch.object(
            planning, "compose", wraps=planning.compose
        ) as compose:
            generated = self.make("phrase", cache="require", candidates=3)
            self.assertEqual(compose.call_count, 6)
            decision = generated["arrangement"]["rhythm_comparison"]["planning"]
            self.assertFalse(decision["selected"])
            self.assertIn("score", decision["reasons"])
            self.assertEqual(set(decision["courses"]), {"Oni", "Edit"})
            self.assertEqual(classic["audio_cache"]["features"], generated["audio_cache"]["features"])
        with self.assertRaises(ValueError):
            self.make("bad", planning="invalid")

    def test_cache_hit_matches_fresh_and_can_change_grid(self):
        a = self.make("a", bpm=150)
        with patch.object(audio_cache, "extract", side_effect=AssertionError):
            b = self.make("b", bpm=150, cache="require")
            c = self.make("c", bpm=149, cache="require")
        self.assertEqual(a["audio_cache"]["features"], b["audio_cache"]["features"])
        self.assertEqual(a["courses"], b["courses"])
        self.assertEqual(a["chart_sha256"], b["chart_sha256"])
        self.assertEqual(c["bpm"], 149)
        path = next((self.root / "state/audio").glob("*.npz"))
        with np.load(path, allow_pickle=False) as data:
            self.assertFalse({"audio", "wave", "lyrics", "text"} & set(data.files))
        song(self.src, tempos=(115,))
        with self.assertRaises(ValueError):
            self.make("other", cache="require")

    def test_cache_corruption_and_disable(self):
        self.make("off", cache="off")
        self.assertFalse((self.root / "state/audio").exists())
        self.make("saved")
        p = next((self.root / "state/audio").glob("*.npz"))
        p.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.make("bad", cache="require")
        self.assertEqual(self.make("rebuilt")["audio_cache"]["status"], "rebuilt")
        self.assertEqual(self.make("again", cache="refresh")["audio_cache"]["status"], "refresh")

    def test_complete_proof_and_estimate_for_each_course(self):
        d = generate.generate(
            self.src, self.root / "all", course="all", levels={"Edit": 9}, separation="off", review=True
        )
        for name, course in d["courses"].items():
            notes = course["evidence"]
            self.assertEqual(len(notes), course["notes"])
            self.assertEqual(sum(not n["onset"] for n in notes), course["bridges"])
            self.assertEqual(sum(course["alignment"]["sources"].values()), course["notes"])
            self.assertIn((name, course["difficulty_estimate"]["level"]), difficulty.TABLE)
        text = (self.root / "all/review.html").read_text("utf8")
        self.assertIn("proofListen", text)
        self.assertNotIn("@@DATA@@", text)

    def test_compare_rejects_changed_metadata_and_modified_charts(self):
        self.make("a", bpm=150)
        self.make("b", bpm=150, style="technical")
        a, b = self.root / "a", self.root / "b"
        self.assertEqual(len(compare.compare(a, b, self.root / "comparison.csv")), 2)
        left, right = compare.load(a), compare.load(b)
        right[0]["audio_cache"]["features"] = "modified"
        with self.assertRaises(ValueError):
            compare.check(left, right)
        right[0]["bars"][0]["start"] += 0.1
        with self.assertRaises(ValueError):
            compare.check(left, right, True)
        (b / "chart.tja").write_bytes(b"new")
        with self.assertRaises(ValueError):
            compare.load(b)

    def test_multiple_recordings_not_used_in_training(self):
        for i, (tempo, meter, shuffle) in enumerate(
            [((123, 123), 3, False), ((138, 138), 4, True), ((110, 155), 4, False)]
        ):
            song(self.src, tempo, meter, swing=shuffle, rest=i == 0)
            info = self.make(str(i), meter=meter)
            self.assertEqual(info["meter"], meter)
            self.assertTrue(all(c["notes"] > 0 for c in info["courses"].values()))

    def test_acoustic_guard_for_weak_connectors(self):
        f, bars, hit = grid(12)
        for k in (0, 2, 4, 8, 10, 12):
            hit(0, k)
        proof = listening.Evidence(f, bars)
        rows = ["1011100010101000"] + ["1010202010102000"] * 11
        hot = [False] * 12
        for locked, marks, prior in [
            ({0}, set(), {}),
            (set(), {(0, 3)}, {}),
            (set(), set(), {(0, 3): "1"}),
        ]:
            self.assertFalse(proof.adjust(rows.copy(), hot, locked, marks, prior, False, set()))
        edits = proof.adjust(rows, hot, set(), set(), {}, False, set())
        self.assertEqual([(x["bar"], x["slot"]) for x in edits], [(1, 3)])
        self.assertEqual(rows[0][3], "0")

    def test_instrument_ambiguity_and_frozen_hits(self):
        f, bars, hit = grid(1)
        hit(0, 2, 0.93, 1)
        score = phrase_color.Score(["0020000000000000"], bars, f, set(), set())
        self.assertEqual(timbre.contrast(score, (0, 2), "drums")[0], "1")
        f.details[round(bars[0].time(2) * FPS) - 1, 1] = 0.85
        self.assertIsNone(timbre.contrast(score, (0, 2), "drums"))

    def test_form_prefers_sixteen_bars_and_preserves_new_ending(self):
        f, bars, _ = grid(32)
        sim = np.eye(32)
        for i in range(15):
            sim[i, i + 16] = sim[i + 16, i] = 0.94
        blocks = phrases.plan(bars, [False] * 32, sim)
        last = blocks[-1]
        self.assertEqual(
            (last["first"], last["last"], last["source"], last["kind"]), (17, 32, 1, "answer")
        )
        links = phrases.connect({31: (15, 0.7)}, blocks, bars, ["lead"] * 32, sim)
        self.assertIn(16, links)
        self.assertNotIn(31, links)

    def test_phrase_rest_requires_space_and_keeps_endurance(self):
        f, bars, hit = grid(5)
        bars[3].power = 0.2
        args = (bars, [dict(kind="develop", last=4)], [False] * 5, [6] * 5, [3] * 5, ["vocal"] * 5)
        self.assertEqual(phrases.breath(*args, False)[0][3], 5)
        self.assertEqual(phrases.breath(*args, True)[0][3], 6)
        hit(3, 14)
        self.assertEqual(phrases.breath(*args, False)[0][3], 6)

    def test_fill_diversity_preserves_strong_repetition(self):
        f, bars, _ = grid(24)
        rows = ["0122110000000000"] * 24
        guide = SimpleNamespace(colors={(16, "12211"): 0, (16, "12111"): 1}, grouping={})

        def check(sim):
            s = phrase_color.Score(rows, bars, f, set(), set())
            return variety.develop(s, guide, defaultdict(set), sim)

        self.assertFalse(check(np.ones((24, 24))))
        self.assertTrue(check(np.eye(24)))

    def test_difficulty_uses_performance_not_declared_level(self):
        st = dict(level=6, density=7.9, peak4=12.5, max16=25, sixteenth_pct=45, mixed16_pct=50)
        result = difficulty.estimate("Edit", st, 160)
        self.assertEqual(result["level"], 10)
        self.assertEqual(st["level"], 6)
        self.assertEqual(result, difficulty.estimate("Edit", dict(st, level=9), 160))

    def test_pairwise_dedup_course_and_context(self):
        v = dict(
            kind="duel",
            version=1,
            course="Edit",
            first=2,
            last=3,
            a="A" * 64,
            b="B" * 64,
            axis="color",
            choice="A",
            left=[0.9] * len(duels.FIELDS),
            right=[0.2] * len(duels.FIELDS),
            section="body",
        )
        result = coach.profile([v, v])
        self.assertEqual(result["Edit"]["duels"]["votes"], 1)
        self.assertNotIn("Oni", result)
        self.assertEqual(duels.fit([v, dict(v, choice="tie")]), {})
        with self.assertRaises(ValueError):
            coach.profile([dict(v, last=20)])
        with self.assertRaises(ValueError):
            coach.profile([dict(v, left=[float("nan")] * len(duels.FIELDS))])
        self.assertEqual(
            result,
            coach.profile([dict(v, a=v["b"], b=v["a"], left=v["right"], right=v["left"], choice="B")]),
        )
        path = self.root / "profile.json"
        path.write_text(json.dumps(result), "utf8")
        d = self.make("personal", player=path)
        self.assertTrue(d["courses"]["Edit"]["arrangements"]["duel_scores"])
        self.assertFalse(d["courses"]["Oni"]["arrangements"]["duel_scores"])

    def test_ab_rejects_identical_versions(self):
        self.make("a")
        with self.assertRaises(ValueError):
            ab.create(self.root / "out", folders=(self.root / "a", self.root / "a"))
        self.assertFalse((self.root / "out").exists())

    def test_terminal_gogo_is_not_a_ninth_bar_but_still_counts_for_replay(self):
        song(self.src)
        d = self.make("end", ranges=[(5, 8)], review=True)
        path = self.root / "end" / "chart.tja"
        rows = revisions.rows_of(path)
        padded = revisions.rows_of(path, include_padding=True)
        self.assertEqual(len(d["bars"]), 8)
        self.assertEqual(len(rows["Edit"]), 8)
        self.assertEqual(padded["Edit"], rows["Edit"] + ["0"])
        self.assertEqual(len(coach.rating(path, "Edit", [3] * 7)["detail"]["bars"]), 8)
        self.assertEqual(len(compare.load(path.parent)[1]["Edit"]), 8)
        opening = "".join(rows["Edit"])
        first = next(i for i, ch in enumerate(opening) if ch in "1234")
        self.assertEqual(min(coach.chip_map(path, "Edit")), sum(map(len, padded["Oni"])) + first)

    def test_guard_rejects_more_difficult_local_peak(self):
        def plan(n):
            return {
                "Edit": (
                    [],
                    [],
                    dict(
                        bridges=5,
                        alignment=dict(weak=1, missed=0),
                        sticking={
                            k: dict(pressure=0.1, rapid_moves=[2, 3]) for k in ("alternate", "lead")
                        },
                        knowledge=dict(
                            kept_bars=[1], phrase_color=dict(peaks=dict(after=dict(moves={"2": n})))
                        ),
                    ),
                )
            }

        self.assertEqual(listening.compare(plan(8), plan(9))["choice"], "stable")
        self.assertEqual(listening.compare(plan(9), plan(8))["choice"], "proposed")

    def test_profile_keeps_ordinary_ratings_with_comparisons(self):
        self.make("base")
        r = coach.rating(self.root / "base/chart.tja", "Oni", [3] * 7)
        v = dict(
            kind="duel",
            version=1,
            course="Oni",
            first=1,
            last=2,
            a="a" * 64,
            b="b" * 64,
            axis="sync",
            choice="B",
            left=[0.9] * len(duels.FIELDS),
            right=[0.2] * len(duels.FIELDS),
            section="intro",
        )
        d = coach.profile([r, v])["Oni"]
        self.assertEqual(d["samples"], 1)
        self.assertEqual(d["duels"]["votes"], 1)
        self.assertLess(d["duels"]["weights"]["intro"][5], 0)

    def test_cached_separation_requests_use_distinct_keys(self):
        audio, rate = generate.decode(self.src)
        _, a = audio_cache.fingerprint(audio, rate, "off", "off", True)
        _, b = audio_cache.fingerprint(audio, rate, "hpss", "off", True)
        _, c = audio_cache.fingerprint(audio, rate, "off", "off", False)
        self.assertEqual(len({a, b, c}), 3)


if __name__ == "__main__":
    unittest.main()
