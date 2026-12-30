import tempfile
import unittest
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
from tja import parse
from patterns import summarize, compare, expected


class Tests(unittest.TestCase):
    def read(self, body, enc="cp932"):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.tja"
            p.write_text("TITLE:試験\nBPM:120\nOFFSET:-0.5\n" + body, encoding=enc)
            return parse(p)[0]

    def single(self, body):
        return self.read("COURSE:3\nLEVEL:8\n#START\n" + body + "\n#END")[0]

    def test_numeric_oni_without_edit(self):
        chart = self.single("1000,\n,\n2000,")
        self.assertEqual(chart.course, "Oni")
        self.assertEqual([n.sec for n in chart.notes], [0.5, 4.5])

    def test_branch_copies_common_once(self):
        charts = self.read(
            "COURSE:edit\nLEVEL:7\n#START\n1,\n#BRANCHSTART r,0,1\n#E\n20,\n#M\n12,\n#BRANCHEND\n3,\n#END",
            "utf-8-sig",
        )
        self.assertEqual(
            [(c.route, len(c.notes), c.notes[-1].sec) for c in charts], [("E", 3, 4.5), ("M", 4, 4.5)]
        )
        self.assertEqual(compare(*charts)["shared"], 3)
        self.assertEqual(compare(*charts)["changed_color"], 1)

    def test_measure_and_submeasure_directives(self):
        c = self.single("#MEASURE 3/4\n10\n#GOGOSTART\n#BPMCHANGE 240\n21,\n#DELAY 0.5\n4,")
        self.assertEqual([e.sec for e in c.notes], [0.5, 1.25, 1.4375, 2.125])
        self.assertEqual([e.hot for e in c.notes], [False, True, True, True])
        self.assertEqual(c.notes[-1].beat, 3)

    def test_cross_bar_not_counted_as_subruns(self):
        c = self.single("0000000000000011,\n2000000000000000,")
        s = summarize(c)
        self.assertEqual(
            (s["pair16"], s["triple16"], s["triple_ddk"], s["cross_pct"], s["triple_upbeat_pct"]),
            (0, 1, 1, 100, 100),
        )
        self.assertEqual(summarize(self.single("1122100000000000,"))["triple16"], 0)

    def test_roll_and_span(self):
        s = summarize(self.single("3000500080004000,"))
        self.assertEqual((s["drumrolls"], s["notes"], s["big"]), (1, 2, 2))
        self.assertEqual(s["roll_seconds"], 0.5)
        self.assertIsNone(s["sixteenth_pct"])
        with self.assertRaises(ValueError):
            self.single("1000500000000000,")

    def test_two_beat_cells_and_color(self):
        store = defaultdict(lambda: defaultdict(list))
        c = self.single("1020102010201020,\n1020102010201020,")
        s = summarize(c, store)
        self.assertEqual(len(store["cell"][1, "D.K."]), 8)
        self.assertEqual(len(store["cell"][2, "D.K.|D.K."]), 4)
        self.assertEqual(s["repeat_color_pct"], 100)
        self.assertIsNone(s["color_40"])
        self.assertEqual(expected({"X": 2, "Y": 1}, 2), 1.667)

    def test_fast_cells_and_prior_dictionary_compatibility(self):
        from build import catalog

        for width, sub, unit in ((32, 32, 48), (48, 48, 12)):
            with self.subTest(width=width):
                store = defaultdict(lambda: defaultdict(list))
                chart = self.single("112" + "0" * (width - 3) + ",")
                result = summarize(chart, store)
                self.assertEqual(result[f"n{sub}"], 1)
                self.assertEqual(result[f"max{sub}"], 3)
                self.assertEqual(result["n16"], 0)
                records = catalog({"Oni": store}, {}, {chart.title})
                self.assertTrue(all(r["debut"] for r in records))
                cell = next(r for r in records if r["group"] == "cell" and r["length"] == 1)
                self.assertEqual(cell["ticks_per_beat"], unit)
                self.assertEqual([F(t, unit) for t in cell["ticks"]], [F(0), F(4, width), F(8, width)])

    def test_mixed_and_new_patterns(self):
        from build import catalog
        from dataclasses import replace

        store = defaultdict(lambda: defaultdict(list))
        a = self.single("1120000000000000,")
        b = replace(self.single("1120000022100000,"), title="追加")
        for c in (a, b):
            summarize(c, store)
        rows = {r["key"]: r for r in catalog({"Oni": store}, {}, {b.title}) if r["group"] == "run"}
        self.assertFalse(rows["DDK"]["debut"])
        self.assertEqual(rows["DDK"]["added_total"], 1)
        self.assertEqual(rows["DDK"]["total"], 2)
        self.assertTrue(rows["KKD"]["debut"])
        self.assertEqual(rows["KKD"]["added_songs"], 1)

    def test_negative_delay_flags_real_time(self):
        c = self.single("0001,\n#DELAY -1\n1,")
        self.assertIn("overlap", c.flags)
        self.assertIsNone(summarize(c)["density"])

    def test_large_tempo_jump_does_not_fake_16th(self):
        c = self.single("#BPMCHANGE 30\n#MEASURE 1/16\n1,\n#BPMCHANGE 120\n#MEASURE 4/4\n10,")
        self.assertEqual(c.notes[1].beat, F(1, 4))
        self.assertEqual(summarize(c)["n16"], 0)

    def test_boundaries_and_entrance(self):
        c = self.single("2100000020000000,\n2100000020000000,\n2100000020000000,")
        self.assertEqual(summarize(c)["pair_streak"], 3)
        s = summarize(self.single("111000000000,"))
        self.assertEqual(s["max12"], 3)
        self.assertEqual(s["max16"], 0)


if __name__ == "__main__":
    unittest.main()
