"""Integer identities that distinguish exposure, active targets and clock projections."""

import json
from pathlib import Path
from unittest import TestCase

from predictive_work import row, update, ARMS, cell_cost
from predictive_work.__main__ import render
from width_work import rates, trace


class Costs(TestCase):
    def test_pattern(self):
        for arm in ARMS:
            for native in (True, False):
                u = update(arm, native)
                self.assertEqual(sum(u["phases"].values()), u["total"])
                self.assertEqual(4 * (u["two_plain"]+u["mixed"]), u["total"])
                self.assertGreater(u["two_plain"], u["mixed"])
                self.assertEqual(u["phases"]["teacher"], 202567680*16*131072)
                self.assertEqual(u, update("D"+arm[-1], native))

    def test_cell_increment(self):
        v = cell_cost(160)
        self.assertEqual((v["weights"], v["clock_per_segment"]), (281920, 640))
        for n in (False, True):
            a, b = (update(k, n)["phases"] for k in ("D1", "D2"))
            main = v["forward_per_position"]*4096 + v["clock_per_segment"]
            derivative = 2*main - 640
            self.assertEqual({k: b[k]-a[k] for k in a}, dict(
                teacher=0, forward=main*512, segment=main*512, inner=0,
                outer=main*(480 if n else 0), derivative=derivative*512))

    def test_one_vs_original(self):
        x = trace("F1", 131072, 256)
        y = update("P1", True)["phases"]
        self.assertEqual(x["inner"], y["inner"])
        self.assertEqual(y["derivative"]-x["backward"], 640*512)
        for key, count in (("outer", 480), ("segment", 512), ("forward", 512)):
            self.assertEqual(y[key] - x[key], (4096*640*160*2 + 640) * count)
        self.assertEqual(rates("F1").prefill, 1703936)

    def test_earlier_control(self):
        labels = [(64, y) for y in (0, 4, 4, 0)] + [(32, 3)]
        for n, want in ((True, 186737920), (False, 135855232)):
            p = row("D2", labels, tiny=True, native=n)
            self.assertEqual(p["forward"], 45051712)
            self.assertEqual(sum(p.values()) - p["forward"] - p["teacher"], want)

    def test_invalid(self):
        for cuts in ([(32, 1)]*4, [(64, 0)]*2, [(64, 65)]*4, [(64, True)]*4):
            with self.assertRaises(ValueError):
                row("D2", cuts, tiny=True)
        for a in ("F2", "D3", "P", None):
            with self.assertRaises(ValueError):
                update(a, False)
        for w in (0, 2.0, True):
            with self.assertRaises(ValueError):
                cell_cost(w)

    def test_saved_observations(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual((root / "TABLES.md").read_text(), render()+"\n")
        observed = json.loads((root / "tiny.json").read_bytes())
        self.assertEqual(set(observed["student"]), set(ARMS))
        for arm, modes in observed["student"].items():
            self.assertEqual(set(modes), {"linked", "plain"})
            for mode, records in modes.items():
                self.assertEqual(set(records), {"native", "candidate"})
                labels = [(64, n) for n in (0,4,4,0)] + [(32,3)] if mode == "linked" else (
                    [(64,64)]*4 + [(32,32)])
                for k, actual in records.items():
                    expected = row(arm, labels, tiny=True, native=k == "native")
                    self.assertEqual(expected["teacher"], observed["teacher_per_row"])
                    self.assertEqual(actual, dict(linked=mode == "linked",
                        labels=sum(c for _, c in labels), forward=expected["forward"],
                        backward=sum(expected[s] for s in ("derivative", "segment", "outer", "inner"))))
