"""Generated request blocks only. No model execution, clocks or native compilation."""

from copy import deepcopy
import json
from math import fsum
import unittest

import numpy as np

import sketch_service_report as original
from sketch_service_report import report, stats
from sketch_shared import storage
from stream_keys import cost


def _blocks(original_arm=False, boundary=False):
    # Construct two independent synthetic datasets with matching numeric fields.
    special, capacity = ("GR", 7333976) if original_arm else ("R0", 7295576)
    paths = ("N4", "C16", "GL", special)
    sizes = (0, 262144, 6244416, capacity)
    orders = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
    blocks = []
    for slot, visits in enumerate(("0123", "2301", "0123", "2301")):
        for d in map(int, visits):
            i = 4*d + slot
            runs = []
            for j in orders[(d+slot) % 4]:
                rate = 100 + (i * (j+1)) % 29
                cpu = [rate * k * 1000 + j*(k+1) for k in (1, 3, 9, 32, 35, 36)]
                wall = [(1000 + j*(i+1)) * t for t in cpu]
                if boundary:
                    cpu = [(13 if j == 3 else 10) * t for t in (100, 300, 900, 3400, 3500, 3600)]
                    wall = [(3 if j == 3 else 1) * t for t in cpu]
                runs.append(dict(path=paths[j], index_bytes=sizes[j], cpu=cpu, wall=wall,
                                 nll=float(90 + i + i%3 - j*(i%4 + 1)), hits=3 + i + j,
                                 receipt="not-public"))
            blocks.append(dict(domain=d, slot=slot, runs=runs, private="not-public"))
    return blocks


class TestCost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blocks = _blocks()
        cls.before = deepcopy(cls.blocks)
        cls.out = cost.summarize(cls.blocks)

    def test_same_numeric_protocol_without_modified_records_or_globals(self):
        ref = original.summarize(_blocks(original_arm=True))
        out = self.out
        self.assertEqual(self.blocks, self.before)
        self.assertEqual(cost.INDEX["R0"], storage(16384, 256))
        self.assertEqual(set(out), set(ref))
        self.assertEqual(set(out["paths"]), {"N4", "C16", "GL", "R0"})
        for key in ("unit", "documents", "requests", "targets_per_path", "draws", "seed", "quality"):
            self.assertEqual(out[key], ref[key])
        for path in out["paths"]:
            r = ref["paths"]["GR" if path == "R0" else path]
            for k, value in out["paths"][path].items():
                if path == "R0" and k == "index_bytes":
                    self.assertEqual(value, 7295576)
                else:
                    self.assertEqual(value, r[k])
        for clock in ("cpu", "wall"):
            self.assertEqual(set(out["ratios"][clock]), {p.replace("GR", "R0") for p in ref["ratios"][clock]})
            for p, rows in out["ratios"][clock].items():
                self.assertEqual(rows, ref["ratios"][clock][p.replace("R0", "GR")])
        for k, flags in out["decision"].items():
            self.assertEqual(flags, ref["decision"][k.replace("R0", "GR")])
        self.assertEqual(report.PATHS, ("N4", "C16", "GL", "GR"))
        self.assertIs(original.summarize, stats.summarize)
        self.assertIs(original.validate, stats.validate)
        self.assertEqual(stats.INDEX["GR"], 7333976)
        self.assertIn("7,333,976", original.render(ref))
        with self.assertRaises(ValueError):
            original.validate(out)
        with self.assertRaises(ValueError):
            cost.validate(ref)

    def test_control_minus_r0_quality_and_limits(self):
        rows = [{run["path"]: run for run in b["runs"]}
                for b in sorted(self.blocks, key=lambda b: (b["domain"], b["slot"]))]
        draws = np.random.default_rng(42).integers(4, size=(10000, 16))
        draws += 4 * (np.arange(16) // 4)
        for path in ("N4", "C16", "GL"):
            for metric, key in (("nll", "nll"), ("accuracy", "hits")):
                cell = self.out["quality"][path][metric]
                delta = np.array([r[path][key] - r["R0"][key] for r in rows])
                self.assertEqual(cell["mean"], fsum(delta) / 528)
                self.assertEqual(cell["ci95"], np.quantile(delta[draws].sum(1) / 528, [.025, .975]).tolist())
        self.assertGreater(self.out["quality"]["GL"]["nll"]["mean"], 0.)
        self.assertLess(self.out["quality"]["GL"]["accuracy"]["mean"], 0.)

    def test_cpu_limit_is_inclusive_and_wall_is_descriptive(self):
        d = cost.summarize(_blocks(boundary=True))
        self.assertTrue(d["decision"]["all"])
        for p in ("R0/N4", "R0/C16"):
            for k in ("eight", "closed"):
                self.assertEqual(d["ratios"]["cpu"][p][k], dict(
                    median=1.30, ci9875=[1.30, 1.30], faster=0, within=16))
                self.assertEqual(d["ratios"]["wall"][p][k]["within"], 0)
        self.assertEqual(sum("ci9875" in row for ratios in d["ratios"].values()
                             for cuts in ratios.values() for row in cuts.values()), 4)

    def test_failure_of_either_cpu_requirement_is_reported(self):
        blocks = _blocks(boundary=True)
        for block in blocks:
            d, slot = block["domain"], block["slot"]
            for r in block["runs"]:
                if r["path"] == "N4":
                    # Five slow pairs in two domains. Every stratified median
                    # can still satisfy the ratio budget at eight tokens.
                    if d == 0 or (d, slot) == (1, 0):
                        r["cpu"][2] = 7200
                    # Four slow pairs spread across domains increase the upper limit.
                    if slot == 0:
                        r["cpu"][-1] = 35500
                if r["path"] == "R0":
                    r["cpu"][2] = 9900
        d = cost.summarize(blocks)
        paired = d["ratios"]["cpu"]["R0/N4"]
        self.assertEqual(paired["eight"]["within"], 11)
        self.assertLessEqual(paired["eight"]["ci9875"][1], 1.30)
        self.assertEqual(paired["closed"]["within"], 12)
        self.assertGreater(paired["closed"]["ci9875"][1], 1.30)
        self.assertFalse(any(d["decision"]["R0/N4"].values()))
        self.assertTrue(all(d["decision"]["R0/C16"].values()))
        self.assertFalse(d["decision"]["all"])
        self.assertIn("R0 **did not pass**", cost.render(d))

    def test_explicit_path_capacity_and_schedule_required(self):
        for k, value in (("path", "GR"), ("index_bytes", 7333976), ("index_bytes", 7295576.0),
                         ("cpu", [1, 2, 3, 3, 5, 6]), ("wall", [1, 2, 3, 4, 5, True]),
                         ("nll", float("nan")), ("hits", 34), ("index_bytes", None)):
            blocks = deepcopy(self.blocks)
            run = next(v for v in blocks[-1]["runs"] if v["path"] == "R0")
            if value is None:
                del run[k]
            else:
                run[k] = value
            before = deepcopy(blocks)
            with self.subTest(key=k, value=value), self.assertRaises(ValueError):
                cost.summarize(blocks)
            self.assertEqual(blocks, before)
        shuffled = deepcopy(self.blocks)
        shuffled[8]["runs"].reverse()
        for wrong in (_blocks(original_arm=True), shuffled, self.blocks[::-1], self.blocks[:-1]):
            with self.assertRaises(ValueError):
                cost.summarize(wrong)

    def test_public_only_tables_and_tampering(self):
        wire = json.dumps(self.out, sort_keys=True, allow_nan=False)
        self.assertNotIn("not-public", wire)
        self.assertNotIn("GR", wire)
        d = json.loads(wire)
        self.assertIs(cost.validate(d), d)
        text = cost.render(d)
        self.assertEqual(text, cost.render(self.out))
        self.assertNotIn("GR", text)
        for phrase in ("7,295,576", "R0/N4", "R0/C16", "R0/GL", "98.75%", "Control − R0",
                       "p95 ms", "Process CPU", "Wall", "empty local index"):
            self.assertIn(phrase, text)
        for cut in cost.PHASES:
            self.assertEqual(text.count(f"| R0 | {cut} |"), 2)
            for pair in cost.PAIRS:
                self.assertEqual(text.count(f"| {pair} | {cut} |"), 2)
        for mutate in (
            lambda z: z["paths"]["R0"].update(index_bytes=7333976),
            lambda z: z["paths"].update(GR=z["paths"].pop("R0")),
            lambda z: z["quality"]["GL"]["nll"].update(mean=0.),
            lambda z: z["ratios"]["cpu"]["R0/N4"]["closed"].update(within=True),
            lambda z: z["paths"]["R0"]["wall"]["first"].update(median=1.),
            lambda z: z["decision"].update(all=not z["decision"]["all"]),
            lambda z: z.update(runs=[]),
        ):
            broken = deepcopy(d)
            mutate(broken)
            with self.assertRaises(ValueError):
                cost.render(broken)


if __name__ == "__main__":
    unittest.main()
