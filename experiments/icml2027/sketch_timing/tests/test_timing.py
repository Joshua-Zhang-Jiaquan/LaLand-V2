"""Synthetic timings in the exact public schema of the generated mechanism check."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from sketch_timing import order, record, render, summarize


CLOCKS = ("cpu", "thread", "wall")
SCHEDULE = ("LSFR", "SFRL", "FRLS", "RLSF", "SFRL", "FRLS", "RLSF", "LSFR",
            "FRLS", "RLSF", "LSFR", "SFRL", "RLSF", "LSFR", "SFRL", "FRLS")


def smoke():
    path = Path(__file__).resolve().parents[2] / "sketch_clock" / "generated.json"
    return {r["audit"]["mode"]: r for r in json.loads(path.read_text(encoding="utf-8"))}


def dashboard():
    # Retain the generated call and field layout. Set exact, independently checkable totals.
    templates = smoke()
    rows = []
    for i, sequence in enumerate(SCHEDULE):
        base = 100 + 10*i
        ms = dict(F=base, R=base + (-20, 0, 10, 30)[i % 4], S=base - 25, L=base - 22)
        group = []
        for m in sequence:
            r = deepcopy(templates[m])
            r["dictionary_bytes"] = (100 + i) * 1024
            for c in CLOCKS:
                elapsed = r["calls"].copy()
                total = ms[m] * 1_000_000
                elapsed["init"] += total - sum(elapsed.values())
                r["clocks"][c] = elapsed
                r["zero_ticks"][c] = dict.fromkeys(elapsed, 0)
                r["totals"][c] = total
            group.append(r)
        rows.append(group)
    return rows


class Timing(unittest.TestCase):
    def test_public_shape_balanced_order_and_snapshot(self):
        template = smoke()
        self.assertEqual(["".join(order(i)) for i in range(16)], list(SCHEDULE))
        for d in range(4):
            for slot in range(4):
                self.assertEqual({order(i)[slot] for i in range(d, 16, 4)}, set("LSFR"))
        for bad in (-1, 16, 3.0, True):
            with self.assertRaises(ValueError):
                order(bad)
        for mode, r in template.items():
            run = SimpleNamespace(**deepcopy(r), mode=mode, private=object())
            saved = record(run, r["audit"], generated=True)
            self.assertEqual(saved, r)
            run.clocks["cpu"]["init"] = -1
            self.assertEqual(saved, r)
            with self.assertRaises(ValueError):
                record(run, template["R" if mode != "R" else "F"]["audit"])
        generated = [template[m] for sequence in SCHEDULE for m in sequence]
        s = summarize(generated)
        self.assertEqual((s["documents"], s["requests"], s["unit"]), (16, 64, "ns"))
        self.assertTrue(s["generated"])
        for mode in "LSFR":
            for c in CLOCKS:
                self.assertEqual(s["policies"][mode]["totals"][c], 16 * template[mode]["totals"][c])

    def test_ratios_are_sums_and_differences_are_paired(self):
        items = dashboard()
        before = deepcopy(items)
        s = summarize(items)
        self.assertEqual(items, before)
        self.assertEqual(s, summarize([r for group in items for r in group]))
        self.assertEqual([(p["left"], p["right"]) for p in s["comparisons"]],
                         [("R", "F"), ("R", "S"), ("S", "L")])
        for c in CLOCKS:
            rf, rs, sl = [p["clocks"][c] for p in s["comparisons"]]
            self.assertAlmostEqual(rf["ratio"], 180 / 175)
            self.assertEqual((rf["delta_ms"], rf["abs_delta_ms"], rf["mean_absolute_ms"]), (5, 5, 15))
            self.assertEqual((rf["wins"], rf["ties"], rf["losses"]), (4, 4, 8))
            for d, base, delta in zip(("English", "Chinese", "math", "QA"),
                                      (160, 170, 180, 190), (-20, 0, 10, 30)):
                domain = rf["domains"][d]
                self.assertEqual(domain["requests"], 4)
                self.assertAlmostEqual(domain["ratio"], (base + delta) / base)
                self.assertEqual(domain["delta_ms"], delta)
                self.assertEqual(domain["abs_delta_ms"], abs(delta))
            self.assertAlmostEqual(rs["ratio"], 180 / 150)
            self.assertAlmostEqual(sl["ratio"], 150 / 153)
            self.assertEqual((rs["wins"], sl["wins"]), (0, 16))
        self.assertFalse(s["diagnostics"]["order_warning"])
        self.assertFalse(s["diagnostics"]["magnitude_warning"])
        self.assertFalse(s["diagnostics"]["coarse"])

    def test_bytes_audits_and_phase_inventory(self):
        s = summarize(dashboard())
        mem = s["memory"]
        self.assertEqual(mem["index_bytes"] - mem["index_array_bytes"], 24)
        self.assertEqual(mem["fixed_bytes"], (640*64 + 64*2 + 248070 + 4*40)*8)
        self.assertEqual(mem["resolver_bytes"], 248070*4)
        self.assertEqual(mem["dictionary_bytes"], dict(min=102400, max=117760, total=1761280, mean=110080.))
        for m, size in zip("LSFR", (212224, 343296, 814336, 814336)):
            p = s["policies"][m]
            self.assertEqual(mem["retained"][m]["array_bytes"], size)
            self.assertEqual(p["requests"], 16)
            self.assertEqual(p["calls"]["feedback"], 4096 if m == "R" else 0)
            self.assertEqual(p["calls"]["second_prediction"], 4096 if m in "FR" else 0)
            self.assertEqual(p["calls"]["prompt_projection"], 1008)
            self.assertEqual(p["calls"]["record"], 4096)
            self.assertEqual(p["audit"]["passes"], 32 if m in "FR" else 16)
            self.assertEqual(p["audit"]["targets"], 4096)
            for c in CLOCKS:
                self.assertEqual(p["clocks"][c]["trace_commit"], 4096)
                self.assertEqual(p["totals"][c], sum(p["clocks"][c].values()))

    def test_zero_and_discordant_clocks_are_reported_and_retained(self):
        rows = dashboard()
        for group in rows:
            r = next(r for r in group if r["audit"]["mode"] == "R")
            r["zero_ticks"]["thread"]["first_retrieval"] = 1
            gap = r["totals"]["wall"] // 2
            r["totals"]["wall"] -= gap
            r["clocks"]["wall"]["init"] -= gap
        s = summarize(rows)
        d = s["diagnostics"]
        self.assertTrue(d["order_warning"] and d["magnitude_warning"] and d["coarse"])
        self.assertEqual(d["zero_ticks"], dict(cpu=0, thread=16, wall=0))
        self.assertEqual([p["gap_over_5pct"] for p in d["clock_pairs"]], [0, 16, 16])
        rf = s["comparisons"][0]
        self.assertEqual((rf["discordant_documents"], rf["discordant_domains"]), (12, 3))
        self.assertTrue(rf["discordant_overall"])
        self.assertEqual(s["policies"]["R"]["mean_ms"]["wall"], 90)
        self.assertEqual(s["policies"]["R"]["zero_ticks"]["thread"]["first_retrieval"], 16)

    def test_reject_missing_duplicate_reordered_or_mixed_inputs(self):
        rows = dashboard()
        for bad in (rows[:-1], rows + rows[:1], [rows[0][:-1], *rows[1:]],
                    [rows[0][::-1], *rows[1:]], [rows[0], rows[0], *rows[2:]]):
            with self.assertRaises(ValueError):
                summarize(bad)
        rows[0][0]["generated"] = False
        with self.assertRaises(ValueError):
            summarize(rows)
        rows[0][0]["generated"] = True
        rows[0][0]["dictionary_bytes"] += 1024
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_reject_malformed_public_records(self):
        groups = dashboard()
        for field, value in (("unit", "ms"), ("audit", {}), ("index_array_bytes", 7424047),
                             ("resolver_bytes", 0), ("dictionary_bytes", 0), ("dictionary_bytes", 1023),
                             ("dictionary_bytes", 16384*1024), ("fixed_bytes", 2314543),
                             ("private", "unexpected"), ("generated", 1), ("clocks", {})):
            bad = {**groups[0][0], field: value}
            with self.subTest(key=field), self.assertRaises(ValueError):
                summarize([[bad, *groups[0][1:]], *groups[1:]])
        for path, value in (("audit.mode", "F"), ("audit.passes", True), ("audit.targets", 255),
                            ("audit.max_abs_law", float("nan")), ("audit.max_abs_nll", 1.01e-12),
                            ("audit.max_abs_nll", -1e-16), ("totals.cpu", 1), ("calls.init", True),
                            ("calls.prompt_projection", 64), ("clocks.cpu.init", -1),
                            ("zero_ticks.thread.first_retrieval", 257), ("zero_ticks.wall.release", 1),
                            ("zero_ticks.cpu.init", False), ("clocks.thread.feedback", 4)):
            bad = deepcopy(groups[0][0])
            keys = path.split(".")
            dest = bad
            for k in keys[:-1]:
                dest = dest[k]
            dest[keys[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                summarize([[bad, *groups[0][1:]], *groups[1:]])

    def test_markdown_and_aggregate_json_only(self):
        rows = dashboard()
        for group in rows:
            for r in group:
                del r["generated"]
        s = summarize(rows)
        parsed = json.loads(json.dumps(s, sort_keys=True, allow_nan=False))
        md = render(parsed)
        self.assertEqual(render(s), md)
        self.assertNotIn("Generated input only", md)
        for word in ("R/F", "R/S", "S/L", "Thread zeros", "English", "Chinese", "math", "QA",
                     "Offline dictionary", "Max NLL error", "524K"):
            self.assertIn(word, md)
        for phase in rows[0][0]["calls"]:
            self.assertEqual(md.count(f"| {phase} |"), 4)
        def check(value):
            if isinstance(value, dict):
                for x in value.values():
                    check(x)
            elif isinstance(value, list):
                self.assertLessEqual(len(value), 3)
                for x in value:
                    check(x)
        check(parsed)
