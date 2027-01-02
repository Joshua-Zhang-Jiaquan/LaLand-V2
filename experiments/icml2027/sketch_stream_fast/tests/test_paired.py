"""Synthetic aggregate checks. No model, native build or experiment input."""

import json
from unittest import TestCase

from sketch_stream_fast.paired import render, summarize


_CALLS = dict.fromkeys("init trace_setup global_prefill local_prefill release return".split(), 1)
_CALLS["prompt_projection"] = 15
_CALLS.update(dict.fromkeys(
    "native_row query_projection global_retrieval global_lexical local_retrieval "
    "local_lexical first_prediction feedback second_retrieval second_prediction "
    "composition observe commit trace_commit record".split(), 256))
_ARMS = ("original", "optimized")
_UNIT = 1_000_000


def _timing(ns, zero_return=False):
    phases = {k: dict(ns=calls, zero=0, calls=calls) for k, calls in _CALLS.items()}
    if zero_return:
        phases["return"].update(ns=0, zero=1)
    phases["commit"].update(ns=253, zero=3)
    phases["record"]["ns"] += ns - sum(p["ns"] for p in phases.values())
    return dict(ns=ns, phases=phases)


def _rows(u=_UNIT):
    rows = []
    # Four original-first and four optimized-first entries in each half.
    for i, start in enumerate((0, 1, 0, 1, 1, 0, 1, 0) * 2):
        row = dict(index=i, order=list(_ARMS if start == 0 else _ARMS[::-1]))
        process = ((5 if i < 12 else 3)*u, 3*u)  # 12 wins, 4 ties and exactly 1.5x
        wall = (3*u, u) if start == 0 else (u, 2*u)
        for j, arm in enumerate(_ARMS):
            row[arm] = dict(process=_timing(process[j]), thread=_timing(u+i),
                            wall=_timing(wall[j], zero_return=True))
        rows.append(row)
    return rows


class Paired(TestCase):
    def test_gate_and_integer_rounding(self):
        self.assertTrue(summarize(_rows())["process_gate"])
        # One ns short. Floating point alone could incorrectly pass this case.
        rows = _rows(10**16)
        x = rows[2]["original"]["process"]
        x["ns"] -= 1
        x["phases"]["record"]["ns"] -= 1
        s = summarize(rows)
        self.assertEqual(s["clocks"]["process"]["overall"]["ratio"], 1.5)
        self.assertFalse(s["process_gate"])
        self.assertIn("threshold missed", render(s))
        # Eleven massive wins and five ties exceed the ratio but miss the win count.
        rows = _rows()
        for i, row in enumerate(rows):
            row["original"]["process"] = _timing((30 if i < 11 else 3)*_UNIT)
        s = summarize(rows)
        g = s["clocks"]["process"]["overall"]
        self.assertGreater(g["ratio"], 1.5)
        self.assertEqual((g["optimized_faster"], g["ties"]), (11, 5))
        self.assertFalse(s["process_gate"])

    def test_direction_and_medians(self):
        s = summarize(_rows())
        self.assertEqual((s["pairs"], s["marks_per_request"]), (16, 3861))
        p, t, w = (s["clocks"][k] for k in ("process", "thread", "wall"))
        group = p["overall"]
        self.assertEqual((group["optimized_faster"], group["ties"], group["original_faster"]),
                         (12, 4, 0))
        self.assertEqual(group["ratio"], 1.5)
        self.assertEqual(group["median_pair_ratio"], 5/3)
        self.assertEqual(group["original"], dict(total_ns=72*_UNIT, median_ns=5.*_UNIT,
                                                 mean_ns=4.5*_UNIT))
        self.assertEqual(t["overall"]["ties"], 16)
        self.assertEqual(t["overall"]["optimized"]["median_ns"], _UNIT+7.5)
        self.assertEqual(w["overall"]["ratio"], 4/3)
        self.assertEqual(w["overall"]["median_pair_ratio"], 1.75)
        a, b = (w["by_first"][k] for k in _ARMS)
        self.assertEqual((a["pairs"], a["ratio"], a["optimized_faster"]), (8, 3., 8))
        self.assertEqual((b["pairs"], b["ratio"], b["original_faster"]), (8, .5, 8))

    def test_phase_sums_and_report(self):
        rows = _rows()
        before = json.dumps(rows, sort_keys=True)
        s = summarize(rows)
        self.assertEqual(json.dumps(rows, sort_keys=True), before)
        for c, clock in s["clocks"].items():
            for k, phases in clock["phases"].items():
                self.assertEqual(sum(x["ns"] for x in phases.values()),
                                 clock["overall"][k]["total_ns"])
                self.assertEqual(sum(x["calls"] for x in phases.values()), 16*3861)
                self.assertEqual(phases["commit"], dict(calls=4096, zero=48, ns=4048))
                self.assertEqual(phases["return"]["zero"], 16 if c == "wall" else 0)
                self.assertEqual(phases["prompt_projection"]["calls"], 240)
        packed = json.dumps(s, allow_nan=False, sort_keys=True)
        self.assertNotIn("[", packed)
        self.assertNotIn('"index"', packed)
        self.assertNotIn('"order"', packed)
        self.assertNotIn('"requests_ns"', packed)
        out = render(s)
        self.assertEqual(json.dumps(s, sort_keys=True), packed)
        self.assertEqual(render(json.loads(packed)), out)
        self.assertTrue(out.endswith("\n"))
        self.assertEqual(out.count("| `"), 44)
        for fragment in ("threshold met", "3,861", "12 strict", "4,096", "1.0000075",
                         "| Wall | original | 8 | 24.000000 | 8.000000 | 3 | 3 | 0 | 0 | 8 |",
                         "| `return` | 16 | 0.000016 | 0 | 0.000016 | 0 | 0.000000 | 16 |",
                         "precomputed", "interrupted pairs"):
            self.assertIn(fragment, out)

    def test_wrong_panel_or_order(self):
        rows = _rows()
        for wrong in (tuple(rows), rows[:15], rows + [rows[0]], rows[1:] + rows[:1],
                      [rows[0]] * 16, rows[::-1]):
            with self.assertRaises(ValueError):
                summarize(wrong)
        for key, value in (("index", False), ("index", 0.), ("order", list(reversed(_ARMS))),
                           ("order", _ARMS), ("order", ["original"]*2), ("id", "extra")):
            bad = [dict(rows[0], **{key: value}), *rows[1:]]
            with self.assertRaises(ValueError):
                summarize(bad)
        for i in range(16):
            rows[i]["order"].reverse()
            with self.assertRaises(ValueError):
                summarize(rows)
            rows[i]["order"].reverse()

    def test_malformed_measurement(self):
        rows = _rows()
        arm = rows[15]["optimized"]
        clock = arm["thread"]
        phases = clock["phases"]
        for obj, key, bad in (
            (arm, "user", 0), (arm, "process", None), (clock, "extra", 0),
            (clock, "ns", -1), (clock, "ns", True), (clock, "ns", float(clock["ns"])),
            (phases, "unused", {}), (phases["return"], "ns", 0),
            (phases["commit"], "zero", 2), (phases["return"], "zero", 1),
            (phases["release"], "zero", -1), (phases["record"], "zero", 257),
            (phases["init"], "calls", True), (phases["record"], "extra", "unexpected"),
            (phases["return"], "ns", float("inf")), (phases["init"], "ns", float("nan")),
        ):
            saved = obj.copy()
            obj[key] = bad
            with self.subTest(key=key, value=bad), self.assertRaises(ValueError):
                summarize(rows)
            obj.clear()
            obj.update(saved)
        for k in _CALLS:
            phases[k]["calls"] += 1
            with self.subTest(phase=k), self.assertRaises(ValueError):
                summarize(rows)
            phases[k]["calls"] -= 1
            saved = phases.pop(k)
            with self.assertRaises(ValueError):
                summarize(rows)
            phases[k] = saved
        # Aggregate reconciliation alone would miss swapped offsets.
        clock["ns"] += 1
        rows[14]["optimized"]["thread"]["ns"] -= 1
        with self.assertRaisesRegex(ValueError, "unreconciled"):
            summarize(rows)

    def test_reject_aggregate_tampering(self):
        s = summarize(_rows())
        c = s["clocks"]["process"]
        full = c["overall"]
        part = c["by_first"]["optimized"]
        for obj, key, bad in (
            (s, "history", "opaque"), (s, "process_gate", False), (s, "process_gate", 1),
            (s, "pairs", 15), (s, "marks_per_request", 3861.0), (c, "rows", []),
            (part, "optimized_faster", 0), (full, "ratio", 2.0),
            (part, "median_pair_ratio", float("nan")), (full["original"], "mean_ns", 2.0),
            (full["optimized"], "median_ns", -1.0),
            (c["phases"]["original"]["record"], "ns", 1),
            (c["phases"]["optimized"]["return"], "zero", 16),
        ):
            saved = obj.copy()
            obj[key] = bad
            with self.subTest(key=key, value=bad), self.assertRaises(ValueError):
                render(s)
            obj.clear()
            obj.update(saved)
        part.update(ties=1, optimized_faster=7)
        with self.assertRaisesRegex(ValueError, "order counts"):
            render(s)
        part.update(ties=2, optimized_faster=6)
        part["original"].update(total_ns=40*_UNIT, mean_ns=5.*_UNIT)
        part.update(ratio=40/24)
        with self.assertRaisesRegex(ValueError, "order totals"):
            render(s)
