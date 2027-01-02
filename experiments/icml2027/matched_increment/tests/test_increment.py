"""Synthetic timestamps only. There is no reader or clock invocation here."""

import json
import math
import unittest

from matched_increment import render, summarize


def generated():
    # Eight-period schedule specified directly, independent of the reducer.
    c_first = (True, False, True, False, False, True, False, True)
    rows = []
    for i in range(64):
        first = c_first[i % 8]
        rows.append(dict(
            order=["C", "X"] if first else ["X", "C"],
            C=dict(wall=10 / 1024, process=(1, 2, 3, 16)[i % 4] / 1024, thread=1 / 1024),
            X=dict(wall=(11 if first else 9) / 1024,
                   process=(2, 2, 24, 8)[i % 4] / 1024, thread=1 / 1024),
        ))
    return rows


class Increment(unittest.TestCase):
    def test_paired_statistics_and_units(self):
        rows = generated()
        before = json.dumps(rows)
        summary = summarize(rows)
        self.assertEqual(before, json.dumps(rows))
        self.assertEqual((summary["documents"], summary["targets_per_document"],
                          summary["targets"]), (64, 256, 16384))
        g = summary["clocks"]["process"]["all"]
        self.assertEqual(g["C"]["total_seconds"], 22 * 16 / 1024)
        self.assertEqual(g["X"]["total_seconds"], 36 * 16 / 1024)
        self.assertEqual(g["C"]["median_seconds"], 2.5 / 1024)
        self.assertEqual(g["X"]["median_seconds"], 5 / 1024)
        self.assertEqual(g["C"]["mean_ms_per_document"], 5500 / 1024)
        self.assertEqual(g["X"]["mean_us_per_token"], 9e6 / (1024 * 256))
        self.assertEqual(g["faster"], dict(C=32, tie=16, X=16))
        self.assertEqual(g["ratio_of_totals"], 36 / 22)
        self.assertEqual(g["median_paired_ratio"], 1.5)
        self.assertEqual(g["median_paired_difference_seconds"], 0.5 / 1024)

    def test_groups_and_ties(self):
        clocks = summarize(generated())["clocks"]
        wall = clocks["wall"]
        self.assertEqual(wall["all"]["faster"], dict(C=32, tie=0, X=32))
        self.assertEqual(wall["order"]["C_first"]["ratio_of_totals"], 1.1)
        self.assertEqual(wall["order"]["X_first"]["ratio_of_totals"], 0.9)
        for label, winner in (("C_first", "C"), ("X_first", "X")):
            g = wall["order"][label]
            self.assertEqual(g["documents"], 32)
            self.assertEqual(g["faster"][winner], 32)
        for domain, ratio in zip(("English", "Chinese", "math", "QA"), (2., 1., 8., 0.5)):
            self.assertEqual(wall["domains"][domain]["faster"], dict(C=8, tie=0, X=8))
            part = clocks["process"]["domains"][domain]
            self.assertEqual(part["documents"], 16)
            self.assertEqual(part["median_paired_ratio"], ratio)
            self.assertEqual(clocks["thread"]["domains"][domain]["faster"]["tie"], 16)
        self.assertEqual(clocks["thread"]["all"]["faster"], dict(C=0, tie=64, X=0))
        rows = generated()
        rows[1]["X"]["thread"] = math.nextafter(1 / 1024, math.inf)
        self.assertEqual(summarize(rows)["clocks"]["thread"]["all"]["faster"],
                         dict(C=1, tie=63, X=0))

    def test_json_and_markdown_are_aggregate_only(self):
        summary = summarize(generated())
        encoded = json.dumps(summary, sort_keys=True, allow_nan=False)
        replay = json.loads(encoded)
        self.assertNotIn("[", encoded)
        self.assertEqual(replay, summary)
        text = render(summary)
        self.assertEqual(text, render(replay))
        self.assertTrue(text.endswith("\n"))
        for snippet in (
            "offline CPU", "final 256 teacher-forced targets", "64 familiar 16K histories",
            "incremental reader work only", "in memory", "deployment latency",
            "## Wall time", "## Process CPU time", "## Thread CPU time",
            "| All | 64 | C | 0.343750000 | 2.441406 | 5.371094 | 20.980835 |",
            "| All | 1.636364 | 0.488281 | 1.500000 | 32 | 16 | 16 |",
            "| X first | 0.900000 | -0.976562 | 0.900000 | 0 | 0 | 32 |",
            "| All | 1.000000 | 0.000000 | 1.000000 | 0 | 64 | 0 |",
        ):
            self.assertIn(snippet, text)
        self.assertEqual(text.count("| All |"), 9)
        self.assertEqual(text.count("| QA |"), 9)

    def test_reject_malformed_rows(self):
        rows = generated()
        for invalid in (None, tuple(rows), rows[:-1], rows + rows[:1], rows[1:] + rows[:1]):
            with self.subTest(size=type(invalid)), self.assertRaises(ValueError):
                summarize(invalid)
        for order in (None, ["X", "C"], ["C", "C"], ["C", "X", "C"], ("C", "X"), "CX"):
            bad = generated()
            bad[0]["order"] = order
            with self.subTest(order=order), self.assertRaises(ValueError):
                summarize(bad)
        for path in ((), ("C",), ("X",)):
            bad = generated()
            target = bad[25]
            for key in path:
                target = target[key]
            target["id"] = 25
            with self.assertRaises(ValueError):
                summarize(bad)
            del target["id"]
            target.pop(next(iter(target)))
            with self.assertRaises(ValueError):
                summarize(bad)
        for pos in range(64):
            bad = generated()
            bad[pos]["order"].reverse()
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_reject_malformed_clocks(self):
        class Float(float):
            pass

        for k in ("C", "X"):
            for clock in ("wall", "process", "thread"):
                for x in (False, 1, Float(1), "1", None, -1.0, 0.0, -0.0,
                          math.nan, math.inf, -math.inf):
                    rows = generated()
                    rows[63][k][clock] = x
                    with self.subTest(clock=clock, k=k, x=x), self.assertRaises(ValueError):
                        summarize(rows)
        rows = generated()
        for r in rows:
            r["C"]["wall"] = 1e308
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_reject_unreconciled_report(self):
        for key, value in (("ratio_of_totals", 0.2), ("documents", 64.0),
                           ("median_paired_ratio", math.nan), ("samples", []),
                           ("median_paired_difference_seconds", -math.inf)):
            s = summarize(generated())
            s["clocks"]["process"]["all"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                render(s)
        s = summarize(generated())
        s["clocks"]["process"]["domains"]["English"]["C"]["mean_ms_per_document"] *= 1000
        with self.assertRaises(ValueError):
            render(s)
        s = summarize(generated())
        q = s["clocks"]["wall"]["order"]
        q["C_first"] = q["X_first"]
        with self.assertRaises(ValueError):
            render(s)


if __name__ == "__main__":
    unittest.main()
