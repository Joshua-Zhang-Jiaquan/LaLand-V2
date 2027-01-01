"""Exercise archived stages and repinned counterexamples entirely in memory."""

from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from stage_results import load


class TestStage(unittest.TestCase):
    def test_complete(self):
        expected = {
            10882: (65536, 6778774528, 3.786716637, 25, 33),
            11394: (131072, 7852516352, 3.728066255, 26, 34),
            11650: (262144, 8926258176, 3.687419207, 28, 35),
        }
        for n, (width, positions, nll, f2, h2) in expected.items():
            record = load.stage(n, load.PINS[n])
            self.assertEqual(json.loads(json.dumps(record, allow_nan=False)), record)
            self.assertEqual(
                (record["step"], record["width"], record["positions"]),
                (n, width, positions),
            )
            self.assertAlmostEqual(record["qwen_bpb"], 0.564479716)
            arms = record["readers"]
            self.assertEqual(set(arms), {"F1", "F2", "H1", "H2"})
            self.assertAlmostEqual(arms["F2"]["nll16"], nll)
            for name, row in arms.items():
                point, lo, hi = row["penalty"]
                self.assertAlmostEqual(point, row["nllfull"] - row["nll4"], places=12)
                self.assertLess(lo, hi)
                self.assertEqual((row["exact"], row["removed"]), (40, 0), name)
            for a, k in (("F2", f2), ("H2", h2)):
                self.assertEqual((arms[a]["revised"], arms[a]["stale"]), (k, 40 - k))
            if n == 10882:
                self.assertEqual(record["cost"], {"F": None, "H": None})
            elif n == 11394:
                self.assertAlmostEqual(record["cost"]["F"][0], 0.359391561)
                self.assertAlmostEqual(record["cost"]["H"][0], -2.284766074)
            else:
                self.assertAlmostEqual(arms["F2"]["nll4"], 4.470433271)
                self.assertAlmostEqual(arms["F2"]["nllfull"], 4.496132284)
                self.assertAlmostEqual(arms["F2"]["optimizer_hours"], 175.226402140)
                self.assertAlmostEqual(arms["F2"]["bpb"], 1.301890926)
                self.assertEqual(
                    [round(x, 6) for x in arms["F2"]["penalty"]],
                    [0.025699, 0.012716, 0.039996],
                )
                self.assertEqual(
                    [round(x, 6) for x in record["cost"]["F"]],
                    [0.340572, 0.158072, 0.521120],
                )
                self.assertAlmostEqual(record["cost"]["H"][0], -2.293684062)

    def test_no_partial_or_unregistered_input(self):
        self.assertEqual(
            [len(load.paths(n)) for n in (10882, 11394, 11650, 11778)], [11, 16, 20, 24]
        )
        self.assertIn("terminal_cost/evidence/step-11778.json", load.paths(11778))
        for n in (11778, 11770, 11650.0, True):
            with self.assertRaises(ValueError):
                load.stage(n, load.PINS[11650])
        pins = load.PINS[11650]
        first, second, *_, last = load.paths(11650)
        partial = pins.copy()
        del partial[last]
        for p in (
            partial,
            dict(pins, unexpected="0" * 64),
            {**pins, first: pins[second]},
            {**pins, first: "0" * 64},
            {**pins, first: "unreviewed"},
        ):
            with self.assertRaises(ValueError):
                load.stage(11650, p)

    def test_altered_records_with_fresh_pins(self):
        window, shared, _, *_, cost = load.paths(11650)
        gate = "gate_margins/evidence/F1-11650.json"
        original = Path.read_bytes
        for path, field, value in (
            (window, "step", 11394),
            (window, "results.constructed.targets", "0" * 64),
            (window, "results.ordinary.metrics.nll.F2_full.mean", 4.50),
            (window, "results.constructed.metrics.nll.F2_gain.by_domain.english", 0.1),
            (window, "results.injected.arms.F2.all.latest", 27),
            (window, "results.injected.arms.H1.all.removed", False),
            (gate, "primary.domains.english.exact", 2),
            (shared, "readers.H2.header.identity.checkpoint", "0" * 64),
            (shared, "readers.F2.native.base.mean", 2.5),
            (shared, "qwen.base.mean", 0.30),
            (cost, "boundaries.F2.11650", "0" * 64),
            (cost, "results.F.credited_hours.effects.interpolated.relative.mean", 0.1),
            (cost, "results.H.credited_hours.brackets.H2.later_weight", 0.5),
        ):
            with self.subTest(field=field):
                key = load.BASE / path
                payload = json.loads(original(key))
                target = payload
                *chain, attr = field.split(".")
                for k in chain:
                    target = target[k]
                self.assertIn(attr, target)
                target[attr] = value
                raw = json.dumps(payload, sort_keys=True).encode()
                pins = {**load.PINS[11650], path: sha256(raw).hexdigest()}

                def edited(p):
                    return raw if p == key else original(p)

                with (
                    patch.object(Path, "read_bytes", edited),
                    self.assertRaises(ValueError),
                ):
                    load.stage(11650, pins)

    def test_no_extrapolation(self):
        # Simulate a history in which the second reader has already spent more
        # than its comparator's entire budget at the first retained checkpoint.
        paths = load.paths(11650)
        report = load.b.read(load.BASE / paths[-1])
        ordinary = load.b.read(load.BASE / paths[0])["results"]["ordinary"]["metrics"][
            "nll"
        ]
        bounds = {
            (a, 11650): load.b.read(
                load.BASE / f"boundary_snapshot/evidence/{a}-11650.json"
            )
            for a in ("H1", "H2")
        }
        pair = report["results"]["H"]["credited_hours"]
        for entries in report["costs"].values():
            entries["H2"]["credited_hours"] += 100
        anchor = bounds["H2", 11650]
        anchor["cumulative_optimizer_gpu_hours"] += 100
        report["boundaries"]["H2"]["11650"] = load.b.digest(anchor)
        pair.update(bracketed=False, reason="before_first", cost=pair["cost"] + 100)
        pair["start_costs"]["H2"] += 100
        pair["overhead_hours"] = pair["cost"] - pair["baseline_cost"]
        pair["relative_overhead"] = pair["cost"] / pair["baseline_cost"] - 1
        pair.update(caution=True, first_interval=None, observed_signs_disagree=None)
        pair["brackets"]["H2"] = None
        with self.assertRaises(ValueError):
            load._cost(report, 11650, "H", ordinary, bounds)
        pair["effects"] = {"same": pair["effects"]["same"]}
        self.assertIsNone(load._cost(report, 11650, "H", ordinary, bounds))
