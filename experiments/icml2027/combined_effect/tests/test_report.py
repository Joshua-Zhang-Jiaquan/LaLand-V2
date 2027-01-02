"""Only invented eight-rank reports. The test setup substitutes both historical pins."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from graph_effect.project import _hash
from graph_effect.tests.test_report import envelopes
from stable_device.entry import canonical
from stable_device.tests.test_evidence import example

from combined_effect import project
from combined_effect.__main__ import main
from combined_effect.table import _render


class Evidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t, cls.a = example()
        cls.base = envelopes(cls.a, cls.t)
        cls.pins = dict(graph=_hash(cls.a), graph_timing=_hash(cls.t))

    def setUp(self):
        self.enterContext(patch.object(project, "PRIOR", self.pins))
        self.trial, self.combined = deepcopy(self.t), deepcopy(self.a)
        for data in (self.trial, self.combined):
            for w in data["workers"]:
                w["start_ns"] += 1000
                w["end_ns"] += 1000

    def proof(self, timed=True):
        new = self.combined
        pins = dict(graph=self.pins["graph"], combined=_hash(new))
        if timed:
            pins.update(graph_timing=self.pins["graph_timing"], combined_timing=_hash(self.trial))
        return project.project(self.a, new, pins=pins, graph_timing=self.t if timed else None,
                               combined_timing=self.trial if timed else None)

    def report(self, timed=True):
        base = self.base if timed else dict(arithmetic=self.base["arithmetic"])
        combined = envelopes(self.combined, self.trial if timed else None)
        proof = self.proof(timed)
        return proof, "\n".join(_render(base, combined, proof))

    def test_improvement_and_two_different_clocks(self):
        for row in self.trial["updates"]:
            for w in row["workers"]:
                w["seconds"] *= .9
            row.update(seconds=9., throughput=2097152/9)
            for event in row["sections"] or []:
                event[1] = event[5] = .125
                event[3] = event[7] = 2.25
        proof, text = self.report()
        self.assertEqual(proof["timing"]["metrics"], 120)
        values = proof["effect"]
        r = values["positions_per_second"]
        self.assertAlmostEqual(r["synchronized"]["ratio"], 10/9)
        self.assertEqual(r["wall"]["ratio"], 1.)
        self.assertEqual(r["synchronized"]["saved_seconds_per_update"], 1.)
        self.assertAlmostEqual(values["warmup_saved_ms"]["all"]["targets"], 550.)
        self.assertAlmostEqual(values["warmup_saved_ms"]["slowest"]["backward"], 500.)
        for x in ("120/120", "+11.11%", "+550.000", "1.0000×", "209,715.2"):
            self.assertIn(x, text)
        self.assertNotIn(self.a["initial"]["teacher"], text + str(proof))

    def test_regression(self):
        for row in self.trial["updates"]:
            for w in row["workers"]:
                w["seconds"] *= 1.2
            row.update(seconds=12., throughput=2097152/12, elapsed_ns=row["count"] * 13 * 10**9)
            for event in row["sections"] or []:
                event[1] += .25
        _, text = self.report()
        for x in ("0.8333×", "-16.67%", "-250.000", "-2.0000"):
            self.assertIn(x, text)

    def test_precision_and_historical_agreement(self):
        self.assertIn("No sustained", self.report(False)[1])
        self.combined["stability"]["settings"]["bf16_reduction"] = False
        self.trial["stability"]["bf16_reduction"] = False
        proof, text = self.report()
        self.assertIs(proof["precision"], False)
        self.assertIsNone(proof["effect"])
        self.assertIn("Historical agreement failed", text)
        self.assertNotIn("Rate ratio", text)
        self.trial["stability"]["bf16_reduction"] = True
        with self.assertRaises(ValueError):
            self.proof()

    def test_changed_local_gradient_for_second_step_and_restore(self):
        for key in ("n2", "nr", "c2", "cr"):
            self.combined["updates"][key]["local"][3]["sha256"] = "f" * 64
        proof, text = self.report(False)
        self.assertEqual(sum(proof["updates"].values()), 2)
        self.assertIn("Historical agreement failed", text)

    def test_inexact_is_retained(self):
        m = self.combined["updates"]["c1"]["metrics"]
        old = m["grad"]
        for d, marker in ((1e-4, "within tolerance but inexact"), (1., "outside tolerance")):
            m["grad"] = old + d
            fraction = (m["grad"] - old) / (.002 * m["grad"])
            delta = dict(exact=False, passed=fraction <= 1., max_abs=m["grad"]-old,
                         max_fraction=fraction)
            self.combined.update(exact=False, passed=delta["passed"])
            self.combined["comparisons"]["c1_vs_n1"].update(delta, scalars=delta)
            proof, text = self.report(False)
            self.assertIsNone(proof["effect"])
            self.assertIn(marker, text)

    def test_no_matched_rates_or_sections_on_drift_or_limit(self):
        for variant in ("clipped", "moments", "metric", "memory"):
            with self.subTest(variant=variant):
                self.trial["updates"] = deepcopy(self.t["updates"])
                u = self.trial["updates"]
                if variant in ("clipped", "moments"):
                    u[0 if variant == "clipped" else -1]["state"][variant]["sha256"] = "f" * 64
                elif variant == "metric":
                    u[93]["metrics"]["grad"] += 1e-12
                else:
                    u[25]["workers"][1]["memory"]["reserved"] = 78 << 30
                proof, text = self.report()
                self.assertIsNone(proof["effect"])
                self.assertIn("No matched speedup", text)
                self.assertNotIn("Rate ratio", text)
                self.assertNotIn("Warmup event times", text)
                if variant == "metric":
                    self.assertIn("119/120", text)

    def test_tampering_and_missing_evidence(self):
        new = envelopes(self.combined, self.trial)
        self.assertNotIn("Rate ratio", "\n".join(_render(self.base, new)))
        proof = self.proof()
        for key, field, wrong in (("reports", "graph_timing", "2"*64), ("updates", "cr", False),
                                  ("summaries", "combined", "3"*64), ("timing", "inputs", 119),
                                  ("timing", "setup", 1), ("timing", "metrics", 119),
                                  ("effect", "warmup_saved_ms", {})):
            with self.subTest(key=key), patch.dict(proof[key], {field: wrong}), self.assertRaises(ValueError):
                _render(self.base, new, proof)
        with self.assertRaises(ValueError):
            _render(self.base, new, self.proof(False))
        with self.assertRaises(ValueError):
            _render(self.base, self.base, proof)
        with self.assertRaises(ValueError):
            project.project(self.a, self.combined, pins=dict(graph="0"*64, combined=_hash(self.combined)))
        self.trial["updates"].pop()
        with self.assertRaises(ValueError):
            self.proof()

    def test_summary_only_requires_consistent_phase_shares_and_clock_margin(self):
        new = envelopes(self.combined, self.trial)
        sample = new["timing"]["summary"]["warmup_sections"]["all"]
        # Preserve the sum of means, change their attribution.
        sample["phases"]["targets"]["mean_ms"] += 10
        sample["phases"]["backward"]["mean_ms"] -= 10
        with self.assertRaises(ValueError):
            _render(self.base, new)
        sample["phases"]["targets"]["mean_ms"] -= 10
        sample["phases"]["backward"]["mean_ms"] += 10
        sample["margin_seconds"] -= .01
        with self.assertRaises(ValueError):
            _render(self.base, new)

    def test_cli_matches_pinned_bytes(self):
        combined = envelopes(self.combined, self.trial)
        values = [combined["arithmetic"], combined["timing"], self.proof()]
        args = ["combined_effect", "--arithmetic", "a", "--sha256", _hash(values[0]),
                "--timing", "t", "--timing-sha256", _hash(values[1]),
                "--matches", "p", "--matches-sha256", _hash(values[2])]
        output = StringIO()
        with patch("sys.argv", args), patch("combined_effect.table.reference", return_value=self.base), \
                patch("pathlib.Path.read_bytes", side_effect=[canonical(x)+b"\n" for x in values]), \
                redirect_stdout(output):
            main()
        self.assertIn("120/120", output.getvalue())
        self.assertIn(_hash(values[2]), output.getvalue())
