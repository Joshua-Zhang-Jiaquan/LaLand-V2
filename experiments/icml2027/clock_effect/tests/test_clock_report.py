"""Generated strict reports and synthetic release pins. No real workers or data."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from clock_device import entry
import combined_effect
from combined_effect import project as old
from generated_device.tests.test_verify_result import pin
from graph_effect.project import _hash
from graph_effect.tests.test_report import envelopes
from stable_device.entry import canonical
from stable_device.tests.test_evidence import example

import clock_effect as study
from clock_effect import project, table
from clock_effect.__main__ import main


def shift(record):
    result = deepcopy(record)
    for w in result["workers"]:
        w["start_ns"] += 1000
        w["end_ns"] += 1000
    return result


class Reports(TestCase):
    @classmethod
    def setUpClass(cls):
        t, a = example()
        cls.graph = envelopes(a, t)
        cls.t, cls.a = shift(t), shift(a)
        cls.base = envelopes(cls.a, cls.t)
        cls.base["timing"]["receipt"] = pin("baseline receipt")
        cls.graph_pins = dict(graph=_hash(a), graph_timing=_hash(t))
        cls.pins = dict(combined=_hash(cls.a), combined_timing=_hash(cls.t))
        with patch.object(old, "PRIOR", cls.graph_pins):
            cls.matches = old.project(a, cls.a, graph_timing=t, combined_timing=cls.t,
                                      pins=dict(cls.graph_pins, **cls.pins))

    def setUp(self):
        self.clock, self.rate = shift(self.a), shift(self.t)
        self.enterContext(patch.object(old, "PRIOR", self.graph_pins))
        self.enterContext(patch.object(combined_effect, "reference", return_value=self.graph))
        unit = dict(ticket=pin("ticket"), closure=pin("closure"), report=_hash(self.t),
                    receipt=self.base["timing"]["receipt"])
        self.enterContext(patch.multiple(
            entry, PRIOR_STRICT=_hash(self.a), PRIOR_TIMING=_hash(self.t),
            COMBINED_MS=30000, COMBINED_RATE_MS=2100000, UNIT=unit,
        ))
        root = self.enterContext(TemporaryDirectory(dir=Path(__file__).parent))
        self.root = Path(root)
        self.enterContext(patch.object(study, "ROOT", self.root))
        evidence = dict(self.base, matches=self.matches)
        self.enterContext(patch.dict(study.BASE, {k: self.put(k, v) for k, v in evidence.items()}))

    def put(self, name, d):
        (self.root/(name+".json")).write_bytes(canonical(d) + b"\n")
        return _hash(d)

    def proof(self, timed=True):
        pins = dict(combined=_hash(self.a), clock=_hash(self.clock))
        if not timed:
            return project.project(self.a, self.clock, pins=pins)
        pins.update(combined_timing=_hash(self.t), clock_timing=_hash(self.rate))
        return project.project(self.a, self.clock, pins=pins, combined_timing=self.t,
                               clock_timing=self.rate)

    def test_real_reference_contract(self):
        self.assertEqual(study.reference(True), self.base)
        self.assertEqual(study.reference(False), {"arithmetic": self.base["arithmetic"]})
        for key in study.BASE:
            with patch.dict(study.BASE, {key: None}), self.assertRaises(ValueError):
                study.reference(False)
        for change in (dict(PRIOR_TIMING=None), dict(PRIOR_STRICT=pin("other")),
                       dict(UNIT=dict(entry.UNIT, receipt=pin("wrong"))),
                       dict(COMBINED_MS=100), dict(COMBINED_RATE_MS=100)):
            with patch.multiple(entry, **change), self.assertRaises(ValueError):
                study.reference(False)
        changed = deepcopy(self.matches)
        changed["timing"]["metrics"] = 119
        changed["effect"] = None
        with patch.dict(study.BASE, matches=self.put("matches", changed)), self.assertRaises(ValueError):
            study.reference(True)
        with self.assertRaises(ValueError):
            study.reference(True)

    def test_integrated_cli_and_signed_effect(self):
        for row in self.rate["updates"]:
            for worker in row["workers"]:
                worker["seconds"] *= .9
            row.update(seconds=9., throughput=2097152/9)
            for sample in row["sections"] or []:
                sample[3] = sample[7] = 2.25
        proof = self.proof()
        trial = envelopes(self.clock, self.rate)
        effect = project.verify(proof, self.base["arithmetic"]["summary"],
                                trial["arithmetic"]["summary"], self.base["timing"]["summary"],
                                trial["timing"]["summary"])
        self.assertTrue(project.matched(proof, trial["arithmetic"]["summary"]))
        self.assertEqual(proof["version"], "d2-clock-agreement-v1")
        self.assertEqual(set(proof["reports"]), {"combined", "combined_timing", "clock", "clock_timing"})
        self.assertTrue(proof["teacher"] and all(proof["inputs"].values()))
        rates = effect["positions_per_second"]
        self.assertEqual(rates["wall"]["ratio"], 1.)
        self.assertAlmostEqual(rates["synchronized"]["ratio"], 10/9)
        self.assertEqual(rates["synchronized"]["combined"], 209715.2)
        self.assertAlmostEqual(rates["synchronized"]["clock"], 2097152/9)
        self.assertEqual(rates["synchronized"]["saved_h100_seconds_per_update"], 8.)
        self.assertAlmostEqual(effect["warmup_saved_ms"]["all"]["backward"], 500.)
        args = ["clock_effect"]
        for name, data in dict(trial, matches=proof).items():
            flag = "--sha256" if name == "arithmetic" else f"--{name}-sha256"
            path = "observed-" + name
            args += ["--"+name, str(self.root/(path+".json")), flag, self.put(path, data)]
        stream = StringIO()
        with patch("sys.argv", args), redirect_stdout(stream):
            main()
        for part in ("120/120", "120 yes", "+11.11%", "+500.000", "1.0000×", _hash(proof)):
            self.assertIn(part, stream.getvalue())
        self.assertNotIn(self.a["initial"]["teacher"], str(proof) + stream.getvalue())

    def test_slowdown_remains_signed(self):
        for row in self.rate["updates"]:
            for worker in row["workers"]:
                worker["seconds"] *= 1.2
            row.update(throughput=2097152 / 12, seconds=12., elapsed_ns=row["count"] * 13 * 10**9)
        proof = self.proof()
        values = proof["effect"]["positions_per_second"]
        self.assertEqual(values["synchronized"]["saved_h100_seconds_per_update"], -16.)
        self.assertAlmostEqual(values["wall"]["ratio"], 11/13)
        text = table.report(envelopes(self.clock, self.rate), proof)
        self.assertIn("-16.67%", text)
        self.assertIn("-16.0000", text)

    def test_arithmetic_negative_controls(self):
        for name in ("n2", "nr", "c2", "cr"):
            self.clock["updates"][name]["identity"]["inputs"][0][0]["inputs"] = pin("other row")
        proof = self.proof(False)
        trial = envelopes(self.clock)
        self.assertEqual(sum(proof["inputs"].values()), 2)
        self.assertFalse(project.matched(proof, trial["arithmetic"]["summary"]))
        self.assertIn("Stop before timing", table.report(trial, proof))
        self.clock = shift(self.a)
        self.clock["initial"]["teacher"] = pin("other teacher")
        proof = self.proof(False)
        self.assertFalse(proof["teacher"] or proof["starts"])
        self.assertIsNone(project.verify(proof, self.base["arithmetic"]["summary"],
                                        envelopes(self.clock)["arithmetic"]["summary"]))
        with self.assertRaises(ValueError):
            project.project(self.a, self.clock, pins=dict(combined=pin("x"), clock=_hash(self.clock)))

    def test_inexact_steps_and_unverified_evidence(self):
        m = self.clock["updates"]["c1"]["metrics"]
        grad = m["grad"]
        for n, label in ((1e-4, "inexact within tolerance"), (1., "outside tolerance")):
            m["grad"] = grad + n
            ratio = (m["grad"] - grad) / (.002 * m["grad"])
            status = dict(exact=False, passed=ratio <= 1, max_abs=m["grad"] - grad, max_fraction=ratio)
            self.clock.update(exact=False, passed=status["passed"])
            self.clock["comparisons"]["c1_vs_n1"].update(status, scalars=status)
            proof = self.proof(False)
            self.assertIn(label, table.report(envelopes(self.clock), proof))
        self.assertNotIn("Rate ratio", table.report(envelopes(shift(self.a), self.rate)))

    def test_measurement_drift_withholds_savings(self):
        for i, field in ((0, "clipped"), (1, "weights"), (119, "moments"),
                         (96, "metrics"), (26, "memory")):
            with self.subTest(field=field):
                self.rate = shift(self.t)
                row = self.rate["updates"][i]
                if field == "metrics":
                    row["metrics"]["grad"] += 1e-12
                elif field == "memory":
                    row["workers"][5]["memory"]["reserved"] = 78 << 30
                else:
                    row["state"][field]["sha256"] = pin("different")
                proof = self.proof()
                self.assertIsNone(proof["effect"])
                text = table.report(envelopes(self.clock, self.rate), proof)
                self.assertIn("No matched speed", text)
                self.assertNotIn("Rate ratio", text)
                self.assertNotIn("Warmup sections", text)
                if field == "metrics":
                    self.assertIn("119/120", text)
        self.rate["updates"][80]["data"] = pin("different")
        with self.assertRaises(ValueError):
            self.proof()

    def test_tampered_projection(self):
        proof = self.proof()
        trial = envelopes(self.clock, self.rate)
        for change in (dict(teacher=False), dict(design=pin("other")), dict(baseline={}),
                       dict(inputs=dict(proof["inputs"], c1=False)), dict(reports={}),
                       dict(timing=dict(proof["timing"], metrics=119)), dict(effect={}),
                       dict(precision=1), dict(summaries={})):
            with self.assertRaises(ValueError):
                table.report(trial, dict(proof, **change))
        with self.assertRaises(ValueError):
            table.report(trial, self.proof(False))
        with self.assertRaises(ValueError):
            table.report(self.base, proof)
        with self.assertRaises(ValueError):
            project.project(self.a, self.clock, pins={}, combined_timing=self.t)
