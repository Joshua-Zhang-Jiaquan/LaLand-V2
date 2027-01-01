"""Generated eight-rank fixtures, including adverse results and incomplete evidence."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from stable_device import checks
from stable_device.tests.test_evidence import example
from graph_effect import envelope, project, reference, timing
from graph_effect.__main__ import main
from stable_device.entry import canonical
from graph_effect.table import _render


def envelopes(a, t=None):
    out = dict(arithmetic=dict(summary=checks.validate(a), receipt=project._hash(a)))
    if t:
        data = dict(checks.validate_timing(t, a), launcher_seconds=2100.)
        out.update(timing=dict(summary=data, receipt=project._hash(t)))
    return out


class Evidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t, cls.a = example()
        cls.base = envelopes(cls.a, cls.t)
        cls.graph = deepcopy(cls.a)
        cls.trial = deepcopy(cls.t)
        for record in (cls.graph, cls.trial):
            for w in record["workers"]:
                w["start_ns"] += 1000
                w["end_ns"] += 1000

    def setUp(self):
        self.enterContext(patch.object(project, "PRIOR_STRICT", project._hash(self.a)))

    def compare(self, a, t=None):
        base = self.base if t else {"arithmetic": self.base["arithmetic"]}
        graph = envelopes(a, t)
        pins = dict(stable=project._hash(self.a), graph=project._hash(a))
        if t:
            pins.update(stable_timing=project._hash(self.t), graph_timing=project._hash(t))
        proof = project.project(self.a, a, pins=pins, stable_timing=self.t if t else None,
                                graph_timing=t)
        return "\n".join(_render(base, graph, proof))

    def test_full_agreement_and_slower_replay(self):
        t = deepcopy(self.trial)
        for u in t["updates"]:
            for w in u["workers"]:
                w["seconds"] *= 1.2
            u.update(throughput=2097152 / 12, seconds=12., elapsed_ns=u["count"] * 13 * 10**9)
        text = self.compare(self.graph, t)
        for marker in ("120/120", "120 yes", "0.8333×", "-16.67%", "+2.0000", "209,715.2"):
            self.assertIn(marker, text)
        self.assertNotIn(self.a["initial"]["teacher"], text)

    def test_arithmetic_only_and_prior_mismatch(self):
        self.assertIn("No verified replay timing", self.compare(self.graph))
        a = deepcopy(self.graph)
        for k in ("n2", "c2", "nr", "cr"):
            a["updates"][k]["state"]["weights"]["sha256"] = "f" * 64
        self.assertIn("Historical agreement failed", self.compare(a))

    def test_inexact_and_failed_comparisons(self):
        for change, status in ((1e-4, "inexact within tolerance"), (1., "outside tolerance")):
            a = deepcopy(self.graph)
            m = a["updates"]["c1"]["metrics"]
            old = m["grad"]
            m["grad"] += change
            distance = m["grad"] - old
            fraction = distance / (0.002 * m["grad"])
            delta = dict(passed=fraction <= 1., exact=False, max_abs=distance, max_fraction=fraction)
            a.update(exact=False, passed=delta["passed"])
            a["comparisons"]["c1_vs_n1"].update(delta, scalars=delta)
            text = self.compare(a)
            self.assertIn(status, text)
            self.assertNotIn("Rate ratio", text)

    def test_drift_in_one_metric_or_final_optimizer_state(self):
        t = deepcopy(self.trial)
        t["updates"][67]["metrics"]["grad"] += 1e-12
        text = self.compare(self.graph, t)
        self.assertIn("119/120", text)
        self.assertNotIn("×", text)
        t = deepcopy(self.trial)
        t["updates"][-1]["state"]["moments"]["sha256"] = "2" * 64
        text = self.compare(self.graph, t)
        self.assertIn("120 no", text)
        self.assertNotIn("×", text)

    def test_prefix_and_memory(self):
        t = deepcopy(self.trial)
        t["updates"][0]["state"]["clipped"]["sha256"] = "f" * 64
        self.assertIn("Timing unusable", self.compare(self.graph, t))
        t = deepcopy(self.trial)
        t["updates"][25]["workers"][1]["memory"]["reserved"] = 78 << 30
        self.assertIn("Timing unusable", self.compare(self.graph, t))

    def test_summary_only_and_wrong_pin(self):
        graph = envelopes(self.graph, self.trial)
        text = "\n".join(_render(self.base, graph))
        self.assertIn("unverified", text)
        self.assertIn("conditional on", text)
        with self.assertRaises(ValueError):
            _render(self.base, self.base)
        with self.assertRaises(ValueError):
            project.project(self.a, self.graph, pins=dict(stable=project._hash(self.a), graph="0"*64))
        raw = b'{"summary":{},"receipt":"invalid"}\n'
        with patch("pathlib.Path.read_bytes", return_value=raw):
            for pin in ("0"*64, sha256(raw).hexdigest()):
                with self.assertRaises(ValueError):
                    envelope("synthetic", pin)

    def test_cli_envelopes_and_projection(self):
        graph = envelopes(self.graph, self.trial)
        pins = dict(stable=project._hash(self.a), graph=project._hash(self.graph),
                    stable_timing=project._hash(self.t), graph_timing=project._hash(self.trial))
        proof = project.project(self.a, self.graph, pins=pins,
                                stable_timing=self.t, graph_timing=self.trial)
        values = [graph["arithmetic"], graph["timing"], proof]
        args = ["graph_effect", "--arithmetic", "a", "--sha256", project._hash(values[0]),
                "--timing", "t", "--timing-sha256", project._hash(values[1]),
                "--matches", "p", "--matches-sha256", project._hash(proof)]
        output = StringIO()
        with patch("sys.argv", args), patch("graph_effect.table.reference", return_value=self.base), \
                patch("pathlib.Path.read_bytes", side_effect=[canonical(x)+b"\n" for x in values]), \
                redirect_stdout(output):
            main()
        self.assertIn("120/120", output.getvalue())
        self.assertIn(project._hash(proof), output.getvalue())

    def test_changed_input_and_proof_rejected(self):
        pins = dict(stable=project._hash(self.a), graph=project._hash(self.graph))
        proof = project.project(self.a, self.graph, pins=pins)
        a, b = checks.validate(self.a), checks.validate(self.graph)
        project.verify(proof, a, b)
        for bad in (False, 1):
            proof["updates"]["n1"] = bad
            with self.assertRaises(ValueError):
                project.verify(proof, a, b)
        t = deepcopy(self.trial)
        t["updates"].pop()
        with self.assertRaises(ValueError):
            self.compare(self.graph, t)

    def test_checked_in_reference_and_changed_interval(self):
        base = reference(True)
        t = base["timing"]["summary"]
        self.assertAlmostEqual(t["rates"]["synchronized"]["positions_per_second"], 78518.123, 3)
        t["rates"]["synchronized"]["ci95"][0] += 1
        with self.assertRaises(ValueError):
            timing(t)
