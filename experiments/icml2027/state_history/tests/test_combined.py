"""Invent two new bills and duplicate the public clock as a null-effect fixture."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import combined_account
from combined_effect import effect, project, reference
from graph_effect.project import _hash
from stable_device.entry import canonical
from state_history import analyze
from state_history.evidence import STAGE, diagnostic


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = combined_account.opening()

    def setUp(self):
        temp = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        if self._testMethodName != "test_complete_bundle":
            opening = patch.object(combined_account, "opening", return_value=self.previous)
            opening.start()
            self.addCleanup(opening.stop)
        refs = reference(True)
        a, t = refs["arithmetic"]["summary"], refs["timing"]["summary"]
        self.a = dict(summary=a, receipt=_hash("test arithmetic"))
        self.t = dict(summary=t, receipt=_hash("test timing"))
        start, bills = self.previous["cutoff_ms"] + 1, []
        for k, ms in (("numerical", 1000000), ("throughput", 4000000)):
            end = start + ms + 3000
            bills.append(dict(study=k, status="job_succeeded", billed_ms=ms,
                              created_ms=start, end_ms=end, closed_sha256=_hash(k)))
            start = end + 1
        self.b = dict(stage_sha256=STAGE, entries=bills)
        clock_hash = _hash({k: v for k, v in t.items() if k != "launcher_seconds"})
        self.m = dict(
            version=project.VERSION, starts=True, precision=True, allocation=True,
            reports=dict(project.PRIOR, combined=_hash("raw"), combined_timing=_hash("time")),
            summaries=dict(graph=_hash(a), combined=_hash(a), graph_timing=clock_hash,
                           combined_timing=clock_hash),
            updates=dict.fromkeys(a["updates"], True),
            timing=dict(setup=True, inputs=120, metrics=120,
                        states={"1": True, "2": True, "120": True}),
            effect=effect(t, t),
        )

    def options(self, timed=True):
        items = dict(charges=self.b, arithmetic=self.a, matches=self.m)
        if timed:
            items["timing"] = self.t
        else:
            self.b["entries"] = self.b["entries"][:1]
            self.m.update(timing=None, effect=None)
            for key in ("reports", "summaries"):
                for k in ("graph_timing", "combined_timing"):
                    self.m[key].pop(k, None)
        kwargs = {}
        for k, obj in items.items():
            data = canonical(obj) + b"\n"
            p = self.folder / k
            p.write_bytes(data)
            kwargs[k] = p
            kwargs[k + "_sha256"] = sha256(data).hexdigest()
        return kwargs

    def test_complete_bundle(self):
        result = analyze(**self.options())
        self.assertEqual(result["rates"]["Graph"], result["rates"]["Combined"])
        self.assertEqual(result["fixed"]["Graph"], result["fixed"]["Combined"])
        self.assertEqual(result["hours"]["campaign"] * 3600000,
                         self.previous["campaign"]["room"] - 40000000)
        self.assertEqual(result["hours"]["finalist"] * 450, 50692)

    def test_arithmetic_only_and_partial(self):
        options = self.options(timed=False)
        r, _, cost, _ = diagnostic(**options)
        self.assertEqual(list(r), ["Graph"])
        self.assertEqual(cost, self.previous["diagnostic_chain_ms"] + 8000000)
        with self.assertRaises(ValueError):
            diagnostic(**dict(options, matches_sha256=None))
        with self.assertRaises(ValueError):
            diagnostic(**dict(options, charges_sha256="0" * 64))

    def test_lost_agreement_or_failed_invoice(self):
        self.b["entries"][1]["status"] = "job_failed"
        r, _, cost, _ = diagnostic(**self.options())
        self.assertEqual(list(r), ["Graph"])
        self.assertEqual(cost, self.previous["diagnostic_chain_ms"] + 40000000)
        self.b["entries"][1]["status"] = "job_succeeded"
        self.m["timing"]["metrics"] = 119
        with self.assertRaises(ValueError):
            diagnostic(**self.options())
        self.m["effect"] = None
        self.assertEqual(list(diagnostic(**self.options())[0]), ["Graph"])

    def test_rebound_timing(self):
        self.m["summaries"]["combined_timing"] = _hash("unrelated")
        with self.assertRaises(ValueError):
            diagnostic(**self.options())

    def test_missing_or_mutated_files(self):
        options = self.options()
        options["arithmetic"].write_bytes(b"{}\n")
        with self.assertRaises(ValueError):
            diagnostic(**options)
        with self.assertRaises(ValueError):
            diagnostic(d2_rate=120000)
