"""Generated closures and envelopes after the fixed public predecessor."""

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import combined_account as ledger
from combined_account.__main__ import main, render
from diagnostic_account import END, HOUR
from graph_effect.tests.test_report import envelopes
from stable_device.tests.test_evidence import example


def digest(name):
    return sha256(name.encode()).hexdigest()


def row(name, start, ms):
    return dict(study=name, created_ms=start, end_ms=start+ms+17, billed_ms=ms,
                status="job_succeeded", closed_sha256=digest(name))


class TestAccount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paid = ledger.opening()
        timing, arithmetic = example()
        cls.exports = envelopes(arithmetic, timing)
        prior = ledger.graph_effect.envelope(ledger.ROOT / "graph_device/arithmetic.json",
                                             ledger.reuse_account.ARITHMETIC)
        # The invented successful comparison must reproduce these six public metrics.
        for name, update in cls.exports["arithmetic"]["summary"]["updates"].items():
            ref = prior["summary"]["updates"]["c"+name[1:]]
            assert update["data"] == ref["data"]
            update["metrics"] = deepcopy(ref["metrics"])

    def setUp(self):
        tmp = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.old = deepcopy(self.paid)
        self.enterContext(patch.object(ledger, "opening", return_value=self.old))
        self.first = row("numerical", self.old["cutoff_ms"], 120001)
        self.second = row("throughput", self.first["end_ms"], 2100001)
        self.records = deepcopy(self.exports)

    def args(self, count=2, *, arithmetic=True, timing=False, raw=None):
        data = dict(stage_sha256=self.old["stage_sha256"], entries=[self.first, self.second][:count])
        items = {"path": data if raw is None else raw}
        if arithmetic:
            items["arithmetic"] = self.records["arithmetic"]
        if timing:
            items["timing"] = self.records["timing"]
        result = {}
        for key, value in items.items():
            blob = value if type(value) is bytes else ledger.entry.canonical(value) + b"\n"
            path = self.folder / key
            path.write_bytes(blob)
            result[key] = path
            result["sha256" if key == "path" else key+"_sha256"] = sha256(blob).hexdigest()
        return result

    def test_opening_and_terms(self):
        self.assertEqual(self.old["diagnostic_chain_ms"], 54_448_000)
        self.assertEqual(self.old["phases"]["diagnose"]["room"], 1_584_280_000)
        self.assertEqual(self.old["campaign"]["room"], 17_147_920_000)
        self.assertEqual(self.old["cutoff_ms"], 1798822643000)
        self.assertEqual(self.old["open_qr7_cards"], 32)
        self.assertIn(ledger.entry.UNIT["receipt"], self.old["used_sha256"])
        spec = ledger.entry.spec()
        for changed in (dict(priority=2), dict(world=16), dict(credit_hours=False),
                        dict(audit_targets=False), dict(teacher="native")):
            with patch.object(ledger.entry, "spec", return_value=dict(spec, **changed)):
                with self.assertRaises(ValueError):
                    ledger._terms()

    def test_two_bills_and_timing(self):
        kw = self.args(timing=True)
        r = ledger.account(**kw)
        self.assertTrue(r["public_arithmetic_ok"])
        self.assertTrue(r["timing"]["usable_for_feasibility"])
        self.assertEqual(r["charge_ms"], 8 * 2_220_002)
        self.assertEqual(r["credit_ms"], 0)
        a, b = r["entries"]
        self.assertEqual(a["room_at_booking_ms"], 1_584_280_000 - 4*HOUR)
        self.assertEqual(b["room_at_booking_ms"], a["room_after_ms"] - 16*HOUR)
        self.assertEqual(b["room_after_ms"], 1_584_280_000 - r["charge_ms"])
        self.assertEqual(r["campaign"]["room"], 17_147_920_000 - r["charge_ms"])
        self.assertEqual(r["campaign"]["qr7_hold"], 5_510_400_000)
        paid = ledger.paid_base(**kw)
        self.assertEqual(paid["cutoff_ms"], self.second["end_ms"])
        self.assertEqual(paid["diagnostic_chain_ms"], 54_448_000 + r["charge_ms"])
        self.assertEqual(paid["phases"]["diagnose"]["original_paid"], r["diagnose"]["paid"])
        self.assertEqual(self.old, self.paid)
        self.assertIn(self.records["timing"]["receipt"], paid["used_sha256"])

    def test_cli_excludes_individual_receipts(self):
        kw = self.args()
        text = StringIO()
        with redirect_stdout(text):
            main([str(kw["path"]), "--sha256", kw["sha256"],
                  "--arithmetic", str(kw["arithmetic"]), "--arithmetic-sha256",
                  kw["arithmetic_sha256"]])
        report = ledger.account(**kw)
        self.assertEqual(text.getvalue(), render(report))
        for present in ("5/5", "without a verified timing", "1530:40:00.000", kw["sha256"]):
            self.assertIn(present, text.getvalue())
        for private in (self.first["closed_sha256"], self.records["arithmetic"]["receipt"],
                        str(self.first["created_ms"]), str(self.folder)):
            self.assertNotIn(private, text.getvalue() + str(report))

    def test_abort_and_overrun(self):
        end = self.first["created_ms"] + HOUR
        for state, bill in (("job_stopped", 0), ("job_failed", 567), ("job_abnormal", 120000),
                            ("job_succeeded", HOUR//2+1)):
            with patch.dict(self.first, status=state, billed_ms=bill, end_ms=end):
                r = ledger.account(**self.args(1, arithmetic=False))
                self.assertFalse(r["public_arithmetic_ok"])
                self.assertEqual(r["charge_ms"], 8 * bill)
                self.assertEqual(r["entries"][0]["overrun_ms"], max(0, bill-HOUR//2))
                self.second.update(row("throughput", self.first["end_ms"], 1000))
                with self.assertRaises(ValueError):
                    ledger.account(**self.args())
        self.second.update(end_ms=END*1000+1, billed_ms=2*HOUR+1, status="job_failed")
        r = ledger.account(**self.args())
        self.assertEqual(r["charge_ms"], 8*(120001+2*HOUR+1))
        self.assertFalse(r["entries"][1]["capacity_ok"])
        self.assertEqual(r["entries"][1]["overrun_ms"], 1)

    def test_both_budget_limits_and_negative_balance(self):
        for pool in (self.old["campaign"], self.old["phases"]["diagnose"]):
            with patch.dict(pool, room=4*HOUR-1,
                            original_paid=pool["limit"]-pool["qr7_hold"]-4*HOUR+1):
                r = ledger.account(**self.args(1))
                self.assertEqual(r["entries"][0]["room_at_booking_ms"], -1)
                self.assertFalse(r["public_arithmetic_ok"])
                with self.assertRaises(ValueError):
                    ledger.account(**self.args())
                with patch.dict(self.first, billed_ms=HOUR//2, end_ms=self.first["created_ms"]+HOUR):
                    self.assertEqual(ledger.account(**self.args(1))["entries"][0]["room_after_ms"], -1)

    def test_bad_order_and_missing_or_invalid_pins(self):
        for case in (dict(arithmetic=False), dict(count=0), dict(count=1, timing=True),
                     dict(raw=b'{"entries":[],"entries":[]}')):
            with self.subTest(case=case), self.assertRaises(ValueError):
                ledger.account(**self.args(**case))
        for edits in (dict(status="job_running"), dict(billed_ms=True),
                      dict(created_ms=self.old["cutoff_ms"]-1), dict(study="throughput")):
            with patch.dict(self.first, edits), self.assertRaises(ValueError):
                ledger.account(**self.args())
        for edits in (dict(created_ms=self.first["end_ms"]-1), dict(closed_sha256=self.first["closed_sha256"])):
            with patch.dict(self.second, edits), self.assertRaises(ValueError):
                ledger.account(**self.args())
        for key in ("sha256", "arithmetic_sha256", "timing_sha256"):
            with self.assertRaises(ValueError):
                ledger.account(**dict(self.args(timing=True), **{key: digest(key)}))
        with self.assertRaises(ValueError):
            ledger.account(**dict(self.args(), timing=self.folder))
        with self.assertRaises(ValueError):
            ledger.account(**dict(self.args(), arithmetic_sha256=None))

    def test_reused_evidence(self):
        for h in self.old["used_sha256"]:
            with patch.dict(self.first, closed_sha256=h), self.assertRaises(ValueError):
                ledger.account(**self.args(1, arithmetic=False))
        a, t = self.records["arithmetic"], self.records["timing"]
        for h in (self.first["closed_sha256"], self.second["closed_sha256"],
                  ledger.entry.UNIT["receipt"]):
            with patch.dict(a, receipt=h), self.assertRaises(ValueError):
                ledger.account(**self.args())
        for h in (self.first["closed_sha256"], a["receipt"], ledger.entry.UNIT["receipt"]):
            with patch.dict(t, receipt=h), self.assertRaises(ValueError):
                ledger.account(**self.args(timing=True))

    def test_failed_numeric_or_changed_predecessor(self):
        s = self.records["arithmetic"]["summary"]
        for frac in (0.5, 2.):
            pair = s["comparisons"]["c1_vs_n1"]
            for bound in (s, s["tensors"], pair, pair["tensors"]):
                bound.update(passed=frac <= 1, exact=False, max_fraction=frac, max_abs=frac*1e-5)
            r = ledger.account(**self.args(1))
            self.assertEqual(r["exact_checks"], 4)
            self.assertFalse(r["public_arithmetic_ok"])
            with self.assertRaises(ValueError):
                ledger.account(**self.args())
        self.records = deepcopy(self.exports)
        for update in self.records["arithmetic"]["summary"]["updates"].values():
            update["metrics"]["grad"] += .5
        result = ledger.account(**self.args(1))
        self.assertFalse(result["prior_observations_match"])
        with self.assertRaises(ValueError):
            ledger.account(**self.args())

    def test_bad_clocks_and_summary(self):
        self.first["billed_ms"] = 1
        with self.assertRaisesRegex(ValueError, "exceeds billed"):
            ledger.account(**self.args(1))
        self.first["billed_ms"] = 120001
        self.second["billed_ms"] = 2100000-1
        with self.assertRaisesRegex(ValueError, "exceeds billed"):
            ledger.account(**self.args(timing=True))
        t = self.records["timing"]["summary"]
        for updates in (dict(private=0), dict(credit_hours=False), dict(approved=True),
                        dict(warmup_sections={})):
            with patch.dict(t, updates), self.assertRaises(ValueError):
                ledger.account(**self.args(timing=True))

    def test_timing_schema_allows_empty_slowest_cells(self):
        timing = self.records["timing"]
        rows = timing["summary"]["warmup_sections"]["slowest"]["rows"]
        for slot in rows.values():
            slot["ordinary"] = deepcopy(slot["all"])
            slot["linked"] = dict(observations=0)
        ledger._timing_schema(timing)
        rows["sync"]["linked"]["observations"] = 1
        with self.assertRaises(ValueError):
            ledger._timing_schema(timing)

    def test_symlink_and_canonical_projection(self):
        kw = self.args(1)
        wrong = self.folder / "symlink"
        wrong.symlink_to(kw["arithmetic"])
        with self.assertRaises(ValueError):
            ledger.account(**dict(kw, arithmetic=wrong))
        blob = kw["arithmetic"].read_bytes().rstrip()
        kw["arithmetic"].write_bytes(blob)
        with self.assertRaises(ValueError):
            ledger.account(**dict(kw, arithmetic_sha256=sha256(blob).hexdigest()))

    def test_negative_timing_flags_still_paid(self):
        t = self.records["timing"]["summary"]
        t["first_two"][1]["state"] = False
        t.update(usable_for_feasibility=False, matches_arithmetic=False)
        kw = self.args(timing=True)
        report = ledger.account(**kw)
        self.assertFalse(report["timing"]["usable_for_feasibility"])
        self.assertEqual(report["charge_ms"], 8 * (120001+2100001))
        with self.assertRaises(ValueError):
            ledger.paid_base(**kw)
