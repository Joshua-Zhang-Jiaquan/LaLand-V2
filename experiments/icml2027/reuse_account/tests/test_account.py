"""Real public predecessors and generated seventh bills. No worker or scheduler."""

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import reuse_account as ledger
from reuse_account.__main__ import main, render
from reuse_summary import aggregate, canonical
from reuse_summary.tests.test_summary import reports


class AccountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prior = ledger.opening()
        cls.positive = aggregate(*reports())
        cls.negative = aggregate(*reports(cast=40., captured=40., refresh=10.))

    def setUp(self):
        folder = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "charge.json"
        self.summary = self.path.with_name("synthetic.json")
        self.old = deepcopy(self.prior)
        stub = patch.object(ledger, "opening", return_value=self.old)
        stub.start()
        self.addCleanup(stub.stop)
        t = self.old["cutoff_ms"]
        self.row = dict(study="reuse", status="job_succeeded", closed_sha256="f"*64,
                        created_ms=t, end_ms=t+ledger.LIMIT+5000, billed_ms=900001)
        self.data = dict(stage_sha256=ledger.STAGE, entries=[self.row])

    @staticmethod
    def put(path, raw):
        path.write_bytes(raw)
        return sha256(raw).hexdigest()

    def invoice(self):
        return dict(path=self.path, sha256=self.put(self.path, canonical(self.data) + b"\n"))

    def evidence(self, obj):
        digest = self.put(self.summary, canonical(obj) + b"\n")
        return dict(summary=self.summary, summary_sha256=digest)

    def test_opening(self):
        s = self.old
        self.assertEqual(s["input_sha256"], ledger.INVOICES[-1][1])
        self.assertEqual(len(set(s["used_sha256"])), 12)
        self.assertEqual(s["diagnostic_chain_ms"], 53_328_000)
        self.assertEqual(s["cutoff_ms"], 1798820430000)
        self.assertEqual(s["phases"]["diagnose"]["room"], 1_585_400_000)
        self.assertEqual(s["campaign"]["room"], 17_149_040_000)
        self.assertEqual(s["campaign"]["qr7_hold"], 5_510_400_000)
        self.assertLess(s["synchronized_upper"], 169454)

    def test_success(self):
        kw = dict(**self.invoice(), **self.evidence(self.positive))
        r = ledger.account(**kw)
        row, = r["entries"]
        self.assertTrue(row["success_in_limit"])
        self.assertEqual(row["booked_ms"], 9_600_000)
        self.assertEqual(row["room_at_booking_ms"], 1_575_800_000)
        self.assertEqual(row["room_after_ms"], 1_585_400_000 - 7_200_008)
        self.assertEqual(r["campaign"]["room"], 17_149_040_000 - 7_200_008)
        self.assertEqual(r["diagnose"]["room"], row["room_after_ms"])
        self.assertEqual(r["diagnostic_chain_ms"], 60_528_008)
        self.assertEqual(r["credit_ms"], 0)
        self.assertEqual(r["decision"], self.positive["decision"])
        s = ledger.paid_base(**kw)
        self.assertEqual(s["cutoff_ms"], self.row["end_ms"])
        self.assertEqual(set(s["used_sha256"]),
                         {*self.old["used_sha256"], self.row["closed_sha256"],
                          kw["summary_sha256"]})
        self.assertEqual(s["campaign"]["original_paid"], r["campaign"]["paid"])
        self.assertEqual(s["phases"]["diagnose"]["room"], row["room_after_ms"])
        self.assertEqual(s["open_qr7_cards"], 32)
        self.assertEqual(self.old, self.prior)

    def test_render_and_cli(self):
        kw = dict(**self.invoice(), **self.evidence(self.positive))
        output = StringIO()
        with redirect_stdout(output):
            main([str(self.path), "--sha256", kw["sha256"],
                  "--summary", str(self.summary), "--summary-sha256", kw["summary_sha256"]])
        text = output.getvalue()
        self.assertEqual(text, render(ledger.account(**kw)))
        for item in ("captured", "refresh", "8/3", "2:40:00.000", "1530:40:00.000",
                     "137,845.14", "169,454", kw["summary_sha256"]):
            self.assertIn(item, text)
        for item in (self.row["closed_sha256"], str(self.row["end_ms"]), str(self.path)):
            self.assertNotIn(item, text)

    def test_no_candidate_still_costs(self):
        self.row["billed_ms"] = ledger.LIMIT
        kw = dict(**self.invoice(), **self.evidence(self.negative))
        r = ledger.account(**kw)
        self.assertEqual(r["charge_ms"], ledger.HOLD)
        self.assertFalse(ledger.paid_base(**kw)["decision"]["integration_candidate"])
        self.assertIn("Neither change passed", render(r))

    def test_invoice_can_stand_alone(self):
        kw = self.invoice()
        r = ledger.account(**kw)
        self.assertIsNone(r["decision"])
        self.assertIn("no accompanying", render(r))
        with self.assertRaises(ValueError):
            ledger.paid_base(**kw, summary=None, summary_sha256=None)

    def test_aborted_or_overrun_charged(self):
        for status, bill in (("job_failed", 45), ("job_abnormal", 12), ("job_stopped", 0),
                             ("job_succeeded", ledger.LIMIT + 1)):
            self.row.update(status=status, billed_ms=bill)
            kw = dict(**self.invoice(), **self.evidence(self.positive))
            r = ledger.account(**kw)
            x, = r["entries"]
            self.assertFalse(x["success_in_limit"])
            self.assertEqual(x["overrun_ms"], max(0, bill - ledger.LIMIT))
            self.assertEqual(r["charge_ms"], 8 * bill)
            self.assertEqual(r["diagnose"]["room"], 1_585_400_000 - 8*bill)
            self.assertIsNone(r["decision"])
            self.assertIn("requires review", render(r))
            with self.assertRaises(ValueError):
                ledger.paid_base(**kw)

    def test_budget_and_coverage_breaches_preserve_bill(self):
        self.row["end_ms"] = ledger.bills.END * 1000 + 1
        r = ledger.account(**self.invoice(), **self.evidence(self.positive))
        self.assertFalse(r["entries"][0]["capacity_ok"])
        self.assertEqual(r["charge_ms"], 7_200_008)
        self.assertIsNone(r["decision"])
        self.row["end_ms"] -= 1
        for scope in (self.old["campaign"], self.old["phases"]["diagnose"]):
            with patch.dict(scope, room=ledger.HOLD-1,
                            original_paid=scope["limit"]-scope["qr7_hold"]-ledger.HOLD+1):
                r = ledger.account(**self.invoice(), **self.evidence(self.positive))
                row, = r["entries"]
                self.assertTrue(row["capacity_ok"])
                self.assertFalse(row["budget_ok"])
                self.assertEqual(row["room_at_booking_ms"], -1)
                self.assertEqual(row["room_after_ms"], ledger.HOLD-1-7_200_008)
                self.assertIsNone(r["decision"])

    def test_overrun_can_make_room_negative(self):
        self.row.update(billed_ms=ledger.LIMIT+1)
        pool = self.old["phases"]["diagnose"]
        pool.update(room=ledger.HOLD, original_paid=pool["limit"]-ledger.HOLD)
        r = ledger.account(**self.invoice())
        row, = r["entries"]
        self.assertEqual(row["room_at_booking_ms"], 0)
        self.assertEqual(row["room_after_ms"], -8)
        self.assertFalse(row["budget_ok"])
        self.assertIn("-0:00:00.008", render(r))

    def test_bad_ledger(self):
        for updates in (dict(study="components"), dict(study=None), dict(status="job_running"),
                        dict(closed_sha256="0"), dict(created_ms=self.old["cutoff_ms"]-1),
                        dict(billed_ms=True), dict(end_ms=1), dict(extra=0), dict(billed_ms=0),
                        dict(billed_ms=ledger.LIMIT+5001), dict(billed_ms=-1),
                        *(dict(closed_sha256=d) for d in self.old["used_sha256"])):
            with self.subTest(**updates), patch.dict(self.row, updates), self.assertRaises(ValueError):
                ledger.account(**self.invoice())
        for updates in (dict(stage_sha256="1"*64), dict(entries=[]), dict(entries=[self.row]*2),
                        dict(extra=0), dict(entries=[{}])):
            with patch.dict(self.data, updates), self.assertRaises(ValueError):
                ledger.account(**self.invoice())
        with self.assertRaises(ValueError):
            ledger.account(self.path, sha256="0"*64)
        dup = b'{"entries":[],' + canonical(self.data)[1:]
        with self.assertRaises(ValueError):
            ledger.account(self.path, sha256=self.put(self.path, dup))

    def test_bad_summary(self):
        kw = self.invoice()
        evidence = self.evidence(self.positive)
        for args in (dict(summary=self.summary), dict(summary_sha256=evidence["summary_sha256"]),
                     dict(summary=self.summary, summary_sha256="0"*64)):
            with self.assertRaises(ValueError):
                ledger.account(**kw, **args)
        bad = deepcopy(self.positive)
        bad["decision"]["teacher"] = "native"
        with self.assertRaises(ValueError):
            ledger.account(**kw, **self.evidence(bad))
        digest = self.put(self.summary, canonical(self.positive))
        with self.assertRaises(ValueError):
            ledger.account(**kw, summary=self.summary, summary_sha256=digest)
        self.row["closed_sha256"] = evidence["summary_sha256"]
        with self.assertRaises(ValueError):
            ledger.account(**self.invoice(), **self.evidence(self.positive))

    def test_wrong_terms(self):
        for updates in (dict(minutes=19), dict(world=4), dict(credit_hours=False),
                        dict(priority=3), dict(training=True)):
            spec = dict(ledger.entry.spec(), **updates)
            with patch.object(ledger.entry, "spec", return_value=spec), self.assertRaises(ValueError):
                ledger._terms()
