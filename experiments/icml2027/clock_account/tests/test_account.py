"""Synthetic bills and null timing comparisons. No new hardware evidence."""

from contextlib import redirect_stdout
from copy import deepcopy
import gc
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import clock_account as ledger
from clock_account.__main__ import main, render
from clock_device import entry
from combined_effect import reference
from diagnostic_account import END, HOUR, require
from graph_effect.project import _hash
from reuse_account import STAGE


def bill(name, start, ms, label):
    return dict(study=name, status="job_succeeded", billed_ms=ms,
                created_ms=start, end_ms=start + ms + 100, closed_sha256=_hash(label))


def write(path, item):
    raw = entry.canonical(item) + b"\n"
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def verify(proof, before, after, old_time, new_time):
    """Small stand-in for the separately developed trajectory verifier."""
    require(before["exact"] and proof["summary"] == _hash(after), "changed summary")
    require((old_time is None) == (new_time is None) == (proof["timer"] is None), "missing clock")
    if new_time is not None:
        require(proof["timer"] == _hash(new_time), "changed timing")
        if proof["complete"] and proof["agreement"]:
            return {"matched": True}
    return None


class Ledger(unittest.TestCase):
    original = staticmethod(ledger._opening)

    @classmethod
    def setUpClass(cls):
        folder = cls.enterClassContext(TemporaryDirectory(dir=Path(__file__).resolve().parent))
        cls.folder = Path(folder)
        # Replicate the prior public template with distinct invented receipts.
        cls.refs = reference(True)
        for k, item in cls.refs.items():
            item["receipt"] = _hash("prior " + k)
        start = 1798822643001
        first = bill("numerical", start, 1000000, "a")
        second = bill("throughput", first["end_ms"], 3000000, "b")
        cls.prior = cls.folder / "prior.json"
        cls.prior_pin = write(cls.prior, dict(stage_sha256=STAGE, entries=[first, second]))
        rate = _hash("old timer")
        unit = dict(entry.UNIT, closure=second["closed_sha256"],
                    receipt=cls.refs["timing"]["receipt"], report=rate)
        cls.enterClassContext(patch.multiple(entry, UNIT=unit, PRIOR_TIMING=rate,
                                           COMBINED_MS=1000000, COMBINED_RATE_MS=3000000))
        cls.enterClassContext(patch.object(ledger, "COMBINED", cls.folder))
        proof = dict(effect={"fixture": True}, reports=dict(
            combined=entry.PRIOR_STRICT, combined_timing=rate))
        cls.pins = {name: write(cls.folder / (name + ".json"), item)
                    for name, item in dict(cls.refs, matches=proof).items()}
        stub = SimpleNamespace(verify=verify, matched=lambda p, s: p["agreement"] and s["exact"])
        cls.enterClassContext(patch.object(
            ledger, "_protocol", return_value=(cls.pins, lambda timed: cls.refs, stub)))
        gc.collect()
        # Exercise the complete predecessor invoice and envelope chain once.
        cls.base = ledger._opening(cls.prior, cls.prior_pin)

    def setUp(self):
        self.first = bill("numerical", self.base[0]["cutoff_ms"], 700000, "c")
        self.last = bill("throughput", self.first["end_ms"], 2500000, "d")
        self.new = deepcopy(self.refs)
        for k, item in self.new.items():
            item["receipt"] = _hash("new " + k)
        self.proof = dict(combined=entry.PRIOR_STRICT, clock=_hash("new raw"))
        self.stub = self.enterContext(patch.object(ledger, "_opening", return_value=self.base))

    def files(self, n=1, *, arithmetic=True, matched=True, timing=False, **edits):
        data = dict(stage_sha256=STAGE, entries=[self.first, self.last][:n])
        p = self.folder / "invoice"
        args = dict(path=p, sha256=write(p, data), prior=self.prior, prior_sha256=self.prior_pin)
        items = {}
        if arithmetic:
            items["arithmetic"] = self.new["arithmetic"]
            if matched:
                m = dict(reports=self.proof.copy(), summary=_hash(self.new["arithmetic"]["summary"]),
                         timer=None, agreement=True, complete=True)
                if timing:
                    items["timing"] = self.new["timing"]
                    m["timer"] = _hash(self.new["timing"]["summary"])
                    m["reports"].update(combined_timing=entry.PRIOR_TIMING,
                                        clock_timing=_hash("new raw timing"))
                items["matches"] = dict(m, **edits)
        for key, value in items.items():
            args[key] = self.folder / key
            args[key + "_sha256"] = write(args[key], value)
        return args

    def test_frozen_prerequisites(self):
        old = self.base[0]
        self.assertEqual(old["diagnostic_chain_ms"], 54_448_000 + 8 * 4000000)
        self.assertEqual(old["campaign"]["qr7_hold"], 5_510_400_000)
        with patch.object(entry, "PRIOR_TIMING", None), self.assertRaises(ValueError):
            ledger._terms()
        with patch.object(entry, "PREVIOUS", (_hash("foreign"), entry.PREVIOUS[1])):
            with self.assertRaises(ValueError):
                ledger._terms()
        with patch.object(entry, "spec", return_value=dict(entry.spec(), priority=5)):
            with self.assertRaises(ValueError):
                ledger._terms()
        real = self.__class__.original
        with patch.object(ledger.previous, "paid_base", return_value=deepcopy(old)):
            with patch.dict(entry.UNIT, closure=_hash("foreign")), self.assertRaises(ValueError):
                real(self.prior, self.prior_pin)
            with patch.object(entry, "COMBINED_MS", 1000010), self.assertRaises(ValueError):
                real(self.prior, self.prior_pin)
            with patch.dict(self.pins, matches=None), self.assertRaises(ValueError):
                real(self.prior, self.prior_pin)

    def test_complete_and_balances(self):
        kw = self.files(2, timing=True)
        report = ledger.account(**kw)
        self.assertTrue(report["public_arithmetic_ok"] and report["public_timing_ok"])
        self.assertFalse(report["release_verified"] or report["authorized"])
        self.assertEqual(report["credit_ms"], 0)
        self.assertEqual(report["diagnostic_chain_ms"], 54_448_000 + 8 * 7200000)
        self.assertEqual(report["campaign"]["qr7_hold"], 5_510_400_000)
        self.assertEqual(report["campaign"]["room"], 17_147_920_000 - 8 * 7200000)
        x, y = report["entries"]
        self.assertEqual(x["room_at_booking_ms"], report["diagnose"]["room"] + 8 * 3200000 - 4 * HOUR)
        self.assertEqual(y["room_at_booking_ms"], x["room_after_ms"] - 16 * HOUR)
        self.assertEqual(y["room_after_ms"], report["diagnose"]["room"])
        b = report["bookings"]
        self.assertEqual(b["Clock"], b["Combined"])
        self.assertEqual(b["Clock"]["Historical"], {"3": 143277, "4": 223718})
        self.assertEqual(b["Clock"]["Illustrative"], {"3": 184311, "4": 316403})
        paid = ledger.paid_base(**kw)
        self.assertEqual(paid["cutoff_ms"], self.last["end_ms"])
        self.assertIn(_hash("new raw timing"), paid["used_sha256"])
        self.assertEqual(paid["diagnostic_chain_ms"], report["diagnostic_chain_ms"])

    def test_charges_without_full_evidence(self):
        for status, ms in (("job_stopped", 0), ("job_abnormal", 17),
                           ("job_failed", 400000), ("job_succeeded", 1800001)):
            with patch.dict(self.first, status=status, billed_ms=ms,
                            end_ms=self.first["created_ms"] + 1800001):
                r = ledger.account(**self.files(arithmetic=False))
                self.assertFalse(r["public_arithmetic_ok"] or r["public_timing_ok"])
                self.assertEqual(r["charge_ms"], ms * 8)
                self.assertEqual(r["entries"][0]["overrun_ms"], max(0, ms - 1800000))
        self.assertFalse(ledger.account(**self.files(matched=False))["public_arithmetic_ok"])
        self.assertFalse(ledger.account(**self.files(agreement=False))["public_arithmetic_ok"])
        self.assertTrue(ledger.account(**self.files())["public_arithmetic_ok"])
        for options in (dict(arithmetic=False), dict(agreement=False), dict(matched=False)):
            with self.assertRaises(ValueError):
                ledger.account(**self.files(2, **options))
        with patch.dict(self.last, status="job_failed", end_ms=END * 1000 + 1):
            report = ledger.account(**self.files(2))
            self.assertFalse(report["public_timing_ok"] or report["entries"][1]["capacity_ok"])
            self.assertEqual(report["charge_ms"], 3200000 * 8)
            self.assertIsNone(report["bookings"])

    def test_missing_tampered_and_repeated(self):
        for key in ("sha256", "matches_sha256", "arithmetic_sha256", "timing_sha256"):
            with self.assertRaises(ValueError):
                ledger.account(**dict(self.files(2, timing=True), **{key: _hash("other")}))
        for key in ("arithmetic", "matches"):
            with self.assertRaises(ValueError):
                ledger.account(**dict(self.files(), **{key: None}))
        for change in (dict(created_ms=self.first["created_ms"] - 1), dict(billed_ms=True),
                       dict(closed_sha256=entry.UNIT["ticket"]), dict(closed_sha256=entry.PRIOR_TIMING)):
            with patch.dict(self.first, **change), self.assertRaises(ValueError):
                ledger.account(**self.files())
        with patch.dict(self.last, created_ms=self.first["end_ms"] - 1), self.assertRaises(ValueError):
            ledger.account(**self.files(2))
        with patch.dict(self.proof, clock=self.first["closed_sha256"]), self.assertRaises(ValueError):
            ledger.account(**self.files())
        with patch.dict(self.new["arithmetic"], receipt=entry.UNIT["receipt"]):
            with self.assertRaises(ValueError):
                ledger.account(**self.files())

    def test_nonqualifying_rate(self):
        kw = self.files(2, timing=True, complete=False)
        report = ledger.account(**kw)
        self.assertFalse(report["public_timing_ok"])
        self.assertIsNone(report["bookings"])
        with self.assertRaises(ValueError):
            ledger.paid_base(**kw)
        self.last["status"] = "job_failed"
        self.assertFalse(ledger.account(**self.files(2, timing=True))["public_timing_ok"])
        self.last["billed_ms"] = 1
        with self.assertRaises(ValueError):
            ledger.account(**self.files(2, timing=True))

    def test_inexact_arithmetic(self):
        s = self.new["arithmetic"]["summary"]
        pair = s["comparisons"]["c1_vs_n1"]
        for item in (s, s["tensors"], pair, pair["tensors"]):
            item.update(passed=False, exact=False, max_fraction=2.0, max_abs=2e-5)
        r = ledger.account(**self.files(agreement=False))
        self.assertEqual(r["exact_checks"], 4)
        self.assertFalse(r["public_arithmetic_ok"])
        self.assertEqual(r["charge_ms"], 8 * self.first["billed_ms"])
        with self.assertRaises(ValueError):
            ledger.account(**self.files(2))

    def test_unfilled_input_and_invalid_costs(self):
        with patch.dict(entry.UNIT, receipt=None), self.assertRaises(ValueError):
            self.original(self.prior, self.prior_pin)
        with self.assertRaises(ValueError):
            self.original(self.prior, _hash("wrong prior"))
        kw = self.files()
        redirect = self.folder / "redirect"
        redirect.symlink_to(kw["matches"])
        with self.assertRaises(ValueError):
            ledger.account(**dict(kw, matches=redirect))
        for scope in (self.base[0]["campaign"], self.base[0]["phases"]["diagnose"]):
            with patch.dict(scope, room=4 * HOUR - 1,
                            original_paid=scope["limit"] - scope["qr7_hold"] - 4 * HOUR + 1):
                report = ledger.account(**self.files())
                self.assertFalse(report["public_arithmetic_ok"])
                self.assertEqual(report["entries"][0]["room_at_booking_ms"], -1)
                with self.assertRaises(ValueError):
                    ledger.account(**self.files(2))

    def test_cli(self):
        kw = self.files()
        args = [str(kw.pop("path"))]
        for k, v in kw.items():
            args.extend(["--" + k.replace("_", "-"), str(v)])
        out = StringIO()
        with redirect_stdout(out):
            main(args)
        report = ledger.account(**self.files())
        self.assertEqual(out.getvalue(), render(report))
        text = out.getvalue() + str(report)
        self.assertIn("1530:40:00.000", text)
        for thing in (self.first["closed_sha256"], str(self.first["created_ms"]),
                      str(self.folder), self.new["arithmetic"]["receipt"]):
            self.assertNotIn(thing, text)
