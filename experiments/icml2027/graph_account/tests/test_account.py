"""Replay the pinned public opening, then exercise invented graph bills and summaries."""

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from diagnostic_account import END, HOUR
from generated_device.tests.test_verify_result import fixture, pin
from generated_device.verify_result import validate
import graph_account as ledger
from graph_account.__main__ import main, render


def row(study, start, billed=100_001, **changes):
    return dict(dict(
        study=study, created_ms=start, end_ms=start + billed + 10,
        billed_ms=billed, closed_sha256=pin(study), status="job_succeeded",
    ), **changes)


def write(path, obj):
    data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


class TestAccount(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paid, cls.cutoff, _, cls.used = ledger._opening()

    def setUp(self):
        tmp = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.old = deepcopy(self.paid)
        self.reference = dict(receipt=pin("synthetic reference"), summary=validate(fixture()))
        self.num = dict(deepcopy(self.reference), receipt=pin("synthetic graph"))
        self.first = row("numerical", self.cutoff)
        self.second = row("throughput", self.cutoff + HOUR)
        patched = patch.object(ledger, "_opening", return_value=(
            self.old, self.cutoff, self.reference, self.used | {self.reference["receipt"]},
        ))
        patched.start()
        self.addCleanup(patched.stop)

    def args(self, *entries, stage=None, numerical=None, raw=None):
        data = dict(stage_sha256=stage or self.paid["stage_sha256"], entries=entries)
        path = self.folder / "bill"
        args = dict(path=path, sha256=write(path, data if raw is None else raw))
        if numerical is not None:
            projection = self.folder / "numerical"
            args.update(arithmetic=projection, arithmetic_sha256=write(projection, numerical))
        return args

    def replay(self, *args, **kwargs):
        return ledger.account(**self.args(*args, **kwargs))

    def test_reservation_release_and_cli(self):
        args = self.args(self.first, self.second, numerical=self.num)
        report = ledger.account(**args)
        charge = 8 * 100_001
        self.assertEqual(report["charge_ms"], 2 * charge)
        self.assertEqual(report["credit_ms"], 0)
        self.assertEqual(report["exact_checks"], 5)
        self.assertTrue(report["prior_observations_match"])
        for name, paid, hold, limit in (
            ("diagnose", 195672000, 0, 500 * HOUR),
            ("campaign", 4321632000, 5510400000, 7500 * HOUR),
        ):
            self.assertEqual(report[name], dict(
                prior_paid=paid, qr7_hold=hold, paid=paid + 2 * charge,
                limit=limit, room=limit - hold - paid - 2 * charge,
            ))
        a, b = report["entries"]
        self.assertEqual(a["room_at_booking_ms"], 1604328000 - 4 * HOUR)
        self.assertEqual(b["room_at_booking_ms"], 1604328000 - charge - 16 * HOUR)
        self.assertEqual(b["room_after_ms"], report["diagnose"]["room"])
        with redirect_stdout(StringIO()) as out:
            main([str(args["path"]), "--sha256", args["sha256"],
                  "--arithmetic", str(args["arithmetic"]), "--arithmetic-sha256",
                  args["arithmetic_sha256"]])
        self.assertEqual(out.getvalue(), render(report))
        self.assertIn("1530:40:00.000", out.getvalue())
        for item in (self.num["receipt"], self.first["closed_sha256"], str(self.cutoff)):
            self.assertNotIn(item, json.dumps(report) + out.getvalue())

    def test_aborts_overruns_and_capacity(self):
        for status, billed in (("job_stopped", 0), ("job_abnormal", HOUR), ("job_failed", 13)):
            first = row("numerical", self.cutoff, billed, status=status)
            single = self.replay(first)
            self.assertIsNone(single["passed_checks"])
            self.assertEqual(single["charge_ms"], billed * 8)
            self.assertFalse(single["entries"][0]["success_in_limit"])
            with self.assertRaises(ValueError):
                self.replay(first, self.second, numerical=self.num)
        late = row("throughput", self.cutoff + HOUR, 2 * HOUR + 1, status="job_failed",
                   end_ms=END * 1000 + 1)
        both = self.replay(self.first, late, numerical=self.num)
        self.assertEqual(both["charge_ms"], 8 * (100_001 + 2 * HOUR + 1))
        self.assertFalse(both["entries"][1]["capacity_ok"])
        self.assertEqual(both["entries"][1]["overrun_ms"], 1)

    def test_headroom_uses_tighter_scope(self):
        for name in ("diagnose", "campaign"):
            record = self.old[name]
            amount = record["limit"] - record["qr7_hold"] - 4 * HOUR + 1
            record.update(room=4 * HOUR - 1, paid=amount)
            report = self.replay(self.first)
            self.assertFalse(report["entries"][0]["budget_ok"])
            self.assertEqual(report["entries"][0]["room_at_booking_ms"], -1)
            self.assertGreater(report["entries"][0]["room_after_ms"], 0)
            full = self.replay(row("numerical", self.cutoff, HOUR // 2))
            self.assertEqual(full[name]["room"], -1)
            with self.assertRaises(ValueError):
                self.replay(self.first, self.second, numerical=self.num)
            record.update(self.paid[name])

    def test_inexact_or_changed_arithmetic_holds_rate_only(self):
        for frac in (0.5, 2.0):
            num = deepcopy(self.num)
            s = num["summary"]
            pair = s["comparisons"]["c1_vs_n1"]
            for node in (s, pair, s["tensors"], pair["tensors"]):
                node.update(exact=False, passed=frac <= 1, max_abs=frac * 1e-5, max_fraction=frac)
            one = self.replay(self.first, numerical=num)
            self.assertEqual(one["exact_checks"], 4)
            self.assertEqual(one["passed_checks"], 5 if frac <= 1 else 4)
            with self.assertRaises(ValueError):
                self.replay(self.first, self.second, numerical=num)
        for update in self.num["summary"]["updates"].values():
            update["metrics"]["grad"] += 0.25
        single = self.replay(self.first, numerical=self.num)
        self.assertEqual(single["exact_checks"], 5)
        self.assertFalse(single["prior_observations_match"])
        with self.assertRaises(ValueError):
            self.replay(self.first, self.second, numerical=self.num)

    def test_required_evidence_and_closure_order(self):
        with self.assertRaisesRegex(ValueError, "timing requires"):
            self.replay(self.first, self.second)
        with self.assertRaisesRegex(ValueError, "different reader"):
            self.replay(self.first, stage=pin("other"))
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            self.replay(raw=b'{"entries":[],"entries":[]}')
        for entries in ((), (self.second,), (self.first, self.second, self.second),
                        (dict(self.first, created_ms=self.cutoff - 1),),
                        (dict(self.first, status="job_running"),),
                        (dict(self.first, billed_ms=True),),
                        (self.first, dict(self.second, created_ms=self.first["end_ms"] - 1)),
                        (self.first, dict(self.second, closed_sha256=self.first["closed_sha256"]))):
            with self.assertRaises(ValueError):
                self.replay(*entries, numerical=self.num)
        for old in self.used:
            with self.assertRaises(ValueError):
                self.replay(dict(self.first, closed_sha256=old))
            with self.assertRaises(ValueError):
                self.replay(self.first, numerical=dict(self.num, receipt=old))
        args = self.args(self.first, numerical=self.num)
        for bad in (dict(sha256=pin("wrong")), dict(arithmetic_sha256=pin("wrong")),
                    dict(arithmetic_sha256=None)):
            with self.assertRaises(ValueError):
                ledger.account(**dict(args, **bad))
