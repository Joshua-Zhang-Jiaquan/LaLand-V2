"""Synthetic invoices and numerical and rate traces, including the opening balance."""

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import diagnostic_account as bills
from generated_device.tests.test_verify_result import DATA, pin
from generated_device.verify_result import validate
import stable_account as stable
import sustained_protocol
from sustained_protocol.tests import test_report as generated
from unit_account import account
from unit_account.__main__ import main, render


HOUR = bills.HOUR
START = bills.BEGIN * 1000
STAGE = pin("stage")
LIMIT = HOUR // 2


def row(name, hour, wall):
    start = START + hour * HOUR
    return dict(study=name, created_ms=start, end_ms=start + wall + 5000, billed_ms=wall,
                status="job_succeeded", closed_sha256=pin(f"closure {hour}"))


def export(*rows):
    return dict(stage_sha256=STAGE, entries=list(rows))


def write(path, obj):
    data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def pool(limit, paid, held=0):
    return dict(original_paid=paid, qr7_hold=held, limit=limit, room=limit - paid - held)


def projections():
    rows = DATA + [pin(str(i)) for i in range(2, 120)]
    with patch.object(generated, "commits", return_value=rows), \
            patch.object(sustained_protocol, "commits", return_value=rows):
        raw, ref = generated.fake()
        quick = sustained_protocol.validate(raw, ref)
        for r in raw["workers"]:
            r.update(end_ns=r["start_ns"] + 3000 * 10**9, duration_ns=3000 * 10**9)
        for i, update in enumerate(raw["updates"][20:], 1):
            update.update(seconds=20.0, throughput=104857.6, elapsed_ns=(220 + 21 * i) * 10**9)
            update["workers"][-1]["seconds"] = 20.0
        slow = sustained_protocol.validate(raw, ref)
    arithmetic = dict(summary=validate(ref), receipt=pin("arithmetic"))
    failed = deepcopy(arithmetic)
    failed["receipt"] = pin("older")
    s = failed["summary"]
    for pair in list(s["comparisons"].values())[:3]:
        for node in (pair, pair["tensors"], s, s["tensors"]):
            node.update(passed=False, exact=False, max_abs=2e-5, max_fraction=2.0)
    quick["launcher_seconds"] = 2100.0
    slow["launcher_seconds"] = 3100.0
    return failed, arithmetic, quick, slow


class TestLedger(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.failed, cls.arithmetic, cls.quick, cls.slow = projections()

    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        directory = Path(ctx.enter_context(TemporaryDirectory(dir=Path(__file__).resolve().parent)))
        self.opening = dict(
            cutoff_ms=START, open_qr7_cards=32,
            phases={"diagnose": pool(500 * HOUR, 7 * HOUR)},
            campaign=pool(7500 * HOUR, 100 * HOUR, 1500 * HOUR),
        )
        ctx.enter_context(patch.object(bills, "_opening", return_value=self.opening))
        failed = directory / "failed"
        invoice = directory / "first"
        self.first = row("numerical", 0, 100_000)
        ctx.enter_context(patch.multiple(
            stable, PREVIOUS=invoice, BILL_SHA=write(invoice, export(self.first)),
            FAILURE=failed, FAILURE_SHA=write(failed, self.failed),
        ))
        self.old = [row("numerical", 1, 400_000), row("throughput", 2, HOUR)]
        self.new = row("components", 4, LIMIT)
        self.timing = dict(receipt=pin("timing"), summary=deepcopy(self.slow))
        self.files = dict(path=export(self.new), predecessor=export(*self.old),
                          arithmetic=deepcopy(self.arithmetic), timing=self.timing)
        self.directory = directory

    def args(self):
        args = {}
        for name, obj in self.files.items():
            path = self.directory / name
            args[name] = path
            args["sha256" if name == "path" else name + "_sha256"] = write(path, obj)
        return args

    def test_chain_and_cli(self):
        args = self.args()
        report = account(**args)
        self.assertEqual(report["failed_charge_ms"], 800_000)
        self.assertEqual(report["prior_charge_ms"], 8 * (400_000 + HOUR))
        self.assertEqual(report["charge_ms"], 4 * HOUR)
        self.assertEqual(report["credit_ms"], 0)
        self.assertEqual(report["synchronized_upper"], 104857.6)
        self.assertTrue(report["entries"][0]["success_in_limit"])
        for key, paid, held, limit in (("diagnose", 7, 0, 500), ("campaign", 100, 1500, 7500)):
            prior = paid * HOUR + 8 * (500_000 + HOUR)
            self.assertEqual(report[key], dict(
                prior_paid=prior, paid=prior + 4 * HOUR, limit=limit * HOUR,
                qr7_hold=held * HOUR, room=(limit - held - 4) * HOUR - prior,
            ))
        argv = [str(args.pop("path"))]
        for name, value in args.items():
            argv += ["--" + name.replace("_", "-"), str(value)]
        with redirect_stdout(StringIO()) as out:
            main(argv)
        self.assertEqual(out.getvalue(), render(report))
        for cell in ("5/5", "104,857.6", "131,558", "1500:00:00.000", "4:00:00.000"):
            self.assertIn(cell, out.getvalue())
        for item in (self.new["closed_sha256"], str(START), self.timing["receipt"]):
            self.assertNotIn(item, json.dumps(report) + out.getvalue())

    def test_charge_failures_and_violations(self):
        for status, amount in (("job_stopped", 0), ("job_failed", 1100),
                               ("job_abnormal", LIMIT), ("job_succeeded", LIMIT + 1)):
            self.new.update(status=status, billed_ms=amount)
            result = account(**self.args())
            self.assertEqual(result["charge_ms"], 8 * amount)
            self.assertFalse(result["entries"][0]["success_in_limit"])
            self.assertEqual(result["entries"][0]["overrun_ms"], max(0, amount - LIMIT))
        self.new.update(created_ms=bills.END * 1000, end_ms=bills.END * 1000 + HOUR)
        self.assertFalse(account(**self.args())["entries"][0]["capacity_ok"])

    def test_booking_and_overdraft(self):
        # The paid chain leaves only three diagnostic hours for a four-hour booking.
        self.old[-1].update(row("throughput", 2, 2 * HOUR))
        self.new.update(row("components", 5, LIMIT))
        paid = 500 * HOUR - 3 * HOUR - 8 * (500_000 + 2 * HOUR)
        self.opening["phases"]["diagnose"] = pool(500 * HOUR, paid)
        report = account(**self.args())
        self.assertFalse(report["entries"][0]["budget_ok"])
        self.assertEqual(report["diagnose"]["room"], -HOUR)
        self.new["billed_ms"] = 1
        self.assertFalse(account(**self.args())["entries"][0]["budget_ok"])

    def test_pins_and_duplicate_keys(self):
        args = self.args()
        for key in ("sha256", "predecessor_sha256", "timing_sha256", "arithmetic_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                account(**dict(args, **{key: pin("foreign")}))
        self.files["path"] = b'{"entries":[],' + json.dumps(self.files["path"]).encode()[1:]
        with self.assertRaises(ValueError):
            account(**self.args())

    def test_invoice_changes(self):
        for change in (dict(status="job_running"), dict(study="numerical"),
                       dict(created_ms=self.old[-1]["end_ms"] - 1), dict(billed_ms=True),
                       dict(billed_ms=0), dict(billed_ms=HOUR), dict(extra=True),
                       *(dict(closed_sha256=x["closed_sha256"]) for x in [self.first, *self.old])):
            self.files["path"] = export(dict(self.new, **change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                account(**self.args())
        foreign = dict(export(self.new), stage_sha256=pin("x"))
        for item in (export(), export(self.new, self.new), foreign):
            self.files["path"] = item
            with self.assertRaises(ValueError):
                account(**self.args())

    def test_predecessor_rejections(self):
        for rows in (self.old[:1], [self.old[0], dict(self.old[1], status="job_stopped")],
                     [dict(self.old[0], status="job_failed"), self.old[1]]):
            self.files["predecessor"] = export(*rows)
            with self.assertRaises(ValueError):
                account(**self.args())
        self.files["predecessor"] = export(*self.old)
        self.files["arithmetic"] = dict(self.failed, receipt=pin("new failure"))
        with self.assertRaises(ValueError):
            account(**self.args())

    def test_timing_gate(self):
        altered = deepcopy(self.slow)
        altered["rates"]["synchronized"]["ci95"][1] -= 1.
        no_match = deepcopy(self.slow)
        no_match["first_two"][0]["metrics"] = False
        no_match.update(matches_arithmetic=False, usable_for_feasibility=False)
        for summary in (self.quick, altered, no_match, dict(self.slow, credit_hours=False)):
            self.timing["summary"] = summary
            with self.assertRaises(ValueError):
                account(**self.args())
        for receipt in (self.arithmetic["receipt"], self.failed["receipt"]):
            self.timing.update(summary=self.slow, receipt=receipt)
            with self.assertRaises(ValueError):
                account(**self.args())
