"""Public opening arithmetic, synthetic terminal entries and synthetic comparisons."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from generated_device.tests.test_verify_result import fixture
from generated_device.verify_result import validate
import stable_account as ledger
from stable_account.__main__ import render

HOUR = 3_600_000
STAGE = "854900121854c3fde39c515218acce759c636e9cd27934110de70784b537cbb8"
HISTORY = json.loads(ledger.PREVIOUS.read_bytes())["entries"][0]
START = HISTORY["end_ms"] + 1000


def row(study="numerical", bill=100_001, **changes):
    created = START + (HOUR if study == "throughput" else 0)
    data = dict(study=study, created_ms=created, end_ms=created + bill + 8000,
                status="job_succeeded", billed_ms=bill,
                closed_sha256=sha256(study.encode()).hexdigest())
    return dict(data, **changes)


def numerical(fraction=0.0):
    summary = validate(fixture())
    if fraction:
        attrs = dict(passed=fraction <= 1, exact=False, max_abs=fraction*1e-5,
                     max_fraction=fraction)
        pair = summary["comparisons"]["c1_vs_n1"]
        for node in (pair["tensors"], pair, summary["tensors"], summary):
            node.update(attrs)
    return dict(summary=summary, receipt="a"*64)


def replay(*entries, stage=STAGE, arithmetic=None, raw=None, **changes):
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
        def save(name, value):
            data = value if isinstance(value, bytes) else json.dumps(value).encode()
            path = Path(folder) / name
            path.write_bytes(data)
            return path, sha256(data).hexdigest()

        path, pin = save("bill", raw or dict(entries=entries, stage_sha256=stage))
        args = dict(path=path, sha256=pin)
        if arithmetic is not None:
            args["arithmetic"], args["arithmetic_sha256"] = save("projection", arithmetic)
        return ledger.account(**dict(args, **changes))


class TestAccount(TestCase):
    def test_prior_charge_and_limits(self):
        first, second = row(bill=HOUR//2), row("throughput", 2*HOUR)
        one = replay(first)
        report = replay(first, second, arithmetic=numerical(0.75))
        self.assertEqual(one["prior_charge_ms"], 8 * 397000)
        self.assertEqual(one["prior_passed_checks"], 2)
        self.assertIsNone(one["passed_checks"])
        self.assertIn("unverified", render(one))
        self.assertEqual(one["charge_ms"], 4*HOUR)
        self.assertEqual(report["passed_checks"], 5)
        self.assertEqual(report["charge_ms"], 20*HOUR)
        self.assertEqual(report["credit_ms"], 0)
        self.assertEqual(report["qr7_cards"], 32)
        for key, paid, hold, limit in (
            ("diagnose", 164448000, 0, 500*HOUR),
            ("campaign", 4290408000, 5510400000, 7500*HOUR),
        ):
            self.assertEqual(one[key]["prior_paid"], paid)
            self.assertEqual(report[key], dict(prior_paid=paid, paid=paid+20*HOUR, qr7_hold=hold,
                                              limit=limit, room=limit-hold-paid-20*HOUR))
        text = render(report)
        for value in ("0:52:56.000", "45:40:48.000", "1191:46:48.000", "1530:40:00.000", "5/5"):
            self.assertIn(value, text)
        for private in (first["closed_sha256"], second["closed_sha256"], "a"*64, str(START)):
            self.assertNotIn(private, json.dumps(report))

    def test_scientific_failure_preserves_scheduler_success(self):
        negative = numerical(1.01)
        report = replay(row(), arithmetic=negative)
        self.assertEqual(report["passed_checks"], 4)
        self.assertEqual(report["charge_ms"], 800008)
        self.assertIn("4/5", render(report))
        self.assertIn("job_succeeded", render(report))
        for evidence in (None, negative):
            with self.assertRaisesRegex(ValueError, "five verified"):
                replay(row(), row("throughput"), arithmetic=evidence)

    def test_unsuccessful_overlong_and_outside_capacity(self):
        for status in ("job_failed", "job_abnormal", "job_stopped"):
            self.assertEqual(replay(row(bill=0, status=status))["charge_ms"], 0)
            self.assertEqual(replay(row(status=status))["charge_ms"], 800008)
            with self.assertRaises(ValueError):
                replay(row(status=status), row("throughput"), arithmetic=numerical())
        second = row("throughput", 2*HOUR+1, status="job_abnormal",
                     end_ms=ledger.prior.END*1000+1)
        report = replay(row(), second, arithmetic=numerical())
        self.assertEqual(report["charge_ms"], 8*(100001+2*HOUR+1))
        self.assertEqual(report["entries"][1]["overrun_ms"], 1)
        self.assertFalse(report["entries"][1]["capacity_ok"])
        self.assertIn("**outside**", render(report))
        over = replay(row(bill=HOUR//2+1))
        self.assertEqual(over["charge_ms"], 4*HOUR+8)
        self.assertFalse(over["entries"][0]["success_in_limit"])

    def test_reservation_accounts_for_failed_study(self):
        initial = ledger._opening()
        account = initial[0]["diagnose"]
        account.update(room=4*HOUR-1, paid=496*HOUR+1)
        with patch.object(ledger, "_opening", return_value=initial):
            report = replay(row())
            self.assertFalse(report["entries"][0]["budget_ok"])
            self.assertGreater(report["diagnose"]["room"], 0)
            self.assertEqual(replay(row(bill=HOUR//2))["diagnose"]["room"], -1)
            with self.assertRaisesRegex(ValueError, "booking outside"):
                replay(row(), row("throughput"), arithmetic=numerical())

    def test_closure_history_and_pins(self):
        first, second = row(), row("throughput")
        for entries in ((), (second,), (first, second, second), (first, first),
                        (row(created_ms=HISTORY["end_ms"]-1),),
                        (row(closed_sha256=HISTORY["closed_sha256"]),),
                        (first, dict(second, closed_sha256=HISTORY["closed_sha256"])),
                        (first, dict(second, closed_sha256=first["closed_sha256"])),
                        (first, dict(second, created_ms=first["end_ms"]-1)),
                        (row(status="job_running"),), (row(billed_ms=True),),
                        (row(bill=0),), (row(bill=-1),), (row(extra="private"),)):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                replay(*entries, arithmetic=numerical())
        for kwargs in (dict(stage="0"*64), dict(sha256="1"*64),
                       dict(arithmetic_sha256="2"*64),
                       dict(arithmetic=numerical(), arithmetic_sha256=None),
                       dict(arithmetic=numerical(), arithmetic_sha256="2"*64),
                       dict(raw=b'{"entries":[],"entries":[]}')):
            with self.assertRaises(ValueError):
                replay(first, **kwargs)

    def test_reject_reused_or_inconsistent_summary(self):
        old = json.loads(ledger.FAILURE.read_bytes())
        with self.assertRaises(ValueError):
            replay(row(), arithmetic=old)
        bad = numerical(1.1)
        bad["summary"]["passed"] = True
        cases = [bad, dict(numerical(), receipt="not a digest"), dict(numerical(), extra=False)]
        for trail, value in (
            (("updates", "n1", "extra"), 42), (("seed",), 42.0), (("world",), 4),
            (("updates", "n1", "peaks", "board_ok"), False),
            (("updates", "c1", "metrics", "grad"), float("inf")),
            (("comparisons", "c1_vs_n1", "tensors", "passed"), 1),
        ):
            item = numerical()
            target = item["summary"]
            for key in trail[:-1]:
                target = target[key]
            target[trail[-1]] = value
            cases.append(item)
        impossible = numerical(0.25)
        summary = impossible["summary"]
        pair = summary["comparisons"]["c1_vs_n1"]
        for node in (pair["tensors"], pair, summary["tensors"], summary):
            node["max_abs"] = 0.0
        cases.append(impossible)
        missing = numerical()
        del missing["summary"]["comparisons"]["cr_vs_c2"]
        cases.append(missing)
        for name in ("data", "lr"):
            item = numerical()
            for update in item["summary"]["updates"].values():
                if name == "data":
                    update[name] = "0"*64
                else:
                    update["metrics"][name] = 1.0
            cases.append(item)
        for i, item in enumerate(cases):
            with self.subTest(i=i), self.assertRaises(ValueError):
                replay(row(), arithmetic=item)
