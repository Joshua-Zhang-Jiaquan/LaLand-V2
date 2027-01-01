"""Invented terminal records and synthetic reader state only."""

from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import diagnostic_account as d
from diagnostic_account.__main__ import render

STAGE = b"synthetic reader evidence"
TIME = d.BEGIN * 1000 + d.HOUR


def digest(raw):
    return sha256(raw).hexdigest()


def base(paid=50):
    def phase(limit, original, qr7=0):
        return dict(
            limit=limit * d.HOUR, original_paid=original * d.HOUR,
            original_hold=0, qr7_paid=0, qr7_hold=qr7 * d.HOUR,
            room=(limit - original - qr7) * d.HOUR,
        )

    phases = dict(diagnose=phase(500, paid), transfer=phase(1600, 0, 1530), other=phase(5400, 900))
    return dict(
        phases=phases,
        campaign={k: sum(x[k] for x in phases.values()) for k in phases["diagnose"]},
        original_cards=32, reader_cutoffs=["11"] * 4, reader_holds=0,
        open_qr7_cards=32, cutoff_ms=TIME - 1,
    )


def entry(study="numerical", bill=90_001, start=TIME, **changes):
    row = dict(
        study=study, status="job_succeeded", created_ms=start, end_ms=start + bill + 7_000,
        billed_ms=bill, closed_sha256=digest(study.encode()),
    )
    return dict(row, **changes)


def export(*entries):
    return dict(stage_sha256=digest(STAGE), entries=list(entries))


def replay(obj, *, state=None, pin=None, after=STAGE):
    raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
    paths = {Path("fixture"): iter([raw]), d.STAGE: iter([STAGE, after])}
    with (
        patch.object(d, "_current", return_value=state or base()),
        patch.object(Path, "is_file", return_value=True),
        patch.object(Path, "is_symlink", return_value=False),
        patch.object(Path, "read_bytes", lambda p: next(paths[p])),
    ):
        return d.account("fixture", sha256=pin or digest(raw))


class Account(unittest.TestCase):
    def test_cumulative(self):
        first = entry(bill=30 * 60000)
        second = entry("throughput", 120 * 60000, first["end_ms"])
        one = replay(export(first))
        both = replay(export(first, second))
        self.assertEqual(one["charge_ms"], 4 * d.HOUR)
        self.assertEqual(both["charge_ms"], 20 * d.HOUR)
        self.assertEqual(both["credit_ms"], 0)
        self.assertEqual(both["diagnose"]["paid"], 70 * d.HOUR)
        self.assertEqual(both["campaign"]["paid"], 970 * d.HOUR)
        self.assertEqual(both["campaign"]["qr7_hold"], 1530 * d.HOUR)
        self.assertEqual(both["campaign"]["room"], 5000 * d.HOUR)
        self.assertIn("5000:00:00.000", render(both))

    def test_unsuccessful_and_over_limit(self):
        for status in ("job_stopped", "job_abnormal", "job_failed"):
            report = replay(export(entry(status=status)))
            self.assertEqual(report["charge_ms"], 720008)
            self.assertIn(status, render(report))
            self.assertEqual(replay(export(entry(status=status, bill=0)))["charge_ms"], 0)
        failed = entry("throughput", 7200001, TIME + d.HOUR, status="job_failed")
        r = replay(export(entry(), failed))
        self.assertEqual(r["entries"][1]["overrun_ms"], 1)
        self.assertEqual(r["charge_ms"], 8 * (90001 + 7200001))
        self.assertFalse(r["entries"][1]["success_in_limit"])

    def test_capacity_and_budget_visible(self):
        r = replay(export(entry(start=d.END * 1000 - 1, bill=900001)), state=base(499))
        self.assertEqual(r["diagnose"]["room"], -d.HOUR - 8)
        self.assertEqual(r["charge_ms"], 8 * 900001)
        self.assertIn("-1:00:00.008", render(r))
        self.assertEqual(render(r).count("**outside**"), 2)
        # A small actual bill does not repair a reservation that would not have fit.
        small = replay(export(entry()), state=base(499))
        self.assertGreater(small["diagnose"]["room"], 0)
        self.assertFalse(small["entries"][0]["budget_ok"])

    def test_malformed_records(self):
        second = entry("throughput", start=TIME + d.HOUR)
        cases = [
            export(), export(second), export(entry(), second, second), export(entry(), entry()),
            export(entry(status="job_failed"), second), export(entry(bill=1800001), second),
            export(entry(), entry("throughput")),
            export(entry(), dict(second, closed_sha256=entry()["closed_sha256"])),
            export(entry(status="job_running")), export(entry(closed_sha256="bad")),
            export(entry(bill=0)), export(entry(bill=-1)), export(entry(billed_ms=1.0)),
            export(entry(billed_ms=True)), export(entry(created_ms=0)),
            export(entry(end_ms=TIME + 1)), export(entry(extra=1)),
            dict(export(entry()), extra="unexpected"), dict(export(entry()), stage_sha256="0" * 64),
            b'{"entries":[],"entries":[]}',
        ]
        for i, case in enumerate(cases):
            with self.subTest(i=i), self.assertRaises(ValueError):
                replay(case)

    def test_anchor_and_external_pin(self):
        for changes in (
            dict(reader_holds=8), dict(reader_cutoffs=["11"] * 3 + ["10+"]),
            dict(open_qr7_cards=24),
        ):
            with self.assertRaises(ValueError):
                replay(export(entry()), state=dict(base(), **changes))
        with self.assertRaises(ValueError):
            replay(export(entry()), pin="1" * 64)
        with self.assertRaises(ValueError):
            replay(export(entry()), after=b"updated stage")
