"""Pinned public aggregate and invented terminal receipts only."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

import qr7_account as q
from qr7_account.__main__ import duration, render


def close(slot, end="2027-01-01T02:28:21Z"):
    start = q.utc("2027-01-01T01:28:21Z") + [0, 1000, 3000, 2000][slot - 1]
    finish = q.utc(end)
    return dict(
        slot=slot,
        evidence=q.digest(["synthetic", slot]),
        status="job_stopped",
        start_ms=start,
        finish_ms=finish,
        billed_ms=finish - start,
    )


def export(*rows):
    return dict(anchor=q.ANCHOR, observed_utc="2027-01-03T01:20:00Z", closed=list(rows))


def replay(records):
    return q.snapshot(records, pin=q.digest(records))


class Account(TestCase):
    def test_published_snapshot(self):
        result = q.snapshot()
        self.assertEqual(result["original_cards"], 32)
        self.assertEqual(result["open_qr7_cards"], 32)
        self.assertEqual(result["latest_full_start_ms"], q.utc("2027-01-01T01:26:00Z"))
        self.assertEqual(result["phases"]["diagnose"]["original_paid"], 161272000)
        self.assertEqual(result["campaign"]["qr7_paid"], 0)
        self.assertEqual(duration(result["campaign"]["room"]), "4,913:29:52")
        self.assertEqual(duration(result["campaign"]["original_hold"]), "152:16:00")
        self.assertEqual(duration(result["phases"]["transfer"]["room"]), "69:20:00")
        self.assertEqual(
            duration(result["phases"]["transfer"]["qr7_hold"]), "1,530:40:00"
        )
        text = StringIO()
        with redirect_stdout(text):
            render()
        self.assertEqual(text.getvalue(), (q.HERE / "TABLES.md").read_text())

    def test_replacement_and_unresolved_holds(self):
        old = q.snapshot()["campaign"]
        result = replay(export(close(1)))
        now = result["campaign"]
        self.assertEqual(result["open_qr7_cards"], 24)
        self.assertEqual(result["unresolved_at_expiry"], 3)
        self.assertEqual(now["qr7_paid"], 8 * q.HOUR)
        self.assertEqual(now["qr7_hold"] * 4, old["qr7_hold"] * 3)
        self.assertEqual(now["room"] - old["room"], 8 * (2870 - 60) * 60000)
        self.assertEqual(now["original_paid"], old["original_paid"])
        all_closed = [close(i) for i in range(1, 5)]
        all_closed[1]["status"] = "job_failed"
        final = replay(export(*all_closed))
        self.assertEqual(final["open_qr7_cards"], 0)
        self.assertEqual(
            final["campaign"]["qr7_paid"], 8 * sum(r["billed_ms"] for r in all_closed)
        )
        self.assertEqual(final["campaign"]["qr7_hold"], 0)

    def test_coverage_boundary_is_distinct_from_billing(self):
        edge = close(1, "2027-01-03T01:16:00Z")
        self.assertEqual(replay(export(edge))["late"], 0)
        edge["finish_ms"] += 1
        edge["billed_ms"] += 1
        result = replay(export(edge))
        self.assertEqual(result["late"], 1)
        self.assertEqual(result["campaign"]["qr7_paid"], edge["billed_ms"] * 8)

    def test_reject_bad_export(self):
        item = close(1)
        valid = export(item)
        with self.assertRaises(ValueError):
            q.snapshot(valid)
        with self.assertRaises(ValueError):
            q.snapshot(valid, pin="0" * 64)
        for row in [
            dict(item, slot=True),
            dict(item, slot=5),
            dict(item, status="running"),
            dict(item, billed_ms=0),
            dict(item, extra=True),
            dict(item, evidence="changed"),
            dict(item, start_ms=0),
            close(1, "2027-01-03T01:18:22Z"),
        ]:
            with self.subTest(keys=list(row)), self.assertRaises(ValueError):
                replay(export(row))
        for x in [
            export(item, item),
            export(item, dict(close(2), evidence=item["evidence"])),
            dict(valid, anchor=q.digest("wrong")),
            dict(valid, observed_utc="2027-01-01T01:31:00Z"),
        ]:
            with self.assertRaises(ValueError):
                replay(x)

    def test_diagnostic_once_and_no_imported_transfer_holds(self):
        base = q.stage.calculate(q.read(q.stage.ROOT / "stage_account/evidence.json"))
        for i, k in [(1, "diagnose"), (1, "transfer"), (2, "transfer")]:
            damaged = deepcopy(base)
            damaged[i][k] += 1
            with (
                patch.object(q.stage, "calculate", return_value=damaged),
                self.assertRaises(ValueError),
            ):
                q.snapshot()

    def test_historical_and_current(self):
        base = q.snapshot()
        new = q.current()
        self.assertEqual(new["original_cards"], 32)
        self.assertLessEqual(new["reader_holds"], 32)
        self.assertEqual(new["phases"]["transfer"], base["phases"]["transfer"])
        self.assertEqual(new["campaign"]["limit"], 7500 * q.HOUR)
        self.assertEqual(new["campaign"]["qr7_hold"], 1530 * q.HOUR + 40 * 60000)
        terminal = export(close(1))
        revised = q.current(terminal, pin=q.digest(terminal))
        self.assertEqual(
            revised["campaign"]["room"] - new["campaign"]["room"], 8 * 2810 * 60000
        )
        old = q.read(q.HERE / "at_booking.json")
        for key in ("review", "minutes", "through", "parent", "evidence"):
            broken = deepcopy(old)
            broken["F1"][-1][key] = "changed"
            with self.assertRaises(ValueError):
                q.verify_prefix(old, broken)
        shorter = deepcopy(old)
        shorter["F2"].pop()
        with self.assertRaises(ValueError):
            q.verify_prefix(old, shorter)
