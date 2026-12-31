"""Synthetic training clocks and monitors only."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

from activity_phase import audit as a


def point(t, busy, watts=200, skew=0):
    return [(t + (skew if i >= 4 else 0), (busy, watts)) for i in range(8)]


def fixture(root):
    """Write two complete profiles with one unambiguous clock for each credited update."""
    rows, costs, monitors = {}, [], []
    for stage in a.STAGES[:2]:
        rate = stage.width * stage.batch / 12
        for i in range(stage.start + 19, stage.start + 120):
            hours, end = i / 30, 1700000000 + 15 * i
            row = dict(step=i, width=stage.width, batch=stage.batch, hours=hours, seconds=12,
                       throughput=rate, mean_gpu_busy=0.9, mean_board_fraction=0.2, board_gib=16)
            event = dict(step=i, event="update", hours=hours, epoch=end, attempt="PRIVATE")
            if i == stage.start + 119:
                row.update(dev={}, mean_gpu_busy=0.4)
            rows[i] = row
            costs.extend([dict(event, hours=hours + 1), event])
            for lag, busy, watts in ((8, 10, 250), (0.125, 90, 200)):
                stamp = datetime.fromtimestamp(end - lag, timezone.utc).strftime("%Y/%m/%d %H:%M:%S.%f")
                monitors.extend([[stamp, n, busy, 1, 2, watts] for n in range(8)])
    profile = dict(first=8855, last=8954, warmup=20, measured=100, width=65536,
                   gpu_busy_samples=100, mean_gpu_busy=0.895, training_throughput=65536 * 16 / 12,
                   mean_board_fraction=0.2, peak_board_gib=16)
    for role in a.ROLES:
        key = "iterative-v4-" + role.lower() + "-s42"
        out = root / "results" / key
        monitor = root / "ledger" / key / "001"
        out.mkdir(parents=True)
        monitor.mkdir(parents=True)
        (out / "profile-65536.json").write_text(json.dumps(profile))
        (out / "training.jsonl").write_text(
            "".join(json.dumps(rows.get(i, {})) + "\n" for i in range(1, 8955)))
        (out / "cost.jsonl").write_text("".join(json.dumps(e) + "\n" for e in costs))
        with (monitor / "gpu.csv").open("w", newline="") as stream:
            csv.writer(stream).writerows(monitors)
    return rows, {e["step"]: e for e in costs}, profile


class TestActivity(unittest.TestCase):
    def test_profile_to_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture(Path(tmp))
            result = a.report(Path(tmp))
        encoded = json.dumps(result, allow_nan=False)
        for secret in (tmp, "PRIVATE", "1700000000", "iterative-v4-", "gpu.csv"):
            self.assertNotIn(secret, encoded)
        for stage in result["stages"].values():
            self.assertEqual(stage["pooled_lag_bins"][0]["snapshots"], 4 * 99)
            for arm in stage["arms"].values():
                self.assertEqual(arm["clock"]["excluded_eval"], 1)
                self.assertAlmostEqual(arm["clock"]["profile_end_busy_pct"], 89.5)
                self.assertEqual(arm["monitor"]["snapshots"], 198)
                self.assertEqual(arm["endpoint_minus_periodic_pp"]["ci95"], [40, 40])
                self.assertEqual(arm["tail_minus_rest_pp"]["mean"], 80)
                self.assertEqual(arm["tail_minus_rest_watts"]["mean"], -50)

    def test_profile_clock_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, events, profile = fixture(Path(tmp))
        stage = a.STAGES[1]
        with self.assertRaisesRegex(ValueError, "profile mismatch"):
            a.windows(stage, rows, events, dict(profile, mean_gpu_busy=1.0))
        for patch in (dict(attempt="NEW"), dict(hours=10), dict(epoch=events[8855]["epoch"] + 2)):
            with self.assertRaises(ValueError):
                a.windows(stage, rows, {**events, 8856: dict(events[8856], **patch)}, profile)

    def test_boundary_spread_and_restart(self):
        spans = [a.Window(1, 5, 80), a.Window(6, 10, 80)]
        series = [point(1, 20), point(2, 30, skew=0.8), point(5, 40, skew=0.01),
                  point(5.99, 70, skew=0.02), point(10, 90)]
        samples, monitor = a.align(spans, [series])
        self.assertEqual([len(r) for r in samples], [1, 1])
        self.assertEqual(monitor["legacy_busy_pct"], 45)
        self.assertEqual(monitor["card_timestamp_busy_pct"], 48.75)
        self.assertEqual(monitor["reassigned_card_points"], 8)
        self.assertEqual(monitor["skewed_snapshots"], 1)
        self.assertEqual(monitor["crossing_snapshots"], 1)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            a.align(spans, [series, series])

    def test_partial_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu.csv"
            path.write_text("1970/01/01 00:00:01.000,0,90,4,8,200\n")
            with self.assertRaisesRegex(ValueError, "partial"):
                list(a._groups(path, 0, 5))

    def test_unobserved_updates_and_equal_weights(self):
        spans = [a.Window(0, 5, 90), a.Window(6, 10, 30), a.Window(11, 14, 1)]
        series = [point(1, 0), point(4, 20), point(4.72, 40, skew=0.05), point(10, 80)]
        samples, _ = a.align(spans, [series])
        result = a.paired(spans, samples)
        self.assertEqual(result["accepted"]["busy_pct"], 35)
        self.assertEqual(result["equal_update_periodic_pct"], 50)
        self.assertEqual(result["matched_endpoint_pct"], 60)
        self.assertEqual(result["last_quarter_second"]["snapshots"], 1)
        self.assertEqual(result["tail_minus_rest_pp"], {"updates": 0})
        self.assertNotIn("ci95", result["endpoint_minus_periodic_pp"])

    def test_sparse_serial_bootstrap(self):
        data = [None] * 90 + list(range(9))
        summary = a._paired(data)
        self.assertEqual(summary, a._paired(data))
        self.assertEqual(summary["mean"], 4.0)
        self.assertLess(summary["valid_draws"], 0.95 * a.DRAWS)
        self.assertNotIn("ci95", summary)
