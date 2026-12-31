import unittest

import restart_audit as audit


class Clocks(unittest.TestCase):
    def test_scheduler_and_limit(self):
        j = dict(
            name="laland-v2-ic27-iterative-v4-f2-s42-004",
            status="job_stopped",
            running_time_ms=450000,
            max_running_time_ms=500000,
            gpu_count=8,
            priority_name="4",
            created_at=0,
            finished_at=460000,
            timeline=dict(created=0, run=10000, finished=460000),
        )
        self.assertEqual(audit.job(j, "F2")["runtime_card_h"], 1.0)
        for k, v in (
            ("running_time_ms", 449000),
            ("max_running_time_ms", 450000),
            ("gpu_count", 4),
            ("status", "job_running"),
        ):
            with self.assertRaises(ValueError):
                audit.job({**j, k: v}, "F2")

    def test_counts_only_discarded_updates(self):
        first = audit.STEP
        rows = {
            first: dict(hours=1, seconds=300),
            first + 1: dict(hours=3, seconds=225),
        }
        events = [
            dict(event=k, step=n, hours=t, epoch=t * 450, attempt="id")
            for k, n, t in (
                ("update", first, 1),
                ("checkpoint", first, 2),
                ("update", first + 1, 3),
            )
        ]
        v = audit.linked(rows, events)
        self.assertEqual(v["unsaved_positions"], audit.BATCH)
        self.assertEqual(v["unsaved_optimizer_h"], 0.5)
        self.assertEqual(v["elapsed_after_save_h"], 1)
        for key, value in (
            ("event", "checkpoint"),
            ("epoch", 1320),
            ("attempt", "other"),
            ("hours", 2.5),
            ("step", first + 2),
        ):
            with self.assertRaises(ValueError):
                audit.linked(rows, events[:2] + [{**events[2], key: value}])

    def test_public_card_accounting(self):
        x = audit.read(audit.HERE / "stopped.json")
        self.assertEqual(set(x["reader"]), set(audit.ARMS))
        self.assertEqual(x["positions_per_reader"], audit.TOKENS)
        self.assertEqual(x["totals"]["unsaved_updates"], 401)
        self.assertEqual(x["totals"]["unsaved_positions"], 401 * audit.BATCH)
        for k, v in x["totals"].items():
            self.assertAlmostEqual(sum(r[k] for r in x["reader"].values()), v)
        self.assertTrue(
            all(
                r["last_logged_step"] - audit.STEP == r["unsaved_updates"]
                for r in x["reader"].values()
            )
        )
