from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from restart_audit import BATCH, STEP, TOKENS
from restart_audit import repetition as rep


def proof():
    latest = dict(step=STEP, sha256="a" * 64, file="record.pt")
    check = dict(
        exact=True,
        values=11523,
        max_abs=0.0,
        loss_differences={k: 0.0 for k in rep.FIELDS},
    )
    result = dict(
        checkpoint=latest,
        world=8,
        bucket_cap_mb=64,
        discarded_positions=2 * BATCH,
        credited_positions=2 * BATCH,
        updates=[
            dict(step=i, checks=[deepcopy(check) for _ in range(8)])
            for i in (STEP + 1, STEP + 2)
        ],
    )
    return latest, result


class Probes(unittest.TestCase):
    def test_restarted_values_and_differences(self):
        cursor, p = proof()
        out = rep.probes(p, cursor)
        self.assertEqual(out["exact_rank_updates"], 16)
        item = p["updates"][1]["checks"][7]
        item["max_abs"] = 1e-8
        with self.assertRaises(ValueError):
            rep.probes(p, cursor)
        item["exact"] = False
        self.assertEqual(rep.probes(p, cursor)["exact_rank_updates"], 15)
        p["updates"][0]["checks"].pop()
        with self.assertRaises(ValueError):
            rep.probes(p, cursor)

    def test_unequal_repeats_retained(self):
        row = dict.fromkeys(rep.IDENTICAL + rep.FIELDS, 1.0)
        base = {1: row}
        repeated = {1: {**row, "grad": 1.5}, 2: row}
        out = rep.differences(base, repeated)
        self.assertEqual(out["grad"]["outside_scalar_tolerance"], 1)
        self.assertEqual(out["objective"]["equal"], 1)
        for k, v in (("packed", 0), ("answer_count", 2), ("grad", float("nan"))):
            with self.assertRaises(ValueError):
                rep.differences(base, {1: {**row, k: v}})

    def test_charge_keeps_old_work_once_and_checks_the_new_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            prior = folder / "before"
            prior.mkdir()
            old = dict(hours=1, attempt="old", event="update", step=rep.END)
            new = dict(hours=2, attempt="new", event="update", step=rep.END)
            end = dict(hours=3, attempt="new", event="checkpoint", step=rep.END)
            rows = {rep.END: dict(hours=2, seconds=14)}

            def save(location, events):
                (location / "cost.jsonl").write_text(
                    "".join(json.dumps(v) + "\n" for v in events)
                )

            save(prior, [old])
            save(folder, [old, new, end])
            out = rep.clock(prior, folder, rows)
            self.assertEqual(out["added_updates"], 1)
            self.assertEqual(out["trainer_increment_h"], 2)
            for series in (
                [new, end],
                [old, {**new, "attempt": "old"}, end],
                [old, {**new, "hours": 2.1}, end],
                [old, new, {**new, "hours": 2.000001}, end],
            ):
                save(folder, series)
                with self.assertRaises(ValueError):
                    rep.clock(prior, folder, rows)

    def test_position_schedule(self):
        row = dict(
            width=65536,
            batch=16,
            stage=1,
            step=STEP + 1,
            tokens=TOKENS + BATCH,
            seconds=16,
            throughput=BATCH / 16,
            hours=1,
            objective=4,
            grad=1,
            lr=0.0001,
        )
        rep.validate_update(STEP + 1, row)
        for k, v in (("batch", 8), ("tokens", TOKENS), ("lr", float("inf"))):
            with self.assertRaises(ValueError):
                rep.validate_update(STEP + 1, {**row, k: v})
