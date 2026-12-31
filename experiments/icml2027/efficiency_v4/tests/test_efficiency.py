"""Synthetic timing, identity and cost checks. No accelerator, model or data needed."""

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from efficiency_v4.cost import CAPS, ROLES, STAGES, project
from efficiency_v4.measure import read_role, report


def dump(path, record):
    path.write_text(json.dumps(record))


def fixture(root, role, through=120):
    rid = f"iterative-v4-{role.lower()}-s42"
    out = root / "results" / rid
    monitor = root / "ledger" / rid / "001"
    out.mkdir(parents=True)
    monitor.mkdir(parents=True)
    cfg = dict(
        arm=role,
        cycle=4,
        id=rid,
        architecture=dict(rounds=int(role[1]), hierarchy=role[0] == "H"),
    )
    identity = dict(recipe=cfg, source="a" * 64, release_sha256="b" * 64, world=8, seed=42)
    dump(out / "run.json", dict(**identity, params=200693283, trainable=200526883))
    stages = [stage for stage in STAGES if stage.start <= through]
    dump(
        out / f"step-{through:06d}.json",
        dict(
            **identity,
            step=through,
            tokens=sum(s.positions(through) for s in stages),
            hours=through / 100,
        ),
    )
    for s in stages:
        dump(
            out / f"profile-{s.width}.json",
            dict(
                first=s.start + 20,
                last=s.start + 119,
                warmup=20,
                measured=100,
                width=s.width,
                training_throughput=s.width * s.batch,
                mean_board_fraction=0.9,
                peak_board_gib=73,
            ),
        )
    tokens = 0
    with (out / "training.jsonl").open("w") as train, (out / "cost.jsonl").open("w") as cost:
        for i in range(1, through + 1):
            idx, stage = next((j, s) for j, s in enumerate(stages) if i <= s.end)
            width, batch = (15936, 16) if i == 8834 else (stage.width, stage.batch)
            tokens += width * batch
            row = dict(
                step=i,
                tokens=tokens,
                hours=i / 100,
                seconds=1,
                stage=idx,
                width=width,
                batch=batch,
                throughput=width * batch,
                grad=0.5,
                objective=1,
                peak_board_fraction=0.92,
                mean_board_fraction=0.9,
                board_gib=73,
            )
            if i == stage.start + 119:
                row["dev"] = 1
            print(json.dumps(row), file=train)
            # A discarded restart and an I/O event add no credited update time.
            if i == 3:
                print(json.dumps(dict(event="update", hours=0.029, step=i)), file=cost)
                print(json.dumps(dict(event="checkpoint", hours=0.0295, step=i)), file=cost)
            print(json.dumps(dict(event="update", hours=i / 100, step=i, epoch=2 * i)), file=cost)
        # A later uncommitted step must not alter the requested prefix.
        print("in progress", file=train)
    with (monitor / "gpu.csv").open("w") as gpu:
        for offset, step in ((j, s.start + j - 1) for s in stages for j in (10, 21, 85, 120)):
            time = datetime.fromtimestamp(2 * step - 0.5, timezone.utc).strftime(
                "%Y/%m/%d %H:%M:%S.%f"
            )
            for card in range(8):
                busy = 100 if offset in (21, 85) else 0
                print(f"{time}, {card}, {busy}, 73728, 81920, 550", file=gpu)
    return out


class Telemetry(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = fixture(self.root, "F1")

    def test_independent_clocks_and_gpu_window(self):
        for role in ROLES[1:]:
            fixture(self.root, role)
        rec = report(self.root, 120)
        self.assertEqual(rec["update_time_ratio"], {"F": 1.0, "H": 1.0})
        self.assertAlmostEqual(rec["sensitivity"]["observed_update_hours"], 4 * 120 / 450)
        f = rec["measured"]["F1"]
        self.assertEqual(f["trainer_hours"], 1.2)
        sensors = f["stages"][16384]["sensor"]
        self.assertEqual(sensors["snapshots"], 2)
        self.assertEqual(sensors["mean_busy"], 1)
        self.assertEqual(sensors["mean_used_gib"], 72)
        self.assertEqual(sensors["mean_fraction"], 0.9)

    def test_complete_five_length_trace(self):
        fixture(self.root, "F2", 11778)
        run = read_role(self.root, "F2", 11778)
        self.assertEqual(run["positions"], 10**10)
        self.assertAlmostEqual(run["credited_hours"], 11778 / 450)
        self.assertEqual(run["stages"][524288]["credited_updates"], 128)
        self.assertEqual(run["stages"][524288]["sensor"]["snapshots"], 2)

    def test_wrong_window_or_count(self):
        path = self.out / "training.jsonl"
        rows = path.read_text().splitlines()
        for key in ("stage", "width", "batch", "step", "tokens", "throughput", "seconds"):
            with self.subTest(key=key):
                bad = dict(json.loads(rows[53]), **{key: 7})
                path.write_text("\n".join(rows[:53] + [json.dumps(bad)] + rows[54:]))
                with self.assertRaises(ValueError):
                    read_role(self.root, "F1", 120)

    def test_profile_rate_and_receipt_must_agree(self):
        path = self.out / "profile-16384.json"
        dump(path, dict(json.loads(path.read_text()), training_throughput=1234))
        with self.assertRaisesRegex(ValueError, "profile disagreement"):
            read_role(self.root, "F1", 120)

    def test_duplicate_credited_clock(self):
        path = self.out / "cost.jsonl"
        lines = path.read_text().splitlines()
        path.write_text("\n".join([lines[0]] + lines))
        with self.assertRaisesRegex(ValueError, "duplicate credited clock"):
            read_role(self.root, "F1", 120)

    def test_missing_sensor_or_invalid_role(self):
        path = next(self.root.glob("ledger/*/*/gpu.csv"))
        path.write_text(path.read_text().replace(", 4,", ", 3,"))
        with self.assertRaisesRegex(ValueError, "partial GPU sample"):
            read_role(self.root, "F1", 120)
        path = self.out / "run.json"
        run = json.loads(path.read_text())
        run["recipe"]["arm"] = "F2"
        dump(path, run)
        with self.assertRaisesRegex(ValueError, "wrong role"):
            read_role(self.root, "F1", 120)


class Projection(unittest.TestCase):
    def roles(self, through, rate=400000):
        seen = sum(s.positions(through) for s in STAGES)
        measured = {s.width: dict(profile_positions_per_second=rate) for s in STAGES}
        return {r: dict(credited_hours=seen / rate / 450, stages=measured) for r in ROLES}

    def test_tail_and_full_schedule(self):
        self.assertEqual(STAGES[0].positions(8833), 4631035904)
        self.assertEqual(STAGES[0].positions(8834), 4631290880)
        self.assertEqual(sum(s.positions(11778) for s in STAGES), 10**10)
        for through in (120, 8834, 8954, 10882, 11002, 11514, 11770, 11778):
            p = project(self.roles(through), through)
            scenario = p["scenarios"][0]
            self.assertAlmostEqual(scenario["projected_total_update_hours"], 4e10 / 400000 / 450)
            self.assertIsNone(scenario["projected_margin_hours"])
            unmeasured = sum(s.positions(s.end) for s in STAGES if s.start > through)
            self.assertEqual(p["positions_unprofiled"], unmeasured * 4)

    def test_throughput_and_time_thresholds_match_floor(self):
        p = project(self.roles(120), 120)
        extra = p["positions_unprofiled"]
        rate = p["unprofiled_break_even_positions_per_second_per_worker"]
        factor = p["unprofiled_break_even_time_factor"]
        self.assertAlmostEqual(rate * factor, 400000)
        self.assertAlmostEqual(((4e10 - extra) / 400000 + extra / rate) / 450, 500)
        end = project(self.roles(11778), 11778)
        self.assertFalse(end["observed_floor_met"])
        self.assertIsNone(end["unprofiled_break_even_time_factor"])
        self.assertEqual(end["scenarios"][0]["remaining_ideal_barrier_hours"], 0)

    def test_no_billing_credit_or_phase_pooling(self):
        available = dict(CAPS, finalist=1)
        a = project(self.roles(120), 120, available=available, billed_ratio=2)
        b = project(self.roles(120), 120)
        self.assertEqual(a["observed_update_hours"], b["observed_update_hours"])
        scenario = a["scenarios"][0]
        self.assertEqual(
            scenario["projected_total_update_hours"],
            b["scenarios"][0]["projected_total_update_hours"],
        )
        self.assertLess(scenario["projected_margin_hours"]["finalist"], 0)
        self.assertGreater(scenario["projected_margin_hours"]["screen"], 0)

    def test_invalid_budget_and_partial_stage(self):
        for override in (dict(available=dict(CAPS, screen=-1)), dict(billed_ratio=0.9)):
            with self.assertRaises(ValueError):
                project(self.roles(120), 120, **override)
        with self.assertRaises(ValueError):
            project(self.roles(8850), 8850)
