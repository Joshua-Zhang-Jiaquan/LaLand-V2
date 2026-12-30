"""Small invented public reports, without importing the training stack."""

import ast
from contextlib import redirect_stdout
from io import StringIO
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from crossing_review.projection import project

from clock_fit import _rule, reports
from clock_fit.__main__ import main
from clock_fit.plan import estimate, future, plan


def write(path, data):
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def fake(folder, n, hours, teacher=None):
    name = f"s{n:02d}-example-s42"
    speed = 512 * reports.TOKENS / (hours * reports.SECONDS * 0.8)
    report = dict(
        split="development",
        status="complete",
        step=512,
        seed=42,
        world=8,
        positions=512 * reports.TOKENS,
        checkpoint="a" * 64,
        trainer_gpu_hours=hours,
        teacher_params=123 if teacher else 0,
        recipe=dict(
            id=name, seed=42, pin_hours=[1.0], pin_steps=[128, 512], teacher_sha256=teacher
        ),
        receipt=dict(id=name, scheduler_gpu_hours=hours + 1),
        intervals=[
            dict(
                first=1,
                last=512,
                positions=512 * reports.TOKENS,
                train_seconds=hours * 360,
                development=dict(score=-99),
            )
        ],
        profiles=[
            dict(
                profile=dict(
                    stage=0,
                    width=16384,
                    first=21,
                    last=120,
                    warmup=20,
                    measured=100,
                    training_throughput=speed,
                ),
                cost=dict(world=8, width=16384, measured_positions_per_second=speed),
            )
        ],
    )
    path = folder / (name + ".json")
    return name, path, report, write(path, report)


class Timing(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.a = fake(self.root, 30, 2.25)
        fake(self.root, 35, 5.0)

    def test_cli_keeps_reports_unchanged(self):
        argv = ["clock_fit", "--reports", str(self.root), "--runs", "35", "30"]
        for expected in (0, 1):
            if expected:
                fake(self.root, 35, 9.0)
            before = {f: f.read_bytes() for f in self.root.iterdir()}
            with patch("sys.argv", argv), redirect_stdout(StringIO()) as output:
                self.assertEqual(main(), expected)
            self.assertEqual(json.loads(output.getvalue())["search"]["overlap"], not expected)
            self.assertEqual(before, {f: f.read_bytes() for f in self.root.iterdir()})

    def test_registered_rule_identity(self):
        def timing(path):
            statements = ast.parse(path.read_text()).body
            return [
                ast.dump(node)
                for node in statements
                if isinstance(node, ast.Assign)
                or isinstance(node, ast.FunctionDef)
                and node.name in ("target", "forecast")
            ]

        mirror = Path(_rule.__file__)
        self.assertEqual(timing(mirror), timing(mirror.parents[1] / "nomination/clock.py"))

    def test_no_score_or_bill_dependency(self):
        original = plan(self.root, [30, 35])
        name, path, report, _ = self.a
        report["intervals"][0]["development"] = {}
        report["receipt"]["scheduler_gpu_hours"] = 888
        write(path, report)
        other = plan(self.root, [35, 30])
        self.assertNotEqual(original.pop("reports"), other.pop("reports"))
        self.assertEqual(original, other)
        self.assertFalse(original["matched_cost"] or original["selection_ready"])
        self.assertEqual(original["search"]["minimum_endpoint"], 9)
        self.assertAlmostEqual(original["window_seconds"], 9 * original["target_hours"])
        self.assertEqual(original["scenarios"]["profile_only"]["arms"][name]["endpoint"], 7.65)

    def test_empty_boundary_does_not_cherry_pick_a_replacement(self):
        fake(self.root, 30, 1.6)
        fake(self.root, 35, 7)
        result = plan(self.root, [30, 35])
        self.assertEqual(result["status"], "no_common_window")
        self.assertIsNone(result["target_hours"])
        self.assertGreater(result["search"]["low"], result["search"]["high"])
        for row in result["scenarios"].values():
            self.assertNotIn("grid", row["arms"][self.a[0]])

    def test_teacher_bound_and_charged_exactly_once(self):
        name, _, _, pin = fake(self.root, 23, 2.2, "e" * 64)
        teacher = dict(
            checkpoint="e" * 64,
            teacher_hours=0.5,
            includes_student_forward=False,
            student_reports={name: pin},
        )
        path = self.root / "teacher-clock.json"
        with patch.object(reports, "TEACHER", write(path, teacher)):
            _, row = reports.screen(self.root, 23, {})
            result = estimate({name: row, self.a[0]: reports.screen(self.root, 30, {})[1]})
            self.assertEqual(result["nominal_rates"][name]["start"], 2.7)
            self.assertAlmostEqual(result["scenarios"]["nominal"]["arms"][name]["endpoint"], 9.3)
            write(path, dict(teacher, teacher_hours=0))
            with self.assertRaisesRegex(ValueError, "changed public"):
                reports.screen(self.root, 23, {})

    def test_anchor_needs_digest_and_corresponding_report(self):
        name, file, report, pin = self.a
        row = dict(
            name=name,
            report=pin,
            checkpoint="a" * 64,
            exit_hours=2.25,
            teacher_hours=0,
            training_sha256="1" * 64,
            costs_sha256="2" * 64,
            estimates=dict(ordinary=0.00325, evaluation=0.005, save=0.017, final=0.13),
        )
        panel = dict(
            scope="development_step_512",
            matched_cost=False,
            selection_ready=False,
            estimates_unit="H100_hours",
            rows=[row],
        )
        path = self.root / "clocks.json"
        digest = write(path, panel)
        for bad in [None, "b" * 64]:
            with self.assertRaises(ValueError):
                plan(self.root, [30, 35], panel=path, sha256=bad)
        result = plan(self.root, [30, 35], panel=path, sha256=digest)
        self.assertAlmostEqual(
            result["search"]["minimum_endpoint"], 2.25 + 1536 * 0.00325 + 11 * 0.022 + 0.13
        )
        self.assertEqual(result["reports"][name]["basis"], "measured_components")
        write(file, dict(report, checkpoint="f" * 64))
        with self.assertRaisesRegex(ValueError, "anchor"):
            plan(self.root, [30, 35], panel=path, sha256=digest)

    def test_incompatible_timing(self):
        _, path, report, _ = self.a
        for names in ([30], [30, 30], [30, 35, 7, 8, 9], [30, 39], [True, 30], [30, 31]):
            with self.assertRaises(ValueError):
                plan(self.root, names)
        for change in (
            dict(split="test"),
            dict(step=511),
            dict(status="held"),
            dict(world=4),
            dict(seed=43),
            dict(trainer_gpu_hours=False),
            dict(profiles=[]),
            dict(teacher_params=1),
            dict(trainer_gpu_hours=1),
        ):
            write(path, dict(report, **change))
            with self.assertRaises(ValueError):
                plan(self.root, [30, 35])

    def test_coincides_with_forward_projection_on_invented_history(self):
        rate = dict(
            start=2.5, preparation=0.5, ordinary=0.003, evaluation=0.08, save=0.023, final=0.13
        )
        for restart in (0.0, 30 / 450):
            for t in (2.51, 3.0, 4.1, 5.567, 6.7, 8.53, 10.0):
                planned = future(rate, t, extra=restart)
                reference = project(
                    rate,
                    target=t,
                    hours=[1.99 * i / 512 for i in range(1, 513)],
                    published=[512],
                    exit_hours=2.0,
                    restart_hours=restart,
                )
                grid = reference["projected_crossing"]
                if grid:
                    self.assertEqual(planned["grid"]["step"], grid["step"])
                    self.assertAlmostEqual(planned["grid"]["total_hours"], grid["total_hours"])
                else:
                    self.assertIsNone(planned["grid"])
                pause = reference["pause_range"]
                if pause:
                    self.assertEqual(
                        planned["off_grid_pause"]["steps"],
                        [pause["first_step"], pause["last_step"]],
                    )
                else:
                    self.assertIsNone(planned["off_grid_pause"])


if __name__ == "__main__":
    unittest.main()
