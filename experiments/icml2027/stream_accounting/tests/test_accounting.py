import hashlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from stream_accounting import FIELDS, LOSSES, POLICY, _reduce, report


def encode(obj):
    return json.dumps(obj, sort_keys=True).encode()


def fake_arm(role, files):
    folder = Path(f"iterative-v4-{role.lower()}-s42")
    arch = dict(
        hierarchy=role[0] == "H", rounds=int(role[1]), decoder="ar", correction="surviving"
    )
    recipe = dict(
        id=folder.name, cycle=4, arm=role, seed=42, model="research",
        architecture=dict(arch, size="200m"), policy=POLICY, stream={},
    )
    proofs, rows = {}, [b"{}"] * 8836
    for stage, (step, width, batch, seconds, tokens) in enumerate(
        [(2, 16384, 32, 2, 1048576), (8836, 65536, 16, 12, 4633388032)]
    ):
        n = width * batch
        common = dict(step=step, width=width, batch=batch)
        rows[step - 1] = encode(dict(
            **common, seconds=seconds, throughput=n / seconds, hours=step, stage=stage,
            tokens=tokens, packed=None if stage else POLICY,
        ))
        extra = n * stage
        operators = {
            "forward": {"aten.mm": dict(calls=8, matrix_flops=n)},
            "backward": {"aten.mm": dict(calls=16, matrix_flops=2 * n),
                         "c10d.allreduce_": dict(calls=8)},
            "backward_grad_enabled": {"aten.mm": dict(calls=8 + extra, matrix_flops=n + extra)},
            "clip": {"aten.mul": dict(calls=8), "profiler.enter": dict(calls=8)},
            "optimizer": {"AdamW.plain": dict(calls=8)},
            "inputs": {"aten.gather": dict(calls=8)},
        }
        phases = {p: dict(next(iter(v.values()))) for p, v in operators.items()}
        for p in ("backward", "clip"):
            phases[p]["calls"] += 8
        total = dict.fromkeys(FIELDS, 0)
        total.update(calls=72 + extra, matrix_flops=4 * n + extra)
        trace = encode(dict(
            **common, version="icml2027-execution-v2", positions=n, world=8,
            replay_seconds=seconds, instrumented_seconds=seconds * 4,
            operators=operators, phases=phases, total=total,
            workers=[dict(rank=i, matrix_flops=total["matrix_flops"] // 8) for i in range(8)],
        ))
        checks = dict(values=11523, max_abs=1e-8, loss_differences=dict.fromkeys(LOSSES, 0))
        proof = dict(step=step, execution_sha256=hashlib.sha256(trace).hexdigest(), checks=[checks] * 8)
        proofs[str(stage)] = proof
        files[folder / f"execution-{width}.json"] = trace
        files[folder / f"replay-{width}.json"] = encode(proof)
        files[folder / f"step-{step:06d}.json"] = encode(dict(
            recipe=recipe, config=dict(**arch, alignment=True), source="a" * 64,
            release_sha256="b" * 64, seed=42, world=8, tokens=tokens,
            replays=proofs, step=step, hours=step,
        ))
    files[folder / "training.jsonl"] = b"\n".join(rows)


class TestAccounting(unittest.TestCase):
    def setUp(self):
        self.files = {}
        for role in ("F1", "F2", "H1", "H2"):
            fake_arm(role, self.files)
        self.folder = Path("iterative-v4-f2-s42")
        self.trace = self.folder / "execution-65536.json"
        self.enterContext(patch.object(Path, "open", lambda path, mode: io.BytesIO(self.files[path])))

    def test_normalization(self):
        result = report(Path("."))
        self.assertEqual(set(result["arms"]), {"F1", "F2", "H1", "H2"})
        for arm in result["arms"].values():
            ratio = arm["ratio_65536_over_16384"]
            self.assertEqual(ratio["matrix_flops_per_position"], 1.25)
            self.assertEqual(ratio["replay_us_per_position"], 3)
            short = arm["samples"]["16384"]
            self.assertEqual(short["aten_calls_per_position"], 48 / 524288)
            self.assertEqual(short["replay_positions_per_second"], 262144)
            delta = arm["delta_65536_minus_16384"]["backward_grad_enabled"]
            self.assertEqual(delta["matrix_flops_per_position"], 1)
            self.assertEqual(delta["aten_calls_per_position"], 1 - 8 / 1048576)

    def test_receipt_commitment(self):
        self.files[self.trace] += b" "
        with self.assertRaisesRegex(ValueError, "commitment"):
            report(Path("."))

    def test_replay_bounds(self):
        path = self.folder / "replay-65536.json"
        proof = json.loads(self.files[path])
        proof["checks"][7]["max_abs"] = 1.0
        self.files[path] = encode(proof)
        with self.assertRaisesRegex(ValueError, "replay sample"):
            report(Path("."))

    def test_mixed_release(self):
        path = self.folder / "step-008836.json"
        self.files[path] = encode(dict(json.loads(self.files[path]), source="e" * 64))
        with self.assertRaisesRegex(ValueError, "mixed source"):
            report(Path("."))

    def test_prior_receipt_changed(self):
        path = self.folder / "step-008836.json"
        pin = json.loads(self.files[path])
        pin["replays"]["0"]["step"] = 1
        self.files[path] = encode(pin)
        with self.assertRaisesRegex(ValueError, "commitment"):
            report(Path("."))

    def test_denominator_or_clock(self):
        path = self.folder / "training.jsonl"
        rows = self.files[path].splitlines()
        for field in ("tokens", "seconds", "width", "throughput"):
            changed = encode(dict(json.loads(rows[-1]), **{field: 1}))
            self.files[path] = b"\n".join([*rows[:-1], changed])
            with self.assertRaises(ValueError):
                report(Path("."))

    def test_bad_rank_operator_and_phase(self):
        for path in [
            ("workers", 4, "rank"), ("workers", 1, "matrix_flops"),
            ("operators", "backward", "aten.mm", "calls"),
            ("phases", "forward", "matrix_flops"), ("total", "scalar_flops_estimate"),
        ]:
            trace = target = json.loads(self.files[self.trace])
            for part in path[:-1]:
                target = target[part]
            target[path[-1]] += 1
            with self.assertRaises(ValueError):
                _reduce(trace, trace["positions"])
