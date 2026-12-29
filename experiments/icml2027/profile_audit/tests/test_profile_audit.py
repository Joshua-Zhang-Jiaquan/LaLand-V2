"""Synthetic receipts. Neither external traces nor PyTorch are needed."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from profile_audit import audit_pair, audit_screen


def synthetic(copy=False):
    # Half of the positions contribute to CE. Each rank keeps 10 of 32 chunks.
    # Constants were independently tabulated for this shape and contain no run data.
    n = 524288
    timing = dict(
        inputs=0.01, targets=0.01, forward=0.22, backward=0.71, clip=0.02, optimizer=0.03
    )
    terms = ["answers", "denoise", "grad", "objective", "router", "state_loss"]
    params = 798763140 if copy else 798543360
    tensors = 216 if copy else 208
    ops = {k: {} for k in timing}

    def put(phase, op, count, work):
        if count:
            ops[phase]["aten." + op] = {"calls": count, "matrix_flops": work}

    put(
        "forward",
        "mm.bfloat16",
        1480 if copy else 1464,
        176033798029312 if copy else 175982258421760,
    )
    put("forward", "addmm.bfloat16", 8 if copy else 0, 671088640 if copy else 0)
    put("forward", "bmm.float32", 872 if copy else 864, 4634538147840 if copy else 4632390664192)
    put(
        "backward",
        "mm.bfloat16",
        2976 if copy else 2928,
        352068938235904 if copy else 351964516843520,
    )
    put(
        "backward",
        "bmm.float32",
        1728 if copy else 1712,
        9268002553856 if copy else 9263707586560,
    )
    remat = "backward_grad_enabled"
    ops[remat] = {}
    put(remat, "mm.bfloat16", 736, 81361192878080)
    put(remat, "bmm.float32", 448, 2738041651200)
    for phase, chunks in (("forward", 256), ("backward", 256), (remat, 176)):
        name = "aten.nll_loss_backward" if phase == "backward" else "aten.nll_loss_forward"
        ops[phase][name] = dict(calls=chunks, scalar_flops_estimate=chunks * 1024)
        extra_rows = 0 if phase == remat else (16384 + copy * 524288)
        extra_scores = 0 if phase == remat else (557056 + copy * 16777216)
        nrows = chunks * 1024 + extra_rows
        nel = chunks * 1024 * 248070 + extra_scores
        key = "aten._log_softmax_backward_data" if phase == "backward" else "aten._log_softmax"
        ops[phase][key] = dict(
            calls=chunks + (0 if phase == remat else 8 + 8 * copy),
            scalar_flops_estimate=nel * 3 - nrows,
            nonlinear_calls=nel + (0 if phase == "backward" else nrows),
        )
    fields = [
        "calls",
        "matrix_flops",
        "nonlinear_calls",
        "scalar_flops_estimate",
        "unmodeled_float_outputs",
        "fused_attention_rectangle_flops",
        "fused_causal_savings_estimate",
    ]
    phases = {
        k: {f: sum(row.get(f, 0) for row in v.values()) for f in fields} for k, v in ops.items()
    }
    total = {k: sum(v[k] for v in phases.values()) for k in fields}
    workers = [
        dict(
            rank=i,
            matrix_flops=78263147823104 if copy else 78242763505664,
            instrumented_phase_seconds=timing,
            logical_bytes=dict(
                parameters=params,
                buffers=0,
                gradients=params,
                teacher=0,
                optimizer=2 * params + 4 * tensors,
            ),
            mass_audit=dict(
                batches=1,
                coordinates=522240,
                eps_multiple=16,
                nonfinite=0,
                nonpositive=0,
                flagged=0,
            ),
            allocated_peak_bytes=65 * 2**30,
            reserved_peak_bytes=70 * 2**30,
        )
        for i in range(8)
    ]
    version = "icml2027-execution-v2"
    a = dict(
        world=8,
        width=16384,
        batch=32,
        step=2,
        positions=n,
        version=version,
        operators=ops,
        phases=phases,
        total=total,
        workers=workers,
    )
    p = dict(
        first=21,
        last=120,
        warmup=20,
        measured=100,
        stage=0,
        width=16384,
        gpu_busy_samples=100,
        peak_board_gib=73,
        peak_reserved_gib=70,
        mean_board_fraction=0.9,
        peak_board_fraction=0.95,
        mean_gpu_busy=0.98,
        training_throughput=n,
        median_seconds=1,
        median_throughput=n,
        trainer_hours=0.23,
    )
    full = total["matrix_flops"]
    c = dict(
        version=version,
        sample_step=2,
        width=16384,
        sampled_positions=n,
        world=8,
        matrix_flops_per_position=full / n,
        unmasked_matrix_flops_per_position=full / n,
        estimated_global_matrix_tflops=full / 1e12,
        estimated_per_gpu_matrix_tflops=full / 8e12,
        measured_positions_per_second=n,
        measured_peak_board_gib=73,
        mean_board_fraction=0.9,
        mean_gpu_busy=0.98,
    )
    r = dict(
        step=2,
        checks=[
            dict(
                loss_differences=dict.fromkeys(terms, 0.0),
                max_abs=0.0,
                values=10539 if copy else 10192,
            )
            for _ in range(8)
        ],
    )
    return {"execution-16384": a, "profile": p, "cost-profile-16384": c, "replay-16384": r}


def write(root, receipts):
    root.mkdir(exist_ok=True)
    data = json.dumps(receipts["execution-16384"]).encode()
    receipts["replay-16384"]["execution_sha256"] = hashlib.sha256(data).hexdigest()
    for name, body in receipts.items():
        (root / (name + ".json")).write_bytes(json.dumps(body).encode())


class Check(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.a = Path(self.tmp.name) / "internal-a"
        self.b = Path(self.tmp.name) / "internal-b"
        write(self.a, synthetic())
        write(self.b, synthetic(True))

    def test_closed_form_and_samples(self):
        report = audit_pair(self.a, self.b)
        self.assertEqual(report["pointer_matrix_flops_per_position"], 311040)
        for screen, total, count in (
            ("evidence", 625942108045312, 199635840),
            ("pointer", 626105182584832, 199690785),
        ):
            a = report[screen]
            self.assertEqual(a["matrix_flops"], total)
            self.assertEqual(a["parameters"], count)
            self.assertEqual(a["ce_targets"], 262144)
            self.assertEqual(a["ce_replayed_targets"], 180224)
            self.assertEqual(a["sampled_memory"]["coordinates"], 4177920)
            self.assertEqual(a["rank_max_over_min_matrix"], 1)
            rates = a["estimated_matrix_tflops_per_gpu"]
            self.assertAlmostEqual(rates["including_replay"], total / 8e12)
            self.assertAlmostEqual(rates["bfloat16"] + rates["float32"], total / 8e12)
            self.assertAlmostEqual(a["ce_projection_share"], 123093511045120 / total)
            self.assertEqual(a["mean_traced_ms"]["backward"], 710.0)

    def test_reversed_roles(self):
        with self.assertRaisesRegex(ValueError, "log-softmax geometry"):
            audit_pair(self.b, self.a)

    def test_changed_bytes(self):
        with (self.a / "execution-16384.json").open("ab") as f:
            f.write(b" ")
        with self.assertRaisesRegex(ValueError, "digest"):
            audit_screen(self.a)

    def test_wrong_graph_even_if_ledger_sums_agree(self):
        receipts = synthetic()
        a = receipts["execution-16384"]
        # Preserve the matrix count and phase sums but move work across dtypes.
        phase = a["operators"]["forward"]
        phase["aten.mm.bfloat16"]["matrix_flops"] -= 256
        phase["aten.bmm.float32"]["matrix_flops"] += 256
        write(self.a, receipts)
        with self.assertRaisesRegex(ValueError, "closed-form matrix mismatch"):
            audit_screen(self.a)

    def test_renamed_ce_position_preserving_totals(self):
        receipts = synthetic()
        a = receipts["execution-16384"]
        phase = a["operators"]["backward"]
        phase["aten._log_softmax_backward_data"]["nonlinear_calls"] -= 1
        phase["aten.nll_loss_backward"]["nonlinear_calls"] = 1
        write(self.a, receipts)
        with self.assertRaisesRegex(ValueError, "log-softmax geometry"):
            audit_screen(self.a)

    def test_reject_corrupt_aggregates(self):
        tests = [
            ("profile", ["last"], 121, "profile window"),
            ("profile", ["training_throughput"], 500000, "rate mismatch"),
            ("profile", ["mean_gpu_busy"], 1.1, "utilization"),
            ("cost-profile-16384", ["estimated_per_gpu_matrix_tflops"], 10.0, "rate mismatch"),
            ("cost-profile-16384", ["sample_step"], 1, "identity"),
            ("execution-16384", ["workers", 1, "rank"], 0, "workers"),
            (
                "execution-16384",
                ["workers", 0, "logical_bytes", "gradients"],
                0,
                "model or optimizer",
            ),
            ("execution-16384", ["workers", 0, "matrix_flops"], 2, "worker sum"),
            (
                "execution-16384",
                ["workers", 0, "mass_audit", "coordinates"],
                1,
                "memory sample shape",
            ),
            ("execution-16384", ["total", "matrix_flops"], 1, "phase sum"),
            ("execution-16384", ["phases", "forward", "calls"], 9, "operator sum"),
            (
                "replay-16384",
                ["checks", 0, "loss_differences", "objective"],
                0.1,
                "nonzero replay",
            ),
            ("replay-16384", ["checks", 1, "values"], 101, "sample size"),
        ]
        for file, path, value, reason in tests:
            with self.subTest(file=file, path=path):
                receipts = synthetic()
                row = receipts[file]
                for i in path[:-1]:
                    row = row[i]
                row[path[-1]] = value
                write(self.a, receipts)
                with self.assertRaisesRegex(ValueError, reason):
                    audit_screen(self.a)

    def test_cli_has_no_training_imports_or_location_output(self):
        receipts = synthetic()
        receipts["profile"]["note"] = "do-not-emit"
        write(self.a, receipts)
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
        cmd = [
            sys.executable,
            "-S",
            "-m",
            "profile_audit",
            "--evidence",
            str(self.a),
            "--pointer",
            str(self.b),
        ]
        result = subprocess.run(
            cmd, cwd=self.tmp.name, env=env, capture_output=True, text=True, check=True
        )
        self.assertEqual(json.loads(result.stdout)["evidence"]["parameters"], 199635840)
        self.assertNotIn("do-not-emit", result.stdout)
        self.assertNotIn(self.tmp.name, result.stdout + result.stderr)
        (self.b / "profile.json").unlink()
        result = subprocess.run(cmd, cwd=self.tmp.name, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(self.tmp.name, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
