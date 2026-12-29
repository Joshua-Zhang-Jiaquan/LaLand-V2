"""Synthetic aggregate fixtures exercise the verifier without CUDA."""

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import architecture
import pytest
import torch

from long_probe import qualify, runner, schema as s


def interval(i):
    return dict(
        max_wall_ms=i + 2.0,
        max_forward_ms=1.0,
        max_backward_ms=i + 0.9,
        max_allocated_bytes=1000 + i,
        max_extra_bytes=300 + i,
        max_reserved_bytes=1280,
    )


def make_report(pin):
    stack = dict(
        torch="2.9.0+cu128",
        cuda="12.8",
        device="H100",
        capability=[9, 0],
        memory_bytes=80 * 2**30,
    )
    rows = {k: {"stats": dict.fromkeys(v, 0)} for k, v in s.checks().items()}
    for name in s.CORRECTION:
        rows["correction-" + name]["stats"]["sum_coordinates"] = s.WORLD * 128
    for q, k in s.DENSE:
        rows[f"dense-{q}-{k}"]["stats"].update(s.expected_dense(q, k))
    for c in s.GRID:
        for method in s.METHODS:
            row = rows[f"kv-{c.name}-{method}"]
            row["stats"].update(s.expected_kv(c))
            row["intervals"] = [interval(i) for i in range(s.REPEATS)]
    return runner.report_for(rows, pin, stack)


def test_totals_ratios_and_observations():
    pin = "a" * 64
    report = make_report(pin)
    derived = s.verify(report, pin)
    assert len(derived["checks"]) == 33 and all(derived["checks"].values())
    assert not derived["training_authorized"] and not derived["full_model_performance_measured"]
    assert s.expected_dense(3, 9)["sum_forward_flops"] == (7 + 8 + 9) * 640 * 4 * s.WORLD
    assert s.expected_kv(s.GRID[-1])["sum_gradient_values"] == 2 * 128 * 65536 * s.WORLD
    assert s.expected_kv(s.GRID[-1])["sum_output_values"] == 2 * 128 * 2048 * 48 * s.WORLD
    key = "kv-prior-grouped"
    rows = report["records"]
    rows[key]["stats"]["sum_gradient_diff"] = 1
    rows[key]["stats"]["max_gradient_abs"] = 1
    for t in rows[key]["intervals"]:
        t["max_wall_ms"] *= 2
    rows["correction-adversarial"]["stats"].update(sum_flagged=3, sum_nonpositive=1)
    rows["dense-4096-8192"]["stats"]["sum_native_conflict"] = s.WORLD
    report = runner.report_for(rows, pin, report["stack"])
    assert report["status"] == "complete"
    d = s.verify(report, pin)
    assert not d["checks"][key] and not d["checks"]["correction-adversarial"]
    assert not d["diagnostics"]["dense-4096-8192-native-constructor"]
    assert d["checks"]["dense-4096-8192"]
    m = d["measurements"][key]
    assert m["max_wall_ms"] == 8 and m["worst_wall_ms"] == 12
    assert m["wall_ratio_to_original"] == 2 and m["extra_bytes_ratio_to_original"] == 1
    assert "failures" in d and not d["failures"]


def test_reject_aggregate_mutations():
    pin = "b" * 64
    report = make_report(pin)
    for mutate in (
        lambda r: r["derived"].update(training_authorized=True),
        lambda r: r["plan"].update(max_width=524288),
        lambda r: r["stack"].update(device="A100"),
        lambda r: r["records"].pop("prefix-indexed-ar"),
        lambda r: r["records"]["correction-decay"]["stats"].update(sum_coordinates=1),
        lambda r: r["records"]["kv-prior-original"]["stats"].update(sum_output_values=1),
        lambda r: r["records"]["kv-shared-sparse"]["intervals"].pop(),
        lambda r: r["records"]["kv-shared-sparse"]["intervals"][0].update(max_allocated_bytes=1),
        lambda r: r["records"]["kv-replay-grouped"]["stats"].update(
            max_gradient_abs=float("nan")
        ),
        lambda r: r["records"]["kv-replay-grouped"]["stats"].update(sum_forward_diff=True),
        lambda r: r["records"]["kv-replay-grouped"]["stats"].update(raw_ids=[]),
        lambda r: r.update(status="incomplete"),
        lambda r: r.update(source_sha256="1" * 64),
    ):
        trial = copy.deepcopy(report)
        mutate(trial)
        with pytest.raises(ValueError):
            s.verify(trial, pin)


def test_rank_reduction_and_partial_receipt():
    mixed = s.reduce_rows(
        [dict(sum_cells=i, max_time=i + 1) for i in range(8)], ("sum_cells", "max_time")
    )
    assert mixed == dict(sum_cells=28, max_time=8)
    failure = runner.attempt(
        lambda: {},
        (),
        lambda: None,
        lambda own: [own] * 6 + [("runtime", None), ("invalid", None)],
    )
    assert failure == dict(error="runtime", failed_ranks=2)
    pin = "c" * 64
    report = make_report(pin)
    report["records"]["kv-hot-page-original"] = failure
    report = runner.report_for(report["records"], pin, report["stack"])
    assert report["status"] == "incomplete"
    d = s.verify(report, pin)
    assert len(d["failures"]) == 1
    assert "wall_ratio_to_original" not in d["measurements"]["kv-hot-page-grouped"]


def test_synchronized_protocol_counts():
    events = []

    def collect(fn, fields):
        return runner.attempt(fn, fields, lambda: None, lambda own: [own] * s.WORLD)

    class Fake:
        def validate(self, method):
            return dict.fromkeys(s.KV_FIELDS, 0)

    def clock(work, method):
        events.append("time")
        return interval(events.count("time"))

    row = runner.profile(
        Fake(), "sparse", collect, lambda: events.append("barrier"), lambda: {}, clock
    )
    assert events == ["barrier", "time"] * (s.WARMUP + s.REPEATS)
    assert row["intervals"] == [interval(i + 1) for i in range(s.WARMUP, s.WARMUP + s.REPEATS)]

    def oom(*args):
        raise torch.cuda.OutOfMemoryError("internal string")

    err = runner.profile(Fake(), "sparse", collect, lambda: None, lambda: {}, oom)
    assert err == dict(error="out_of_memory", failed_ranks=8)


@pytest.fixture
def isolated(tmp_path):
    # A merged source tree is used only for this test. Nothing is written to the
    # source checkout and the launcher has no external import fallback.
    root = tmp_path.resolve() / "approved"
    local = Path(qualify.__file__).resolve().parents[3]
    upstream = Path(architecture.__file__).resolve().parents[3]
    for name in qualify.FILES:
        assert name.endswith(".py") and "/tests/" not in name
        assert name.startswith(("experiments/icml2027/", "experiments/hl-block200/"))
        owner = local if "/long_probe/" in name or "/long_audit/" in name else upstream
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes((owner / name).read_bytes())
    cli = root / "experiments/icml2027/long_probe/qualify.py"

    def launch(*args, expr=None):
        cmd = [sys.executable, "-I", "-B"]
        cmd += ["-c", expr] if expr else []
        cmd += [str(cli), *map(str, args)]
        return subprocess.run(
            cmd,
            text=True,
            cwd=tmp_path,
            capture_output=True,
            timeout=60,
            env={
                **os.environ,
                "PYTHONPATH": str(tmp_path),
                "CUDA_VISIBLE_DEVICES": "",
                "WORLD_SIZE": "1",
            },
        )

    return root, launch


def test_isolation_and_receipt_verification(isolated, tmp_path):
    root, launch = isolated
    (tmp_path / "architecture.py").write_text('raise AssertionError("wrong tree")\n')
    # Fail if an unapproved training worker were ever imported.
    (root / "experiments/icml2027/training/train.py").write_text(
        'raise AssertionError("worker")\n'
    )
    first = launch("--print-source-sha256")
    assert first.returncode == 0
    pin = first.stdout.strip()
    assert len(pin) == 64 and pin == qualify.source(root)[0]
    (root / "experiments/icml2027/long_probe/README.md").write_text("outside the digest")
    assert launch("--print-source-sha256").stdout.strip() == pin
    assert launch("--source-sha256", pin, "--out", tmp_path / "run").returncode == 1
    assert launch("--data", "dummy", "--out", tmp_path / "run").returncode == 2
    assert launch("--source-sha256", pin, "--out", root / "bad").returncode == 1
    assert not (tmp_path / "run").exists()
    # Import the entire exact runtime closure under the no-PYTHONPATH bootstrap.
    expr = """
import sys, pathlib, runpy
d=runpy.run_path(sys.argv[1])
_, modules=d["source"](pathlib.Path(sys.argv[1]).parents[3])
sys.meta_path.insert(0,d["Pinned"](modules))
from long_probe import runner, checks
import torch
assert checks.dense(32,64,111,torch.device("cpu"))["max_future_abs"]==0
try:
    import training.train
except ModuleNotFoundError:
    print('blocked')
"""
    check = launch(expr=expr)
    assert check.returncode == 0, check.stderr
    assert check.stdout.strip() == "blocked"
    receipt = make_report(pin)
    sha = runner.publish(tmp_path, receipt)
    out = tmp_path / "summary.json"
    assert sha == hashlib.sha256(out.read_bytes()).hexdigest()

    def verify():
        return launch("--source-sha256", pin, "--verify-summary", out, "--summary-sha256", sha)

    ok = verify()
    assert ok.returncode == 0 and json.loads(ok.stdout)["verified"]
    out.write_bytes(out.read_bytes() + b" ")
    assert verify().returncode == 1
    out.write_bytes(out.read_bytes()[:-1])
    file = root / "experiments/icml2027/architecture/memory.py"
    file.write_text(file.read_text() + "\n")
    assert launch("--print-source-sha256").stdout.strip() != pin
    assert verify().returncode == 1
    file.unlink()
    file.symlink_to(root / "experiments/icml2027/training/train.py")
    assert launch("--print-source-sha256").returncode == 1


def _gloo_worker(rank, url):
    """Only the gathering protocol runs here. No CUDA setup or entry point."""
    from datetime import timedelta
    import torch.distributed as dist

    s.WORLD = 2
    dist.init_process_group(
        "gloo", init_method=url, world_size=2, rank=rank, timeout=timedelta(seconds=30)
    )
    try:

        def local():
            if rank == 1:
                raise NotImplementedError("private reason")
            return {}

        first = runner.attempt(local, (), lambda: None)
        assert first == dict(error="unsupported", failed_ranks=1)
        dist.barrier()
        second = runner.attempt(
            lambda: dict(sum_count=rank + 1, max_count=rank + 1),
            ("sum_count", "max_count"),
            lambda: None,
        )
        assert second == dict(stats=dict(sum_count=3, max_count=2))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_gloo_failure_and_recovery(tmp_path):
    torch.multiprocessing.spawn(
        _gloo_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True
    )
