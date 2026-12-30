"""Synthetic closures at the real schedule size. No input tokens or private roots."""

from types import SimpleNamespace

import pytest
import torch

from confirmation_ops import matrix_meter, work_totals as work
from confirmation_qualify import fixtures
from confirmation_qualify.tests.test_step import step
from confirmation_schedule.plan import Schedule
from confirmation_training import gates, runtime
from data import sha
from long_training import contract as c
from training import config, execution, train


def test_bf16_teacher_student_gradient_moments_and_meter():
    def run():
        recipe, model, targets = fixtures.models(torch.device("cpu"))
        opt = train.optimizer(model, False)
        return step(model, recipe, targets, opt, 1)

    baseline = run()
    with matrix_meter.Meter() as observer:
        measured = run()
    assert observer.total > 0
    # The original ATen observer and the light meter should be bitwise
    # identical. An uninstrumented BF16 backward can round a few entries
    # differently. Check all parameters, moments and gradients in both comparisons.
    table = {"all": {}}
    with execution.Ops(table, "all"):
        traced = run()
    for first, second, reference in zip(baseline, measured, traced, strict=True):
        torch.testing.assert_close(reference, second, rtol=0, atol=0)
        torch.testing.assert_close(first, second, rtol=0, atol=1e-10)


def write(path, obj):
    path.write_bytes(c.canonical(obj))


def synthetic(tmp_path):
    schedule = Schedule("confirmation", 42)
    run = SimpleNamespace(
        name="synthetic",
        schedule=schedule,
        binding={"synthetic": True},
        check_meta=lambda m: m["sha256"],
    )
    paths = gates.layout(tmp_path, run)
    for index in (0, 1, 2):
        paths.home(index).mkdir(parents=True)
    stage_replays = {}
    pending = bytearray()
    tokens = 0
    for i, (coord, addr) in enumerate(
        zip(config.STEPS, runtime.history(schedule, 11778), strict=True), 1
    ):
        index, width, batch = coord
        s = gates.Stage(work.stages.CAPS[index])
        tokens += width * batch
        home = paths.home(index)
        counts = matrix_meter.combine(
            [(j, i + j, j + 1 if i == s.replay else None) for j in range(8)], i == s.replay
        )
        row = dict(
            step=i,
            stage=index,
            width=width,
            batch=batch,
            tokens=tokens,
            hours=i / 8,
            matrix_work=counts,
            input_sha256=addr,
        )
        pending.extend(c.canonical(row) + b"\n")
        if i == s.replay:
            p = home / f"execution-{width}.json"
            rank = [dict(rank=j, matrix_flops=j + 1) for j in range(8)]
            ops = {"forward": {"aten.mm.float32": dict(calls=8, matrix_flops=36)}}
            total = execution.reduce_ops([dict(ops=ops)])["total"]
            write(
                p,
                dict(
                    step=i,
                    batch=batch,
                    width=width,
                    positions=width * batch,
                    world=8,
                    version=execution.VERSION,
                    operators=ops,
                    workers=rank,
                    total=total,
                ),
            )
            stage_replays[str(index)] = dict(step=i, input_sha256=addr, execution_sha256=sha(p))
            write(home / f"replay-{width}.json", stage_replays[str(index)])
        if i in (8834, *config.ENDS):
            if index < 2:
                (home / "training.jsonl").write_bytes(pending)
            ident = c.digest(i)
            write(
                home / f"step-{i:06d}.json",
                dict(step=i, tokens=tokens, hours=i / 8, sha256=ident, replays=stage_replays),
            )
            if index >= 2:
                with (home / "cost.jsonl").open("ab") as fp:
                    fp.write(
                        c.canonical(
                            dict(
                                step=i,
                                hours=i / 8 + 0.001,
                                event="restored",
                                checkpoint_sha256=ident,
                            )
                        )
                        + b"\n"
                    )
    paths.home(4).joinpath("training.jsonl").write_bytes(pending)
    inherited = config.ENDS[1] / 8
    write(paths.out / "plan-131072.json", dict(origin=dict(inherited_gpu_hours=inherited)))
    for width in work.stages.CAPS[2:]:
        s = gates.Stage(width)
        ledger = work.evidence.ledger(paths.out, s.last, c.digest(s.last), inherited)
        write(paths.out / f"boundary-{width}.json", dict(passed=True, ledger=ledger))
    return paths, run


def test_reconstruct_all_updates_and_replayed_passes(tmp_path):
    paths, run = synthetic(tmp_path)
    result = work.reviewed(paths, run, 8834)

    def total(n, k):
        return 4 * n * (n + 1) + 28 * n + 36 * k

    assert result["crossing"] == total(8834, 1)
    assert result["final"] == total(11778, 5)
    assert result["cost_trace"] == c.digest(result["proof"])
    assert result["proof"]["stages"][-1]["positions"] == 10**10
    assert len(result["proof"]["stages"]) == 5
    assert work.reviewed(paths, run, 11778)["crossing"] == result["final"]
    prefix = paths.parent65 / "training.jsonl"
    prefix.write_bytes(prefix.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed stage prefix"):
        work.reviewed(paths, run, 8834)
    native = paths.out / "execution-524288.json"
    native.write_bytes(native.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed sampled report"):
        work.reviewed(paths, run, 8834)
