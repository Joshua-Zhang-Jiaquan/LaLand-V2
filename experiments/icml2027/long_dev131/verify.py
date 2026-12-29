"""CPU replay and private stage projection. No optimizer step or data loader."""

import math
from pathlib import Path

from data import check, sha
from confirmation import stages
from long_training import contract as c, evidence as ev
from . import contract as t

FILES = ("plan.json", t.REPORT, "measurement.json", "aggregate.json")


def _meter(record, plan):
    check(
        set(record)
        == {"plan_sha256", "world", "precision", "backend", "device", "seconds", "memory"}
        and record["plan_sha256"] == c.digest(plan)
        and record["world"] == c.WORLD
        and record["precision"] == "bf16"
        and record["backend"] == "nccl"
        and "H100" in record["device"]
        and type(record["seconds"]) in (float, int)
        and math.isfinite(record["seconds"])
        and record["seconds"] > 0,
        "wrong measurement identity",
    )
    m = record["memory"]
    check(
        set(m)
        == {
            "reserved_gib",
            "allocated_gib",
            "board_gib",
            "peak_board_fraction",
            "mean_board_fraction",
            "mean_gpu_busy",
        }
        and all(ev.finite(v) for k, v in m.items() if k != "mean_gpu_busy")
        and 0 < m["allocated_gib"] <= m["reserved_gib"] <= m["board_gib"]
        and 0 < m["peak_board_fraction"] < ev.LIMIT
        and 0 < m["mean_board_fraction"] <= m["peak_board_fraction"] + 1e-12
        and (
            m["mean_gpu_busy"] is None
            or (ev.finite(m["mean_gpu_busy"]) and m["mean_gpu_busy"] <= 1)
        ),
        "unsafe or inconsistent evaluation memory",
    )
    return record["seconds"] * c.WORLD / 3600


def assess(ctx, report, measurement):
    """Use the two historical references of the frozen native 65K boundary."""
    hours = _meter(measurement, ctx.plan)
    reduced, links = t.checked_native(ctx.recipe, report, t.WIDTH)
    prev = ctx.boundary["development"]
    check(
        all(
            all(x[k] == y[k] for k in ("domain", "id", "suffix", "tokens", "bytes"))
            for x, y in zip(report["constructed"], prev["constructed"], strict=True)
        )
        and links["bindings"] == prev["linked"]["bindings"],
        "changed 65K to 131K development suffixes",
    )
    gate = stages._gate(report, t.WIDTH, ctx.refs)
    # The 65K report remains immutable with promotion=false. This separate,
    # computed projection is for confirmation.stages only, never a launch flag.
    joint = {k: v for k, v in prev.items() if k not in ("gate_65536", "requires_131072")}
    joint["promotion"] = gate["passed"]
    derived = dict(ctx.boundary, development=joint, check_131072=report)
    summary = dict(
        protocol=t.VERSION,
        split="development",
        span=t.WIDTH,
        step=c.LAST,
        positions=c.TOKENS[c.LAST],
        references=[128, c.BASE],
        passed=gate["passed"],
        promotion=False,
        review_required=True,
        gate=gate,
        decoder=reduced["decoder"],
        region_metric=reduced["region_metric"],
        family=reduced.get("family"),
        domains=reduced["domains"],
        metrics=reduced["metrics"],
        linked=links["overall"],
        natural_documents=len(reduced["rows"]),
        constructed_streams=len(reduced["constructed"]),
        trials=len(reduced["trials"]),
        evaluation_gpu_hours=hours,
        peak_board_fraction=measurement["memory"]["peak_board_fraction"],
    )
    return dict(
        report=report,
        passed=gate["passed"],
        previous_hours=ctx.plan["previous_hours"],
        evaluation_gpu_hours=hours,
        qualification_sha256=ctx.plan["qualification_sha256"],
        continuation_sha256=ctx.plan["continuation_sha256"],
        plan_sha256=c.digest(ctx.plan),
        summary=summary,
        stage_prefix=dict(step128=ctx.refs[0], stages=[ctx.previous, derived]),
    )


def save_new(path, record):
    with Path(path).open("xb") as f:
        f.write(c.canonical(record))
    pin = c.digest(record)
    check(c.checked_plan(path, pin) == record, "readback mismatch")
    return pin


def publish(out, ctx, report, measurement):
    result = assess(ctx, report, measurement)
    objects = (ctx.plan, report, measurement, result["summary"])
    files = {name: save_new(out / name, obj) for name, obj in zip(FILES, objects, strict=True)}
    receipt = dict(protocol=t.VERSION, checkpoint_sha256=ctx.plan["checkpoint_sha256"], files=files)
    return save_new(out / "complete.json", receipt)


def replay(
    parent16: Path, out65: Path, out131: Path, *, expected_sha256: str, checkpoint_sha256: str
):
    """Reconstruct the private result from independently authenticated local receipts.

    This function grants no authority to continue. Keep the raw report and stage
    projection private. Only the aggregate summary is eligible for publication review.
    """
    out = Path(out131)
    receipt = c.checked_plan(t._regular(out, "complete.json"), expected_sha256)
    check(
        c.is_hash(checkpoint_sha256)
        and receipt["protocol"] == t.VERSION
        and receipt["checkpoint_sha256"] == checkpoint_sha256
        and set(receipt["files"]) == set(FILES),
        "different checkpoint or incomplete replay inventory",
    )
    plan, report, measurement, summary = [
        c.checked_plan(t._regular(out, name), receipt["files"][name]) for name in FILES
    ]
    check(plan["checkpoint_sha256"] == checkpoint_sha256, "changed measurement checkpoint")
    ctx = t.checked(parent16, out65, plan)
    result = assess(ctx, report, measurement)
    check(result["summary"] == summary, "changed independent aggregate")
    return result
