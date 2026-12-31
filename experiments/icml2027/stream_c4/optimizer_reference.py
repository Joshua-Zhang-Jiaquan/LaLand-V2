"""Recover the actual label counts, clipping regime and unrounded objective fingerprints."""

import argparse
import itertools
import json
from math import fsum, isfinite, isclose
from pathlib import Path
from statistics import median

from cycle_four import replay
from donor_65.members import require, sha
from window_gain import digest
from . import optimizer as opt, optimizer_material as material
from .optimizer_plan import shape, pin


def layout(recipe, rows):
    schedule = []
    for step in range(opt.START + 1, opt.END + 1):
        first, _ = opt.indices(step)
        batch, roles = shape(first, step, rows[first])
        schedule.append(
            dict(
                step=step,
                answer_count=batch.labels,
                lr=recipe.lr(step, replay.TOKENS[step]),
                roles=roles,
            )
        )
    return schedule


def loss(row, expected):
    r = opt.loss_record(row)
    require(
        row["step"] == expected["step"]
        and type(row["step"]) is int
        and r["lr"] == expected["lr"]
        and r["answer_count"] == expected["answer_count"]
        and r["width"] == opt.SIZE
        and r["batch"] == opt.BATCH
        and r["packed"] is None
        and r["router"] == r["state_loss"] == 0
        and all(
            type(r[k]) in (float, int) and isfinite(r[k]) for k in r if k != "packed"
        )
        and r["grad"] > 0
        and r["denoise"] >= 0
        and r["answers"] >= 0
        and isclose(
            r["objective"],
            0.95 * r["denoise"] + 0.05 * r["answers"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        ),
        "invalid F2 objective",
    )
    return digest(r)


def summary(rows):
    norms = [r["grad"] for r in rows]
    seconds = fsum(r["seconds"] for r in rows)
    require(seconds > 0 and isfinite(seconds), "invalid elapsed time")
    return dict(
        first=rows[0]["step"],
        last=rows[-1]["step"],
        updates=len(rows),
        clipped=sum(g > 1 for g in norms),
        min_norm=min(norms),
        median_norm=median(norms),
        max_norm=max(norms),
        seconds=seconds,
        positions_per_second=len(rows) * opt.POSITIONS / seconds,
        linked_positions=sum(r["answer_count"] for r in rows),
        losses=digest([opt.loss_record(r) for r in rows]),
    )


def historical(root, pilot):
    plan, path, _, recipe, packets = pin(root, pilot)
    material.source(plan)
    schedule = layout(
        recipe,
        {p: list(material.plan.rows(x, info)) for p, (x, info, _) in packets.items()},
    )
    with (path.parent / "training.jsonl").open("rb") as stream:
        rows = [json.loads(r) for r in itertools.islice(stream, opt.START, opt.END)]
    for expected, row in zip(schedule, rows, strict=True):
        require(
            row["stage"] == 1
            and row["tokens"] == replay.TOKENS[expected["step"]]
            and row["seconds"] > 0
            and isclose(
                row["seconds"] * row["throughput"], opt.POSITIONS, rel_tol=1e-12
            ),
            "unexpected historical cursor or duration",
        )
        loss(row, expected)
    require(
        len(rows) == 120 and min(row["grad"] for row in rows[:2]) > 1,
        "first two updates must exercise clipping",
    )
    return dict(
        version="original-streamed-65k-optimizer-v1",
        split="training",
        plan=material.PIN,
        sequence=digest(schedule),
        records=digest(rows),
        code=sha(Path(__file__)),
        verification=summary(rows[:2]),
        warmup=summary(rows[:20]),
        timed=summary(rows[20:]),
        all=summary(rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        p.add_argument("--" + name, required=True, type=Path)
    print(
        json.dumps(
            historical(**vars(p.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
