"""Read-only audit of private BF16 pilot artifacts. Emit aggregates only."""

import argparse
import json
import math
import sqlite3
from pathlib import Path

from compare import require
from decision import costs, pilot_prefix, read_interval


def checkpoint(path):
    import torch

    from laland.hl_checkpoint import loadfile, verify
    from laland.hl_config import digest
    from laland.hl_recovery import check_optimizer

    meta = verify(path, training=True)
    run = meta["run"]
    require(
        meta["step"] == run["horizon"] == 3815
        and run["world"] == 8
        and not run["layout"]["sharded"]
        and len(meta["files"]) == 10,
        "wrong checkpoint layout",
    )
    for rank in range(8):
        state = loadfile(path / f"rank-{rank}.pt")
        require(
            state["rank"] == rank
            and state["tokens"] == 3815 * 524288
            and state["cursor"] == 3815 * 128
            and state["scheduler"] == [3815, 3815],
            "wrong restore metadata",
        )
        for dev in ("cpu", "cuda"):
            rng = state["rng"][dev]
            require(
                rng.dtype == torch.uint8 and rng.ndim == 1 and rng.numel() and rng.is_contiguous(),
                "bad RNG payload",
            )
        check_optimizer(state, run, 3815, cuda=True)
    return {"manifest": digest(meta), "files": len(meta["files"]), "ranks": 8}


def ledger(path, rows):
    batches = {}
    with sqlite3.connect(path.resolve().as_uri() + "?immutable=1&mode=ro", uri=True) as db:
        for batch, src, positions, targets in db.execute(
            "select batch,src,positions,targets from exposure where batch>=954 and batch<3815"
        ):
            batch_sources = batches.setdefault(batch, {})
            require(src not in batch_sources, "duplicated source")
            batch_sources[src] = (positions, targets)
    require(len(batches) == len(rows) == 2861, "missing batch")
    for row in rows:
        sources = batches[row["step"] - 1]
        require(
            row["sources"] == {s: p for s, (p, _) in sources.items()}
            and row["active_targets"] == sum(t for _, t in sources.values()),
            "training log differs from frozen ledger",
        )
    return sum(row["active_targets"] for row in rows)


def capped(timing):
    control = timing["low"][-1]
    budget = control["gpu_hours"]
    earlier = [x for x in timing["hl"] if x["gpu_hours"] <= budget]
    later = [x for x in timing["hl"] if x["gpu_hours"] > budget]
    require(earlier and later, "budget is not bracketed")
    best = min(earlier, key=lambda x: x["ce"])
    return dict(
        low=control,
        hl_best_within_budget=best,
        hl_next=later[0],
        low_minus_hl=control["ce"] - best["ce"],
    )


def repeated(folder, rows, start, stop):
    tail = read_interval(folder, start, stop)
    keys = ("sources", "active_targets", "lr_L", "padding", "ce", "grad")
    counts = {k: sum(x[k] != rows[x["step"] - 955][k] for x in tail) for k in keys}
    return dict(
        updates=len(tail),
        mismatched_updates=counts,
        gpu_hours=math.fsum(x["wall_seconds"] for x in tail) * 8 / 3600,
    )


def audit(pilot, control, root, report):
    a, b = pilot_prefix(pilot, control, root / "l01")
    hl = root / "h02/iterative"
    low = root / "b03/low"
    first = root / "b01/low"
    middle = root / "b02/low"
    a += read_interval(root / "r01/iterative", 2000, 2120) + read_interval(hl, 2120, 3815)
    b += read_interval(first, 2000, 2250) + read_interval(middle, 2250, 3750)
    b += read_interval(low, 3750, 3815)
    timing = costs(a, b)
    require(timing == json.loads(report.read_text())["costs"], "published timing mismatch")
    targets = ledger(pilot / "store/ledger.sqlite", a)
    result = dict(
        matched_updates=len(a),
        active_targets=targets,
        budget=capped(timing),
        repeated=[repeated(first, b, 2250, 2499), repeated(middle, b, 3750, 3814)],
    )
    for name, folder, rows in (("hl", hl, a), ("low", low, b)):
        result[name] = checkpoint(folder / "step-00003815")
        for field in ("peak_board_estimate", "peak_reserved"):
            result[name][field + "_gib_2001_3815"] = max(x[field] for x in rows[1046:]) / 2**30
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("pilot", "control", "root", "report"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
