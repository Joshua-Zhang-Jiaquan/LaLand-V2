"""Read complete pinned archives. No checkpoint inference or row-level outputs."""

import argparse
import json
from pathlib import Path

from source_131_verify import _read, trajectory
from . import evaluate, require, signature, policy, describe

HERE = Path(__file__).resolve().parent
DESIGN = "1a72f40d70d4a65aa989debadfcaee63d3695a2bdfad725986635fde8e614fef"


def run(private, reports, pins, receipts):
    require(
        signature(HERE / "DESIGN.md") == DESIGN
        and len(private) == len(reports) == len(pins) == len(receipts)
        and len(pins) in (1, 2),
        "expect baseline or both stages",
    )
    args = list(zip(private, reports, pins, receipts, strict=True))
    if len(args) == 2:
        trajectory(*args)
    records = {}
    samples = []
    for step, cmd in zip((10882, 11394)[: len(pins)], args, strict=True):
        report, scores = _read(*cmd)
        require(report["binding"]["step"] == step, "incorrect checkpoint order")
        result, draws = evaluate(scores)
        samples.append(draws)
        records[str(step)] = dict(
            conditions=result, rule=policy(result["native_2"]["contrasts"])
        )
    changes = None
    if len(samples) == 2:
        before, after = samples
        changes = {
            arm: describe({k: x - before[arm][k] for k, x in group.items()})
            for arm, group in after.items()
        }
    return dict(
        design=DESIGN,
        code={f: signature(HERE / f) for f in ("__main__.py", "__init__.py")},
        reports=pins,
        receipts=receipts,
        split="training",
        seed=42,
        draws=10000,
        pairs=36,
        parents=72,
        targets=18432,
        endpoint=11394,
        records=records,
        change=changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("private", "reports", "pins", "receipts"):
        p.add_argument(
            "--" + name,
            nargs="+",
            required=True,
            type=Path if name in ("private", "reports") else str,
        )
    print(
        json.dumps(
            run(**vars(p.parse_args())), allow_nan=False, sort_keys=True, indent=2
        )
    )
