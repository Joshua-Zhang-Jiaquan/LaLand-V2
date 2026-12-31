"""Compare sparse and dense greedy decisions on synthetic IDs using one pinned F2."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from donor_65 import run as parent
from dual_greedy import check
from .diagnostic import compare

SHA = "91310f6eb6d88a54615ec5cfb73842962d868912c7b8f1d82a1c7d05d8003234"


def run(root):
    check(torch.get_num_threads() == 1, "use one CPU thread")
    path = root / "results/iterative-v4-f2-s42/step-010882.pt"
    net, info = parent.load(path, SHA, 65536)
    check(
        (info["cycle"], info["arm"], info["seed"], info["step"]) == (4, "F2", 42, 10882)
        and info["checkpoint"] == SHA,
        "wrong checkpoint",
    )
    records = []
    for precision in ("fp32", "bf16"):
        with torch.no_grad(), torch.autocast(
            "cpu", dtype=torch.bfloat16, enabled=precision == "bf16", cache_enabled=False
        ):
            for count in (1, 2):
                records.append(dict(precision=precision, **compare(net, count)))
    check(
        all(
            r["lookups"] == r["emissions"] == 12
            and r["forced"] == 2
            and r["generated"] == 10
            and r["logits"] == 12 * 248070
            and r["decode_queries"] == 2 * r["queries"]
            and r["peak_candidates"] <= 37
            for r in records
        ),
        "unexpected vocabulary, support or work",
    )
    return dict(
        cycle=4,
        step=10882,
        seed=42,
        arm="F2",
        checkpoint=SHA,
        device="cpu",
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        inputs="synthetic IDs",
        eligible_for_selection=False,
        results=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.root), allow_nan=False, indent=2, sort_keys=True))
