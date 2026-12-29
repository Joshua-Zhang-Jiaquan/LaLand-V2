"""Write aggregate CPU trace results to stdout. No corpus or checkpoint input."""

import argparse
import json
from pathlib import Path

import torch

from .projection import audit, require
from .trace import compare_head, compare_scores, shortcut, refiner


def synthetic():
    scores = compare_scores()
    head = compare_head()
    require(
        all(
            r["gradient_bit_differences"] == r["loss_bit_differences"] == 0
            for r in scores["methods"].values()
        )
    )
    require(all(not any(r.get("bit_differences", {}).values()) for r in head.values()))
    return dict(
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        device="cpu",
        score_trace=scores,
        projection_trace=head,
        local_state_trace=refiner(),
        discarded_shortcut=shortcut(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--screens",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "results/icml2027/screens",
    )
    p.add_argument("--synthetic-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    record = dict(
        schema="vocab-probe-v1",
        synthetic=synthetic(),
        candidate_h100_measured=False,
        selected_for_training=False,
    )
    if not args.synthetic_only:
        record["public_profiles"] = audit(args.screens)
    print(json.dumps(record, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
