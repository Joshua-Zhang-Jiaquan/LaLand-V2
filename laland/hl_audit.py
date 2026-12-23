"""Shape-only audit. Count actual linear calls including repeated refiner projections."""

import argparse
import json
from collections import Counter
from contextlib import nullcontext
from unittest.mock import patch

import torch

from .hl_config import EXPECTED, SIZES, VARIANTS, identity, ownership, recipe, schedule
from .hl_model import Pair


def audit(c, length=256, variant="iterative", history=True):
    if length < 1:
        raise ValueError("Trace length")
    mac = Counter()

    def hook(name):
        def count(layer, args, out):
            mac[name] += out.numel() * layer.in_features

        return count

    # Meta tensors have no autocast device. Muir disables autocast for the FP32 scan.
    with torch.device("meta"), torch.no_grad(), patch("torch.autocast", return_value=nullcontext()):
        pair = Pair(c, variant, history).eval()
        counts = ownership(pair)
        if (
            c["size"] in EXPECTED
            and c == recipe(c["size"])
            and tuple(counts.values()) != EXPECTED[c["size"]]
        ):
            raise ValueError("Owner count drift")
        for name, module in pair.named_modules():
            if isinstance(module, torch.nn.Linear):
                group = (
                    "L"
                    if name.startswith("low.")
                    else "H"
                    if name.startswith("high.layers")
                    else "refiner"
                    if name.startswith("high.refiner")
                    else "interface"
                )
                module.register_forward_hook(hook(group))
        logits = pair(torch.zeros((1, length), dtype=torch.long))
        mac["head"] = logits.numel() * c["low"][0]
        refiner = sum(p.numel() for p in pair.high.refiner.parameters())
    return dict(
        family=c["family"],
        size=c["size"],
        variant=variant,
        history=pair.history,
        stride=c["stride"],
        rounds=c["rounds"],
        trace_length=length,
        source=identity(),
        owners=counts,
        total=sum(counts.values()),
        refiner=refiner,
        projection_macs_per_token=sum(mac.values()) / length,
        breakdown={k: v / length for k, v in mac.items()},
        schedule=schedule(c),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=SIZES, default="full")
    p.add_argument("--variant", choices=VARIANTS, default="iterative")
    p.add_argument("--no-history", action="store_true")
    p.add_argument("--trace-length", type=int, default=256)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--rounds", type=int, default=2)
    args = p.parse_args()
    print(
        json.dumps(
            audit(
                recipe(args.size, stride=args.stride, rounds=args.rounds),
                args.trace_length,
                args.variant,
                not args.no_history,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
