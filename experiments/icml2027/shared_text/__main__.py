"""Unsealed paired 4K development panel. Output contains aggregates only."""

import argparse
import json
from pathlib import Path

import torch
from iterative.comparison import MODEL
from qwen4b import PRIMARY, BASE

from . import texts, check
from .score import score_reader, score_reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "primary", "base"):
        p.add_argument("--" + key, type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", choices=[PRIMARY, BASE, MODEL])
    group.add_argument("--checkpoint", type=Path)
    p.add_argument("--expected")
    args = p.parse_args()
    check(
        bool(args.expected) == bool(args.checkpoint),
        "need an independent reader digest",
    )
    torch.set_num_threads(1)
    subset = texts(args.pilot, args.primary, args.base)
    if args.model:
        folder = args.primary if args.model == PRIMARY else args.base
        result = score_reference(subset, folder, args.model)
    else:
        result = score_reader(subset, args.checkpoint, args.expected)
    result.update(
        split="development", precision="cpu-bf16", torch=str(torch.__version__)
    )
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
