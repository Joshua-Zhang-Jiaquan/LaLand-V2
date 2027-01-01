from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

import frozen_pairs
import frozen_transfer
from .score import CAPTURE, measure


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--transfer", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result = measure(frozen_pairs.load(a.training, CAPTURE),
                         frozen_transfer.load(a.transfer, a.sha256), a.sha256)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
