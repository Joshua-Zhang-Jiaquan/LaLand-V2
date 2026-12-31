"""Score or replay the registered, already authorized late development panel."""

import argparse
import json
from pathlib import Path
import torch

from . import evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot", "private"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--receipt")
    torch.set_num_threads(1)
    print(
        json.dumps(
            evaluate(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
