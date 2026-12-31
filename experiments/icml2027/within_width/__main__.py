"""Reconcile both public stops before comparing the logged development scores."""

import argparse
import json
import os
from pathlib import Path


def main():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    from .analysis import ENDS, evaluate

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True, choices=sorted(ENDS))
    result = evaluate(**vars(parser.parse_args()))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
