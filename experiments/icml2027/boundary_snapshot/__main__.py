import argparse
import json
from pathlib import Path
from . import STOPS, inspect

if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--step", type=int, required=True, choices=sorted(STOPS))
    p.add_argument("--arm", required=True)
    p.add_argument("--expected", required=True)
    print(
        json.dumps(
            inspect(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
