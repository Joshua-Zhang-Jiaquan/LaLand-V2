"""Print the aggregate only after the numerical checks pass."""

import argparse
import json

from .measure import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-index", type=int)
    parser.add_argument("--size", choices=("tiny", "200m"), default="tiny")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    report = run(**vars(parser.parse_args()))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
