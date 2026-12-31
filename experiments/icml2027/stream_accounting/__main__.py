import argparse
import json
from pathlib import Path

from . import report


def main():
    parser = argparse.ArgumentParser(description="Verify the eight cycle-four execution samples")
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.results), sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
