import argparse
import json
from pathlib import Path

from . import report


def main():
    parser = argparse.ArgumentParser(description="Audit training metadata for same-member history")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.root), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
