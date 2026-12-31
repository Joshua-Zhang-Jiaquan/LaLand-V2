import argparse
from pathlib import Path

from .evidence import verify


def main():
    parser = argparse.ArgumentParser(description="Verify a complete paired cap report", allow_abbrev=False)
    for name in ("summary", "private", "archive", "short", "long"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--receipt", required=True)
    verify(**vars(parser.parse_args()))
    print("Verified 68 paired estimates and intervals, direction counts, sign test, controls and decisions.")


if __name__ == "__main__":
    main()
