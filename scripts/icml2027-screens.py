"""Decorate the unchanged Phase D table with development-only context."""
import argparse
from pathlib import Path
import sys

from analysis_dev.screen_table import render


ROOT = Path(__file__).resolve().parents[1] / "results/icml2027/screens"
NOTE = (
    "The [frozen S17 reader comparison](SHARED.md) tests one shared page pair. Its 363/512 "
    "outcome uses a post hoc ID reader and has no role in the training leaderboard."
)


def table(root):
    heading, body = render(root).split("\n\n", 1)
    return f"{heading}\n\n{NOTE}\n\n{body}"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    expected = table(ROOT)
    if cli.parse_args().check:
        if expected.encode() != (ROOT / "README.md").read_bytes():
            sys.exit("stale screen table")
    else:
        sys.stdout.write(expected)


if __name__ == "__main__":
    main()
