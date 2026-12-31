"""Only the fixed historical-reader child may collect new measurements."""

import argparse
from pathlib import Path

from historical_reader import launch
from . import binding

if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    binding()
    launch(["-m", "cast_control.run", "--root", str(args.root)])
