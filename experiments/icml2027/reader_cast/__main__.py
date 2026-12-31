"""Dispatch through the verified historical reader in a fresh child."""

import argparse
from pathlib import Path

from historical_reader import launch

if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    launch(["-m", "reader_cast.run", "--root", str(parser.parse_args().root)])
