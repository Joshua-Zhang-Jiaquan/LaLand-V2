"""Combine local benchmark exports with optional pinned GSM8K test prompts."""

import argparse
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .curation import load_exclusions
from .data import checksum

GSM_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM_HASH = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def gsm8k():
    url = f"https://raw.githubusercontent.com/openai/grade-school-math/{GSM_REVISION}/grade_school_math/data/test.jsonl"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.jsonl"
        with urlopen(url, timeout=60) as response:
            path.write_bytes(response.read(2**20))
        if checksum(path) != GSM_HASH:
            raise ValueError("GSM8K test export checksum mismatch")
        return load_exclusions(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", nargs="*", type=Path)
    cli.add_argument(
        "--gsm8k", action="store_true", help="download pinned public GSM8K test questions"
    )
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    stems = set(gsm8k()) if args.gsm8k else set()
    for path in args.files:
        stems.update(load_exclusions(path))
    if not stems or args.out.suffix == ".jsonl":
        cli.error("provide evaluation data and a plain-text output path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        for stem in sorted(stems):
            print(stem, file=f)
    print(len(stems), "unique normalized exclusions")


if __name__ == "__main__":
    main()
