"""Reconstruct the pilot in a fresh directory without touching the checkout."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPECTED = "477faa9f3af5e1aae411ec361816391988675d10e7b2f305be01946329958a7b"


def materialize(dest):
    files = {}
    for directory in (ROOT / "laland", HERE / "overlay" / "laland"):
        for pattern in ("*.py", "*.json", "hl.sh"):
            for path in directory.glob(pattern):
                files[path.name] = path
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    fingerprint = hashlib.sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if fingerprint != EXPECTED:
        raise ValueError(
            f"Unexpected trainer {fingerprint}. Use the checkout that published this pilot."
        )
    dest.mkdir()
    (dest / "laland").mkdir()
    for name, path in files.items():
        shutil.copy2(path, dest / "laland" / name)
    for name in ("scripts", "tests"):
        shutil.copytree(
            ROOT / name, dest / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(ROOT / name, dest / name)
    print(fingerprint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    materialize(parser.parse_args().destination)
