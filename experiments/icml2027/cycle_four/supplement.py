"""Extend only the existing 256 development documents, by one verified block of 256 IDs."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from data import PANEL, check

RELEASE = "83576543e068487c27fa45ea2df37916eb744a86ac3fadcbb373b65c4f5afbd3"
SUPPLEMENT = "2b2b8804a39b9fafef3d5cbd417344a641a0e277f7bec3c3a6cc9c5af4a4da73"
DOMAINS = ("english", "chinese", "math", "qa")
SHORT = 0xFFFFFFFF
NAME = "continuations.u32"


def _verified(raw, expected):
    check(hashlib.sha256(raw).hexdigest() == expected, "development file digest mismatch")
    return raw


def derive(root):
    """Verify full source hashes and equality to the earlier panel before taking new IDs."""
    folder = root.parent / "hl-round2" / "panel"
    release = json.loads(_verified((folder / "release.json").read_bytes(), RELEASE))
    check(
        release["split"] == "dev" and release["documents"] == 256 and release["sha256"] == PANEL,
        "incorrect panel release",
    )
    rows = json.loads(_verified((folder / "private.json").read_bytes(), release["private"]))
    panel = _verified((folder / "panel.u32").read_bytes(), PANEL)
    check(len(panel) == 256 * 16896 * 4 and len(rows) == 256, "incomplete development panel")
    result = np.full((256, 256), SHORT, dtype="<u4")
    for i, record in enumerate(rows):
        start, length = record["offset"], record["length"]
        check(
            record["domain"] == DOMAINS[i // 64]
            and type(start) is type(length) is int
            and start >= 0
            and 16896 <= length <= 131072,
            "invalid source record",
        )
        # Unbuffered bounded reads. Never scan the rest of a source shard.
        with open(record["path"], "rb", buffering=0) as source:
            source.seek(start * 4)
            raw = _verified(source.read(length * 4), record["content"])
        stride = 16896 * 4
        check(
            len(raw) == length * 4 and raw[:stride] == panel[i * stride : (i + 1) * stride],
            "source does not match the development prefix",
        )
        if length >= 17152:
            result[i] = np.frombuffer(raw, dtype="<u4", count=256, offset=stride)
    return _verified(result.tobytes(), SUPPLEMENT)


def load(root):
    folder = root.parent / "hl-round4"
    path = folder / NAME
    check(not folder.is_symlink() and not path.is_symlink(), "linked development path")
    raw = _verified(path.read_bytes(), SUPPLEMENT)
    return np.frombuffer(raw, dtype="<u4").reshape(4, 64, 256)


def stage(root):
    """An existing supplement may be verified, never overwritten or repaired in place."""
    folder = root.parent / "hl-round4"
    if not folder.exists():
        raw = derive(root)
        folder.mkdir(mode=0o700)
        fd = os.open(folder / NAME, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fp:
            fp.write(raw)
            fp.flush()
            os.fsync(fp.fileno())
    load(root)
    return SUPPLEMENT


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, type=Path)
    args = parser.parse_args()
    print(stage(args.pilot.resolve(strict=True)))
