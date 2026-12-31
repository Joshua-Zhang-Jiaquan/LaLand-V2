"""Verified member boundaries from the registered constructed development packet only."""

from collections import Counter
import hashlib
import json
from pathlib import Path

RELEASE = "48e2eef6d7a2ee5e257f5d14064535de99a4c039ae50f07c92a72bc409c75fbb"
TOTAL = 524288
REMOTE = 61440
CROP = 65536
SHORT = 4096
TARGET = 256
LEVELS = (4096, 16384, 32768, 65536, 131072, 262144)
CLASSES = ("crossing", "local", "extends")
LANGUAGES = ("english", "chinese")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    require(path.is_file() and not path.is_symlink(), "missing or redirected file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, pin):
    require(path.is_file() and not path.is_symlink(), "missing or redirected file")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == pin, "metadata changed")
    return json.loads(data)


def describe(takes):
    require(
        takes and all(type(n) is int and n > 0 for n in takes) and sum(takes) == TOTAL,
        "invalid row members",
    )
    # Count targets with same-member evidence before the 4K crop. At most one
    # member can cross the crop start. A block starting exactly there is local.
    ends = 0
    beyond = 0
    for n in takes:
        start, ends = ends, ends + n
        if start < TOTAL - SHORT and ends > TOTAL - TARGET:
            beyond += ends - (TOTAL - TARGET)
    tail = takes[-1]
    kind = "crossing" if tail < TARGET else ("local" if tail <= SHORT else "extends")
    require(
        0 <= beyond <= TARGET
        and (kind == "crossing" or (beyond == TARGET) == (kind == "extends")),
        "wrong membership",
    )
    return dict(
        kind=kind,
        remote_targets=beyond,
        complete4=int(tail >= SHORT),
        complete65=int(tail >= CROP),
        members=len(takes),
        opportunities=[sum(n >= t + TARGET for n in takes) for t in LEVELS],
    )


def inventory(pilot):
    root = pilot / "long-dev"
    require(not root.is_symlink(), "wrong development root")
    meta = read(root / "release.json", RELEASE)
    require(meta["width"] == TOTAL and meta["count"] == 40, "wrong constructed shape")
    rows = read(root / "rows.json", meta["rows"])
    require(
        len(rows) == 40
        and Counter(row["domain"] for row in rows) == {"en": 20, "zh": 20}
        and all(
            row["task"] == "plain" and not row["answers"] and not row["annotations"]
            for row in rows
        ),
        "non-language rows",
    )
    groups = [
        [i for i, row in enumerate(rows) if row["domain"] == d] for d in ("en", "zh")
    ]
    labels = [describe([m["take"] for m in r["members"]]) for r in rows]
    return meta, rows, groups, labels


def summary(pilot):
    meta, _, groups, labels = inventory(pilot)
    out = {}
    for lang, ids in zip(LANGUAGES, groups, strict=True):
        x = [labels[i] for i in ids]
        out[lang] = dict(
            rows=len(x),
            **{k: sum(r["kind"] == k for r in x) for k in CLASSES},
            **{
                k: sum(r[k] for r in x)
                for k in ("complete4", "complete65", "remote_targets", "members")
            },
            opportunities={
                str(t): sum(r["opportunities"][j] for r in x)
                for j, t in enumerate(LEVELS)
            },
        )
    return dict(
        split="development",
        panel="constructed",
        release=RELEASE,
        metadata=meta["rows"],
        source=sha(Path(__file__)),
        suffix=TARGET,
        domains=out,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pilot", type=Path, required=True)
    print(json.dumps(summary(parser.parse_args().pilot), sort_keys=True, indent=2))
