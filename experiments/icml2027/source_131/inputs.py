"""Training inputs only. Never export the selected row IDs or crop contents."""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct

from continuity import releases
from donor_65.members import require, read, sha
from source_65.inputs import fingerprint, last_aligned

from . import FIRST, LENGTH, TARGETS, EXCHANGE, GUARD, SHORT
from .roster import DOMAINS, HERE, digest, inventory

ROSTER = "b2cc41eceeaae06b4a23d4561a00f0b371368a76321e3c639603d8ceff10fe9f"
BINS = ("exchanged", "buffer", "local", "absent")


def classify(j):
    if j < 0:
        return "absent"
    if j < EXCHANGE:
        return "exchanged"
    return "buffer" if j < LENGTH - SHORT else "local"


def repeats(raw):
    """Classify the most recent match by start. No pattern overlaps its query."""
    require(len(raw) == 4 * LENGTH, "wrong length")
    out = []
    for pos in range(LENGTH - TARGETS, LENGTH, 32):
        full = raw[pos * 4 : (pos + 32) * 4]
        cue = raw[(pos - 8) * 4 : (pos + 8) * 4]
        out.append(
            (
                classify(last_aligned(raw, full, pos)),
                classify(last_aligned(raw, cue, pos - 8)),
            )
        )
    return out


def member(path, info, c):
    token_file = path / "tokens.u32"
    require(
        c.start >= FIRST
        and info["dev"] is None
        and info["width"] == c.width
        and info["tokens"] == c.token_file
        and 0 <= c.row < info["count"]
        and 0 <= c.end - c.length <= c.begin - GUARD < c.begin < c.end <= c.width
        and c.end - c.begin == LENGTH
        and token_file.is_file()
        and not token_file.is_symlink()
        and token_file.stat().st_size == 4 * info["positions"],
        "unverified member",
    )
    with token_file.open("rb") as f:
        f.seek(c.row * c.width * 4)
        full = f.read(4 * c.width)
    require(len(full) == 4 * c.width and fingerprint(full) == c.row_hash, "changed row")
    buf = full[4 * c.begin : 4 * c.end]
    require(
        len(buf) == 4 * LENGTH
        and max(t for t, in struct.iter_unpack("<I", buf)) < 248070,
        "wrong crop or vocabulary",
    )
    return buf


def select(pilot):
    roster, sites = inventory(pilot)
    require(roster == read(HERE / "roster.json", ROSTER), "different assignment")
    known = {
        start: (path, meta)
        for start, _, path, meta in releases(pilot)
        if start >= FIRST
    }
    docs = [member(*known[c.start], c) for c in sites]
    ids = [(fingerprint(d), fingerprint(d[-4 * TARGETS :])) for d in docs]
    require(
        len(ids) == 72 and all(len({k[i] for k in ids}) == len(ids) for i in (0, 1)),
        "nonunique inputs or targets",
    )
    occurrences = [repeats(d) for d in docs]
    groups = [s.domain for s in sites]

    def describe(label):
        use = [
            v
            for v, g in zip(occurrences, groups, strict=True)
            if label is None or label == g
        ]
        choices = [v for doc in use for v in doc]
        counts = (
            [Counter(k) for k in zip(*choices, strict=True)]
            if choices
            else [Counter(), Counter()]
        )
        return dict(
            parents=len(use),
            blocks=len(choices),
            full={k: counts[0][k] for k in BINS},
            cue_and_target={k: counts[1][k] for k in BINS},
            both_absent=choices.count(("absent", "absent")),
        )

    report = dict(
        version="source-131-inputs-v1",
        split="training",
        roster=ROSTER,
        length=LENGTH,
        retained=LENGTH - EXCHANGE,
        min_distance=LENGTH - TARGETS - EXCHANGE + 1,
        all=describe(None),
        by_domain={g: describe(g) for g in DOMAINS},
        identities=digest(ids),
        repetitions=digest(occurrences),
        code=digest(
            [sha(Path(__file__)), sha(Path(last_aligned.__code__.co_filename))]
        ),
    )
    return report, docs, groups, occurrences


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--pilot", required=True, type=Path)
    print(json.dumps(select(p.parse_args().pilot)[0], sort_keys=True, indent=2))
