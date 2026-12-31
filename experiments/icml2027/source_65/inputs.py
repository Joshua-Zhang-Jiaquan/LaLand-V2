"""Authenticate complete selected training rows. Read only metadata and those rows."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

from continuity import releases
from donor_65.members import sha, read, require
from .roster import HERE, WIDTH, DOMAINS, digest, inventory

PIN = "d704f8fbaebee2b9ed8565c5964eb8a38917e9ccc8a660ba50ed81ce20b1a32c"
BINS = ("4K", "16K_only", "earlier", "absent")


def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()


def last_aligned(history, pattern, end):
    """Most recent token-aligned start of a byte sequence ending by token end."""
    require(
        len(history) % 4 == len(pattern) % 4 == 0
        and pattern
        and 0 <= 4 * end <= len(history),
        "bad match boundary",
    )
    stop = end * 4
    while stop >= len(pattern):
        j = history.rfind(pattern, 0, stop)
        if j < 0:
            return -1
        if j % 4 == 0:
            return j // 4
        stop = j + len(pattern) - 1
    return -1


def region(start):
    if start < 0:
        return "absent"
    if start >= WIDTH - 4096:
        return "4K"
    if start >= WIDTH - 16384:
        return "16K_only"
    return "earlier"


def opportunity(history):
    require(len(history) == 4 * WIDTH, "incomplete crop")
    observed = []
    for cut in range(WIDTH - 256, WIDTH, 32):
        answer = history[4 * cut : 4 * (cut + 32)]
        cue = history[4 * (cut - 8) : 4 * (cut + 8)]
        a = region(last_aligned(history, answer, cut))
        b = region(last_aligned(history, cue, cut - 8))
        observed.append((a, b))
    return observed


def select(root):
    roster, positions = inventory(root)
    require(roster == read(HERE / "roster.json", PIN), "ordered inventory drift")
    packets = {s: (p, m) for s, _, p, m in releases(root) if s >= roster["first"]}
    docs = []
    controls = []
    for item in positions:
        folder, info = packets[item.start]
        file = folder / "tokens.u32"
        require(
            file.is_file()
            and not file.is_symlink()
            and info["dev"] is None
            and 0 <= item.row < info["count"]
            and item.width == info["width"]
            and info["tokens"] == item.token_file
            and file.stat().st_size == 4 * info["positions"]
            and 0 <= item.end - item.length <= item.begin < item.end <= item.width
            and item.end - item.begin == WIDTH,
            "source range changed",
        )
        with file.open("rb") as stream:
            stream.seek(4 * item.row * item.width)
            data = stream.read(4 * item.width)
        require(
            len(data) == 4 * item.width and fingerprint(data) == item.row_hash,
            "wrong training row",
        )
        crop = data[4 * item.begin : 4 * item.end]
        require(
            len(crop) == 4 * WIDTH
            and max(v for v, in struct.iter_unpack("<I", crop)) < 248070,
            "crop or vocabulary changed",
        )
        controls.append((fingerprint(crop), fingerprint(crop[-1024:])))
        docs.append(crop)
    require(
        all(len({x[i] for x in controls}) == len(docs) for i in range(2)),
        "duplicate crop or target",
    )
    repeats = [opportunity(x) for x in docs]

    def by_width(sequence, feature):
        counts = Counter(row[feature] for doc in sequence for row in doc)
        return {k: counts[k] for k in BINS}

    def totals(origin):
        items = [
            r
            for p, r in zip(positions, repeats, strict=True)
            if origin is None or p.domain == origin
        ]
        return dict(
            documents=len(items),
            blocks=len(items) * 8,
            continuation=by_width(items, 0),
            cue_and_target=by_width(items, 1),
        )

    report = dict(
        roster=PIN,
        source=digest([sha(Path(__file__)), sha(HERE / "SUPPORT.md")]),
        input_commitment=digest(controls),
        occurrence_commitment=digest(repeats),
        explicit_read_scope="complete signed training rows at selected indices",
        overall=totals(None),
        by_domain={k: totals(k) for k in DOMAINS},
    )
    return report, docs, repeats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--pilot", type=Path, required=True)
    print(json.dumps(select(cli.parse_args().pilot)[0], sort_keys=True, indent=2))
