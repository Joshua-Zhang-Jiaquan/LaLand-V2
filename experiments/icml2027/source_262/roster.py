"""Check disjointness of the last two prospective training sources using metadata only."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import json

from continuity import releases, rows
from donor_65.members import read, require, sha
from source_65 import roster as early, inputs as first
from source_131 import roster as middle, inputs as second

HERE = Path(__file__).resolve().parent
DESIGN = "588500cf040ea5697c47abcef3a35a6b4a959cee1a537b0c59b7b5faadcad0ab"
SHORT = 262144
TARGETS = 256
KEEP = SHORT + TARGETS
FIRST = 11651


def geometry(length):
    require(type(length) is int and SHORT + 512 <= length <= 524288, "too little history")
    spare = length - SHORT
    tile = 4096 if spare >= 4096 else 256
    extension = max(4096 if tile == 4096 else 512, spare // (2 * tile) * tile)
    length_full = SHORT + extension
    available = 1 + (length - length_full) // TARGETS
    count = min(4, available)
    offsets = [j * (available - 1) // max(1, count - 1) for j in range(count)]
    require(
        1 <= len(set(offsets)) == count <= 4
        and length_full + offsets[-1] * TARGETS <= length
        and length_full > KEEP
        and length_full % TARGETS == 0,
        "window geometry",
    )
    return dict(full=length_full, short=SHORT, exchange=length_full - KEEP, offsets=offsets)


def eligibility(two, earlier):
    require(len(two) == 2, "expected two candidates")
    a, b = [middle.identities(x) for x in two]
    seen = set()
    for old in earlier:
        seen.update(middle.identities(old))
    reasons = dict(
        shared_identity=bool(a & b),
        earlier_overlap=bool((a | b) & seen),
        length_failure=min(c.length for c in two) < SHORT + 512,
    )
    return reasons


def inventory(pilot):
    require(sha(HERE / "DESIGN.md") == DESIGN, "design drift")
    old, previous = early.inventory(pilot)
    last, others = middle.inventory(pilot)
    require(
        old == read(early.HERE / "roster.json", first.PIN)
        and last == read(middle.HERE / "roster.json", second.ROSTER),
        "previous panel replay",
    )
    two, plain, count = [], 0, 0
    for start, steps, path, meta in releases(pilot):
        if start < FIRST:
            continue
        require(start == FIRST + count and meta["width"] == 524288, "unexpected packet")
        count += steps
        tasks = Counter()
        for idx, row in enumerate(early.ordered_rows(rows(path, meta))):
            tasks[row["task"]] += 1
            if row["task"] == "plain":
                plain += 1
                two.extend(c for c in early.options(start, idx, meta, row) if c.length > SHORT + TARGETS)
        require(tasks == meta["tasks"] and meta["count"] == 16 * steps, "task count drift")
    require(
        len(two) == 2 and plain == 1536 and count == 128
        and sum(c.length - SHORT - 1 for c in two) == 68056
        and sum((c.length - SHORT - 1) // TARGETS for c in two) == 264,
        "changed exposure census",
    )
    reasons = eligibility(two, previous + others)
    ok = not any(reasons.values())
    schedule = geometry(min(x.length for x in two)) if ok else None
    return dict(
        schema="two-training-sources-v1",
        study=DESIGN,
        program=sha(Path(__file__)),
        split="training",
        eligible_for_selection=False,
        steps=[11394, 11650],
        seed=42,
        earlier=[first.PIN, second.ROSTER],
        candidates=2,
        candidate_digest=early.digest([asdict(x) for x in two]),
        source_lengths=sorted(x.length for x in two),
        cross_domain=two[0].domain != two[1].domain,
        condition_failures=reasons,
        eligible=ok,
        windows=schedule,
        target_count=2 * TARGETS * len(schedule["offsets"]) if ok else 0,
    ), two


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pilot", type=Path, required=True)
    result, _ = inventory(parser.parse_args().pilot)
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
