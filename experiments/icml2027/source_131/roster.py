"""Reconcile the complete candidate frame before any 131K target is accessed."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

from continuity import releases, rows
from donor_65.members import read, require, sha
from source_65 import roster as previous, inputs
from source_65.roster import digest, DOMAINS, totals

from . import FIRST, STEPS, LENGTH, MIN_LENGTH

HERE = Path(__file__).parent
FIELDS = ("doc", "prefix", "content", "row_hash")


def identities(crop):
    return {("parent", crop.start, crop.row), *((k, getattr(crop, k)) for k in FIELDS)}


def crop(c):
    require(
        c.start >= FIRST
        and c.width in (262144, 524288)
        and c.domain in DOMAINS
        and c.length >= MIN_LENGTH
        and 0 <= c.end - c.length < c.end - LENGTH < c.end <= c.width,
        "ineligible continuation",
    )
    address = f"source131-42/{c.start}/{c.row}/{c.member}"
    return replace(
        c,
        score=hashlib.sha256(address.encode("ascii")).hexdigest(),
        begin=c.end - LENGTH,
    )


def choose(candidates, earlier):
    """Reserve long parents, exclude earlier identities, deduplicate then pair."""
    seen = set()
    for x in earlier:
        seen.update(identities(x))
    reserved = {(c.start, c.row) for c in candidates if c.length >= 262144}
    viable = []
    reasons = Counter()
    for c in candidates:
        if (c.start, c.row) in reserved:
            reasons["reserved_long"] += 1
        elif identities(c) & seen:
            reasons["previous"] += 1
        else:
            viable.append(c)
    selected = []
    for domain in DOMAINS:
        keep = []
        for c in sorted(
            (c for c in viable if c.domain == domain), key=lambda c: c.score
        ):
            if identities(c) & seen:
                reasons["duplicate"] += 1
                continue
            seen.update(identities(c))
            keep.append(c)
        if len(keep) % 2:
            keep.pop()
            reasons["unpaired"] += 1
        selected.extend(keep)
    require(
        len(selected) + sum(reasons.values()) == len(candidates)
        and all(
            l.domain == r.domain
            for l, r in zip(selected[::2], selected[1::2], strict=True)
        ),
        "missing or invalid assignment",
    )
    return selected, dict(reasons)


def inventory(pilot):
    earlier, positions = previous.inventory(pilot)
    require(
        earlier == read(previous.HERE / "roster.json", inputs.PIN),
        "earlier panel must be replayed first",
    )
    candidates = []
    counts = Counter()
    plain = 0
    for start, steps, path, meta in releases(pilot):
        if start < FIRST:
            continue
        tasks = Counter()
        for i, row in enumerate(previous.ordered_rows(rows(path, meta))):
            tasks[row["task"]] += 1
            if row["task"] != "plain":
                continue
            plain += 1
            options = [
                crop(c)
                for c in previous.options(start, i, meta, row)
                if c.length >= MIN_LENGTH
            ]
            counts[str(meta["width"])] += bool(options)
            candidates.extend(options)
        require(
            tasks == meta["tasks"] and meta["count"] == 16 * steps,
            "changed release layout",
        )
    require(
        plain == 4608
        and counts == {"262144": 44, "524288": 45}
        and len(candidates) == 91,
        "continuity census mismatch",
    )
    selected, reasons = choose(candidates, positions)
    require(
        selected and len({x.score for x in selected}) == len(selected),
        "no distinct pair assignment",
    )
    return (
        dict(
            version="source-131-roster-v1",
            split="training",
            earliest_step=FIRST,
            panels=list(STEPS),
            length=LENGTH,
            min_member=MIN_LENGTH,
            seed=42,
            earlier=inputs.PIN,
            plain=plain,
            eligible_parents=dict(counts),
            eligible_members=totals(candidates),
            excluded=reasons,
            selected=totals(selected),
            pairs=len(selected) // 2,
            targets=256 * len(selected),
            origins={
                str(k): sum(c.width == k for c in selected) for k in (262144, 524288)
            },
            candidates=digest([asdict(c) for c in candidates]),
            ordered=digest([asdict(c) for c in selected]),
            implementation=digest(
                [
                    sha(p)
                    for p in (
                        HERE / "DESIGN.md",
                        HERE / "__init__.py",
                        Path(__file__),
                        Path(previous.__file__),
                        Path(releases.__code__.co_filename),
                    )
                ]
            ),
        ),
        selected,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--pilot", required=True, type=Path)
    print(json.dumps(inventory(p.parse_args().pilot)[0], sort_keys=True, indent=2))
