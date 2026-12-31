"""Metadata only. No model, token files, held-out records or training mutation."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from continuity import releases, rows, spans
from donor_65.members import sha, require

HERE = Path(__file__).parent
WIDTH = 65536
DOMAINS = ("en", "zh", "math", "qa")
FIRST = 10883


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def rank(start, i, j):
    return hashlib.sha256(f"source65-42/{start}/{i}/{j}".encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Crop:
    score: str
    domain: str
    start: int
    row: int
    width: int
    member: int
    begin: int
    end: int
    length: int
    doc: str
    content: str
    prefix: str
    row_hash: str
    token_file: str


def options(start, index, info, row):
    width = info["width"]
    require(
        start >= FIRST
        and info["dev"] is None
        and width in (131072, 262144, 524288)
        and row["domain"] in DOMAINS
        and row["task"] == "plain"
        and row["answers"] == row["annotations"] == [],
        "ineligible training data",
    )
    lengths = spans(row, width)
    found = []
    end = 0
    for j, (item, n) in enumerate(zip(row["members"], lengths, strict=True)):
        end += n
        if n < WIDTH:
            continue
        require(
            type(item["doc"]) is str
            and item["doc"]
            and all(
                type(h) is str
                and len(h) == 64
                and all(c in "0123456789abcdef" for c in h)
                for h in (row["hash"], info["tokens"], item["hash"], item["prefix"])
            ),
            "invalid training provenance",
        )
        found.append(
            Crop(
                rank(start, index, j),
                row["domain"],
                start,
                index,
                width,
                j,
                end - WIDTH,
                end,
                n,
                item["doc"],
                item["hash"],
                item["prefix"],
                row["hash"],
                info["tokens"],
            )
        )
    return found


def choose(available):
    selected = []
    parents = set()
    for domain in DOMAINS:
        ordered = sorted(
            [entry for entry in available if entry.domain == domain],
            key=lambda c: c.score,
        )
        domain_rows = []
        for entry in ordered:
            key = (entry.start, entry.row)
            if key not in parents:
                parents.add(key)
                domain_rows.append(entry)
        selected.extend(domain_rows[: min(32, len(domain_rows) // 2 * 2)])
    for field in ("doc", "prefix", "content", "row_hash", "score"):
        require(
            len({getattr(c, field) for c in selected}) == len(selected),
            "duplicate " + field,
        )
    require(selected and len(selected) % 2 == 0, "empty or unpaired training cohort")
    return selected


def totals(entries):
    return {d: sum(c.domain == d for c in entries) for d in DOMAINS}


def ordered_rows(iterator):
    """The builder shuffles row order inside every complete 16-row update."""
    plain = 0
    n = 0
    for n, row in enumerate(iterator, 1):
        plain += int(row["task"] == "plain")
        if n % 16 == 0:
            require(plain == 12, "training layout mismatch")
            plain = 0
        yield row
    require(n > 0 and n % 16 == 0, "partial update")


def inventory(root):
    candidates = []
    count = 0
    packets = 0
    for start, steps, path, meta in releases(root):
        if start < FIRST:
            continue
        packets += 1
        tasks = Counter()
        for i, row in enumerate(ordered_rows(rows(path, meta))):
            task = row["task"]
            tasks[task] += 1
            if task == "plain":
                count += 1
                candidates.extend(options(start, i, meta, row))
        require(
            dict(tasks) == meta["tasks"] and meta["count"] == 16 * steps,
            "unexpected schedule",
        )
    require(count == 10752, "missing ordinary rows")
    selected = choose(candidates)
    distinct = {(c.start, c.row): c for c in candidates}
    payload = dict(
        version="source-65-training-v1",
        split="training",
        first=FIRST,
        panels=[8954, 10882],
        width=WIDTH,
        packets=packets,
        plain=count,
        candidate_members=totals(candidates),
        candidate_rows=totals(distinct.values()),
        selected=totals(selected),
        pairs=len(selected) // 2,
        targets=len(selected) * 256,
        stages={
            str(k): sum(c.width == k for c in selected)
            for k in (131072, 262144, 524288)
        },
        candidates=digest([asdict(c) for c in candidates]),
        ordered=digest([asdict(c) for c in selected]),
        implementation=digest(
            [
                sha(HERE / "DESIGN.md"),
                sha(Path(__file__)),
                sha(Path(releases.__code__.co_filename)),
            ]
        ),
    )
    return payload, selected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--pilot", type=Path, required=True)
    print(json.dumps(inventory(cli.parse_args().pilot)[0], sort_keys=True, indent=2))
