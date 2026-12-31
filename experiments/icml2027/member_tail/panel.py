"""A deterministic inventory of complete within-member crops in long-dev."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from donor_65.members import require, sha, inventory, LANGUAGES, RELEASE, TARGET, TOTAL

WIDTH = 16384
LIMIT = WIDTH + TARGET
SIZE = 24


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def entries(members):
    cut = 0
    for m in members:
        n = m["take"]
        require(type(n) is int and n > 0, "invalid take")
        cut += n
        if n >= LIMIT:
            yield cut - WIDTH, cut
    require(cut == TOTAL, "bad enclosing length")


def roster(pilot):
    meta, records, groups, _ = inventory(pilot)
    file = pilot / "long-dev/tokens.u32"
    require(
        sha(file) == meta["tokens"] and file.stat().st_size == 40 * TOTAL * 4,
        "wrong input packet",
    )
    parents, labels, docs = [], [], []
    existing = set()
    check_rows = []
    with file.open("rb") as f:
        for label, indices in zip(LANGUAGES, groups, strict=True):
            for idx in indices:
                f.seek(idx * TOTAL * 4)
                source = f.read(TOTAL * 4)
                row = records[idx]
                require(
                    len(source) == TOTAL * 4 and fingerprint(source) == row["hash"],
                    "row mismatch",
                )
                existing.add(fingerprint(source[-TARGET * 4 :]))
                for start, end in entries(row["members"]):
                    x = source[4 * start : 4 * end]
                    require(len(x) == 4 * WIDTH, "incomplete member")
                    docs.append(x)
                    labels.append(label)
                    parents.append(idx)
                    check_rows.append(
                        [idx, start, end, fingerprint(x), fingerprint(x[-4 * TARGET :])]
                    )
    require(
        len(docs) == SIZE and labels == ["english"] * 2 + ["chinese"] * 22,
        "changed cohort",
    )
    targets = {entry[-1] for entry in check_rows}
    require(
        len(targets) == SIZE and len({entry[3] for entry in check_rows}) == SIZE,
        "duplicate continuation",
    )
    ordered = fingerprint(json.dumps(check_rows, separators=(",", ":")).encode())
    summary = dict(
        source=RELEASE,
        width=WIDTH,
        minimum_member=LIMIT,
        targets=SIZE * TARGET,
        members=dict(Counter(labels)),
        parents_by_language={
            k: len({p for p, l in zip(parents, labels, strict=True) if l == k})
            for k in LANGUAGES
        },
        parent_rows=len(set(parents)),
        existing_tails=len(targets & existing),
        ordered_commitment=ordered,
        code=sha(Path(__file__)),
    )
    return summary, docs, parents


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pilot", type=Path, required=True)
    print(json.dumps(roster(parser.parse_args().pilot)[0], sort_keys=True, indent=2))
