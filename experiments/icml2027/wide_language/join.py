"""Recover a complete four-reader observation after independently witnessed partial sets."""

import argparse
import json
from pathlib import Path
from .run import (
    ANCHORS,
    SAVES,
    COHORT,
    read,
    b,
    require,
    verified_boundaries,
    receipt,
    combine,
    digest,
)


def join(root, step, group, pairs):
    require(
        type(step) is int
        and step in SAVES
        and group in COHORT
        and len(pairs) == len(COHORT[group]),
        "missing checkpoint commitments",
    )
    seen = {}
    for a, (path, pin) in zip(COHORT[group], pairs, strict=True):
        require(b.pin(pin), "missing prior pin")
        v = read(Path(path), pin)
        require(v["arm"] == a and v["step"] == step, "misplaced witness")
        seen[a] = v
    bounds = verified_boundaries()
    x = {a: receipt(root, a, step, bounds, seen[a]) for a in seen}
    y = {a: receipt(root, a, ANCHORS[step], bounds) for a in seen}
    require(all(digest(x[a][0]) == digest(seen[a]) for a in seen), "changed prior")
    return combine(x, y, step)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--step", type=int, choices=sorted(SAVES), required=True)
    cli.add_argument("--group", choices=COHORT, required=True)
    cli.add_argument("--witness", dest="pairs", action="append", nargs=2, required=True)
    print(
        json.dumps(
            join(**vars(cli.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
