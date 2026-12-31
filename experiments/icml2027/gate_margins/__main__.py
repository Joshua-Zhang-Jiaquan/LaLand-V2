"""Read-only display of the last independently pinned, fully reconstructed gate."""

import argparse
import json
from pathlib import Path

from cycle_four_audit import gates
from data import sha
from . import WIDTHS, EXTRA, check, explain


def run(root, arm, step, registration, previous, chain):
    check(
        arm in gates.campaign.ROSTER
        and step in list(WIDTHS)[1:]
        and all(gates.is_hash(x) for x in (registration, previous, chain)),
        "unknown endpoint",
    )
    ticket = gates.read(
        gates._file(root / "locks" / gates.campaign.VERSION, registration + ".json")
    )
    path = root / "results" / gates.campaign.design(arm)["id"]
    check(path.resolve(strict=True) == path, "wrong results folder")
    names = {
        s: "canonical-8834.json" if s == 8834 else f"dev-{s}.json"
        for s in WIDTHS
        if s <= step
    }
    more = f"gate-131072-{step}.json"
    if step in EXTRA and (path / more).is_file():
        names["extra"] = more
    reports = {str(k): sha(gates._file(path, v)) for k, v in names.items()}
    proof = gates.audit(
        path, step, ticket=ticket, expected=registration, parent=previous
    )
    check(
        proof["arm"] == arm and proof["chain"] == chain and proof["through"] == step,
        "unverified gate",
    )
    values = {k: gates.read(gates._file(path, v)) for k, v in names.items()}
    check(
        reports == {str(k): sha(gates._file(path, v)) for k, v in names.items()},
        "changed report",
    )
    new = values.pop(step)
    extra = values.pop("extra", None)
    decision = explain(new, extra, values, proof["gates"][-1])
    return dict(
        arm=arm,
        registration=registration,
        previous=previous,
        chain=chain,
        split="development",
        seed=42,
        reports=reports,
        **decision,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    for k in ("arm", "registration", "previous", "chain"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--step", type=int, required=True)
    print(
        json.dumps(
            run(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
