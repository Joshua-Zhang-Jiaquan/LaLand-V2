"""Audit original screen timers before any finalist continuation."""

import json
from pathlib import Path
import argparse
from analysis_dev.screens import verify_screen
from campaign.matrix import catalog
from ops.controller import read, save, digest, require
from ops.report import history
from confirmation_ops.ledger import complete
from .clock import split

SLOTS = {
    "stack": (17, 27),
    "hl": (17, 21, 25, 26),
    "masked": (17, 21, 27, 28),
    "all": (17, 21, 25, 26, 27, 28, 29, 30),
}


def collect(private, group):
    records = []
    for label, arch in catalog("17-lexical").items():
        if int(label[:2]) not in SLOTS[group]:
            continue
        reports = private / "screen/reports"
        _, info = verify_screen(private, reports, label, arch)
        name = info["arm"]
        run = private / "results" / name
        work = private / "ledger" / name / "001"
        complete(work)
        r = read(reports / (name + ".json"))
        require(
            int(read(work / "closed.json")["running_time_ms"]) * 8 / 3600000
            == r["receipt"]["scheduler_gpu_hours"],
            "unmatched bill",
        )
        events = run / "cost.jsonl"
        recap = split(
            history(run, 512), [json.loads(s) for s in events.read_bytes().splitlines()], r
        )
        records.append(dict(arm=name, report=info["report"], clock_sha256=digest(events), **recap))
    require(len(records) == len(SLOTS[group]), "incomplete family")
    return dict(
        version="development-clock-v1",
        development_only=True,
        seed=42,
        world=8,
        includes_teacher_preparation=False,
        records=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--group", choices=SLOTS, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    save(args.out, collect(args.private, args.group), exclusive=True)
