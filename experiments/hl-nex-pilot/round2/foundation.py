"""Rebind only hardware, equivalent execution settings and DDP layout. Keep originals."""

import sys
from pathlib import Path
import import1250 as lineage
from laland.hl_config import digest
from laland.data import checksum
from round import config


def prepare(out, hardware):
    step = lineage.OLD / "low/step-00000954"
    m = lineage.original(step, "low")
    prev = m["run"]
    check = lineage.require
    target = lineage.hardware(hardware)
    lineage.compatible(prev["target"], target)
    check(
        digest(m) == lineage.PINS[954]
        and prev["data"] == checksum(lineage.ROOT / "store/manifest.json"),
        "invalid foundation",
    )
    check(
        prev["layout"] == dict(world=8, local=8, sharded=False, micro=16, accumulation=1),
        "wrong layout",
    )
    check(prev["seed"] == 42 and prev["horizon"] == 3815 and not prev["branch"], "wrong schedule")
    c, _ = config("low", False, 4096)
    c["text_vocab"] = prev["config"]["text_vocab"]
    diff = {k for k in c.keys() | prev["config"].keys() if c.get(k) != prev["config"].get(k)}
    check(
        diff
        <= {
            "scan_tile",
            "scan_group",
            "defer_sync",
            "min_power",
            "activation_gib",
            "ce_live_gib",
            "ce_chunk",
        },
        "changed model",
    )
    run = dict(prev, target=target, config=c, layout=dict(prev["layout"], micro=8, accumulation=2))
    lineage.imported(step, out / "foundation", m, run)
    print("Imported", digest(m), sorted(diff))


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
