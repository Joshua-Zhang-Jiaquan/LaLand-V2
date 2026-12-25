"""Create an isolated hardware-qualified import of the unchanged step-954 state."""

import sys
from pathlib import Path

import import1250 as lineage


def main(root):
    target = lineage.hardware(root / "hardware.log")
    low_path = lineage.OLD / "low/step-00000954"
    low = lineage.original(low_path, "low")
    hl = lineage.original(lineage.OLD / "iterative/step-00001250", "iterative")
    lineage.compatible(low["run"]["target"], target)
    lineage.require(hl["run"]["foundation"] == low["files"]["L.pt"], "changed L foundation")
    for key in (
        "data",
        "config",
        "horizon",
        "seed",
        "world",
        "layout",
        "precision",
        "source",
    ):
        lineage.require(low["run"][key] == hl["run"][key], key)
    lineage.imported(low_path, root / "foundation", low, dict(low["run"], target=target))
    print("Matched foundation", low["files"]["L.pt"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
