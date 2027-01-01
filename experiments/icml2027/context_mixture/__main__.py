"""Replay public development summaries before computing context mixtures."""

import argparse
import json
from pathlib import Path

import numpy as np

from boundary_snapshot.report import report
from boundary_snapshot import STOPS, positions
from restart_audit import file_hash
from window_gain import ARMS, DRAWS, digest, require
from window_gain.panel_table import PINS, STEPS
from within_width.analysis import _public, _read
from . import panel, MAX_EXCESS, TARGETS

HERE = Path(__file__).resolve().parent
DESIGN = "478fde46c231cb5a50e98d7745649217f616fe4ec2d81a41de611b0b738582c5"


def calculate(root, step):
    require(type(step) is int and step in STEPS and step in PINS, "unavailable window panel")
    require(file_hash(HERE / "DESIGN.md") == DESIGN, "design changed")
    receipts = report()
    width = STOPS[step][1].width
    public, source = _public(step, width, receipts)
    require(source["window_gain"] == PINS[step], "wrong window report")
    packets = _read(root, step, width, receipts, public)
    parts = {}
    for field, name in (("constructed", "constructed"), ("rows", "ordinary")):
        values = {
            a: [[r["short"]["nll"], r["long"]["nll"]] for r in packets[a][field]] for a in ARMS
        }
        result = panel(values, name == "ordinary")
        result["cases"] = public["results"][name]["cases"]
        parts[name] = result
    return dict(
        version="context-mixture-v1",
        design=DESIGN,
        implementation=digest([file_hash(HERE / f) for f in ("__init__.py", "__main__.py")]),
        source=source,
        step=step,
        positions=positions(step),
        cap=width,
        split="development",
        training_seed=42,
        selection=False,
        suffix=TARGETS,
        bound=MAX_EXCESS,
        bootstrap=dict(seed=42, draws=DRAWS, generator="PCG64", numpy=np.__version__),
        panels=parts,
    )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--step", type=int, choices=STEPS, required=True)
    print(
        json.dumps(
            calculate(**vars(parser.parse_args())), sort_keys=True, allow_nan=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
