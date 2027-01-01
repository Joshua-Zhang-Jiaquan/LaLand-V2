"""Inspect an aggregate replay and its published four-reader parent without loading models."""

from argparse import ArgumentParser
from pathlib import Path
import json

from copy_path import table
from short_report_262.evidence import read
from . import HERE
from .bench import pin, check, clean, read as timings
from .delayed import PRIOR

PINS = {
    "binding.cpp": "2bda52366f62fb545a0a3fe2d49d66484ccf333d353278708c78d5d9a6394f9c",
    "REPLAY.md": "e063d007c676111865250fa8e81b5156d1c67df19c04c215dd2bc31a623f95d5",
    "../confirmation_training/binding.py": "059252014fc81967e9419d16dac4d5e3a86c30950ccdd6c6bc49101072677b5e",
}


def identity():
    timings(HERE / "eager.json", PRIOR)
    check(all(pin(HERE / name) == value for name, value in PINS.items()))
    return {
        **PINS,
        "replay.py": pin(HERE / "replay.py"),
        "panel_check.py": pin(HERE / "panel_check.py"),
    }


def metadata(study, parent):
    return dict(
        version="compact-continuation-v1",
        step=study["step"],
        width=study["width"],
        path="eager",
        population="constructed",
        split="development",
        arm="F2",
        select=False,
        seed=42,
        tracking=parent,
        source=identity(),
        implementation=table.implementation(),
        reference=PRIOR,
        array_bytes=8 * study["width"],
        exact=True,
    )


def validate(aggregate, study, parent):
    expected = metadata(study, parent)
    check(type(aggregate) is dict and set(aggregate) == set(expected) | {"counts"})
    check(clean(expected) == clean({k: aggregate[k] for k in expected}))
    c = aggregate["counts"]
    check(
        type(c) is dict
        and set(c)
        == {"histories", "queries", "appends", "active", "postings", "intact"}
    )
    check(all(type(n) is int for n in c.values()))
    check(
        c["intact"] == study["activity"]["all"]["match"]
        and 0 <= c["intact"] <= 10240
        and c["intact"] <= c["active"] <= c["intact"] + 10240
    )
    check(
        c["histories"] == 80
        and c["queries"] == 20480
        and c["appends"] == 80 * study["width"]
    )
    check(c["active"] <= c["postings"] <= 4 * c["active"])
    return c


def verify(path, expected, tracking, parent):
    study = table.verify(tracking, parent)
    aggregate = read(path, expected)
    return validate(aggregate, study, parent)


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("path", type=Path)
    cli.add_argument("--expected", required=True)
    cli.add_argument("--tracking", type=Path, required=True)
    cli.add_argument("--parent", required=True)
    print(json.dumps(verify(**vars(cli.parse_args())), sort_keys=True, allow_nan=False))
