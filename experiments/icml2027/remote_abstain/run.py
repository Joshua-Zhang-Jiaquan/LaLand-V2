"""Replay authenticated archives and emit only the six-contrast public diagnostic."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from short_report_262 import require

from . import PARENT, header, parent
from .observe import observer
from .stats import summarize
from .table import reconcile


def run(**kwargs):
    original = parent()
    h = header(original)
    require(np.__version__ == h["numpy"], "use the original NumPy release")
    records = []
    replay = observer(records)(**kwargs)
    raw = json.dumps(replay, sort_keys=True, indent=2, allow_nan=False) + "\n"
    require(
        replay == original and sha256(raw.encode()).hexdigest() == PARENT,
        "changed parent value replay",
    )
    return reconcile(dict(h, **summarize(records)), original)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False, description=__doc__)
    for name in ("pilot", "private", "first", "second"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("expected", "receipt", "source", "keyed"):
        parser.add_argument("--" + name, required=True)
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False))
