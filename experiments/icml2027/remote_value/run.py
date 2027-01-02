"""Immutable calibrated replay with one-step remote successor interventions."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from archive_calibration import measure, run as replay
from confirmation_training.binding import bind
from short_report_262 import require

from . import CUT, PARENT, START, header, parent
from .measure import episode
from .stats import summarize
from .table import reconcile


def observer(records):
    """Use copies of the parent's functions. Share only its just-checked intact lists."""

    def one(prefix, donor, record, native, adaptive):
        checked = []

        def lists(*args):
            result = measure._lists(*args)
            checked.append(result[0])
            return result

        original = bind(measure.one, _lists=lists)(prefix, donor, record, native, adaptive)
        require(
            len(checked) == 1 and len(prefix) == START and len(donor) == CUT,
            "missing verified trajectories",
        )
        # The parent returns native, adaptive, intact, recent and exchange losses,
        # with support flags for its last three paths. Retain no new document copy.
        records.append(
            episode(prefix[:CUT], record[0], native, *checked[0], original[0][2:4], original[1][:2])
        )
        return original

    return bind(replay.run, capture=bind(replay.capture, one=one))


def run(**kwargs):
    original = parent()
    h = header(original)
    require(np.__version__ == h["numpy"], "use the original NumPy release")
    records = []
    repeated = observer(records)(**kwargs)
    raw = json.dumps(repeated, sort_keys=True, indent=2, allow_nan=False) + "\n"
    require(
        repeated == original and sha256(raw.encode()).hexdigest() == PARENT,
        "different calibrated replay",
    )
    return reconcile(dict(h, **summarize(records)), original)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False, description=__doc__)
    for name in ("pilot", "private", "first", "second"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("expected", "receipt", "source", "keyed"):
        parser.add_argument("--" + name, required=True)
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False))
