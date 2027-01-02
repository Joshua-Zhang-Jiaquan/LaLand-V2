"""Replay all original interruption trajectories and then verify identical pooled controls."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

from confirmation_training.binding import bind
from interrupted import run as parent
from interrupted.schedule import audit, plan
from short_report_262 import require
from vote_state import wire

from . import eligible, header
from .observe import aggregate, episode
from .report import summarize
from .verify import validate


def run(published, expected, **kwargs):
    original = eligible(published, expected)
    h = header(expected)
    rows, history = [], []

    def collect(**options):
        require(not history, "repeat history")
        docs, *other = parent.panel(**options)
        history.extend(docs)
        return (docs, *other)

    def capture(openings, bank, ids, native, recent):
        reference = parent.episode(openings, bank, ids, native, recent)
        rows.append(episode(openings, ids, native, recent, reference))
        return reference

    replayed = bind(parent.run, panel=collect, episode=capture)(**kwargs)
    require(wire(original) == wire(replayed), "parent failed to reproduce")
    flags, overlaps = audit(tuple(history))
    require(overlaps == original["overlap"], "different overlap")
    s = summarize(np.stack([r["means"] for r in rows]), plan()[0], flags)
    result = dict(source=h, comparison=s, evidence=aggregate(rows))
    require(wire(h) == wire(header(expected)) and eligible(published, expected) == original,
            "source changed")
    return validate(result, original)


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False, description=__doc__)
    for k in ("root", "pilot", "endpoint", "private", "shared", "primary", "base", "published"):
        cli.add_argument("--"+k, type=Path, required=True)
    for k in ("expected", "receipt"):
        cli.add_argument("--"+k, required=True)
    sys.stdout.buffer.write(wire(run(**vars(cli.parse_args()))))
