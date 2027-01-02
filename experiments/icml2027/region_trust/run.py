"""Reproduce the complete parent and expose the same lists to the new observer."""

from argparse import ArgumentParser
from math import fsum
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

from short_report_262 import require
from vote_state import header as earlier, run as old

from . import MODES, SCOPES, VIEWS, header, previous, wire
from .observe import replay
from .report import summarize
from .verify import validate


def _aggregate(evidence):
    stats = {}
    for m in MODES:
        entries = [q["work"][m] for q in evidence]
        totals = {k: sum(r[k] for r in entries)
                  for k in ("positions", "multiple", "revisits", "updates", "votes")}
        mass = fsum(r["retained"] for r in entries)
        totals["mean_retain"] = mass / totals["updates"] if totals["updates"] else None
        stats[m] = totals
    checks = {k: max(q["errors"][k] for q in evidence) for k in evidence[0]["errors"]}
    return dict(work=stats, maximum=checks)


def collect(panel, **kwargs):
    """The inner production callbacks look up trajectory in the enclosing globals."""
    pending = []
    width, cut, n, domains = SCOPES[panel]

    def matched(*args):
        require(len(args[0]) == cut and args[1] == width - 256, "crossed populations")
        prior = old.trajectory(*args)
        pending.append(replay(prior, *args))
        return prior

    fn = old.ordinary if panel == "ordinary" else old.packed
    require(fn.__closure__ is None and fn.__globals__["trajectory"] is old.trajectory,
            "changed previous code")
    checked = FunctionType(fn.__code__, {**fn.__globals__, "trajectory": matched}, fn.__name__)
    rows = checked(**kwargs)
    original = old.reconcile(dict(earlier(panel), **old.summarize(panel, rows)))
    previous(panel, original)
    require(len(rows) == 2 * n * len(domains) and len(pending) == 2 * len(rows), "lost history")
    records = []
    for row, intact, swap in zip(rows, pending[::2], pending[1::2], strict=True):
        focus = {k: row["scores"][k] for k in ("pooled", "keep", "return", "half", "safe",
                                                 "recent", "native", "exchange_pooled")}
        records.append(dict(focus, region=intact["region"], stripe=intact["stripe"],
                            exchange_region=swap["region"]))
    return records, {view: _aggregate(pending[i::2]) for i, view in enumerate(VIEWS)}


def run(panel, **kwargs):
    h = header(panel)
    require(np.__version__ == h["numpy"], "require the production NumPy release")
    records, evidence = collect(panel, **kwargs)
    comparison = summarize(panel, records)
    result = dict(source=h, evidence=evidence, comparison=comparison)
    validate(result)
    require(h == header(panel), "changed implementation")
    return result


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False, description=__doc__)
    sub = cli.add_subparsers(dest="panel", required=True)
    for name, paths, anchors in (
        ("ordinary", ("pilot", "root", "private", "endpoint", "shared", "primary", "base"),
         ("receipt",)),
        ("packed", ("pilot", "private", "first", "second"),
         ("expected", "receipt", "source", "keyed")),
    ):
        parser = sub.add_parser(name, allow_abbrev=False)
        for key in paths:
            parser.add_argument("--" + key, type=Path, required=True)
        for key in anchors:
            parser.add_argument("--" + key, required=True)
    sys.stdout.buffer.write(wire(run(**vars(cli.parse_args()))))
