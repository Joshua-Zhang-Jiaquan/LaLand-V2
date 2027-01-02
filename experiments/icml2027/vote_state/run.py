"""Replay an authenticated panel. Write only its case-free result to stdout."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

from confirmation_training.binding import bind
from short_report_262 import require

from . import header, parent, wire
from .observe import summary, trajectory
from .report import reconcile
from .stats import summarize


def ordinary(**kwargs):
    """Use each just-verified set of postings in the original local, full, swap order."""
    from calibrated_cache import measure as source, run as earlier

    rows, items = [], []

    def checked(ids, arr, postings, groups, *, diagnostic):
        view = len(items)
        require(view in (0, 1, 2) and len(ids) == (4096 if view == 0 else 16384)
                and diagnostic is (view == 1), "wrong ordinary order")
        old = source.episode(ids, arr, postings, groups, diagnostic=diagnostic)
        if view == 0:
            items.append((ids.copy(), arr[0].copy(), old["calibrated"].copy()))
        else:
            crop, native, recent = items[0]
            require(np.array_equal(crop, ids[-4096:]) and np.array_equal(native, arr[0]),
                    "wrong ordinary crop")
            items.append(trajectory(ids[:12288], 16128, ids[-256:], native, postings,
                                    groups, old["calibrated"]))
            if view == 2:
                rows.append(summary(items[1], items[2], native, recent))
                items.clear()
        return old

    # episode is looked up by the nested tapped() function. Make a private
    # copy of the outer function before it creates any closures.
    fn = source.observer
    require(fn.__closure__ is None and fn.__globals__["episode"] is source.episode
            and earlier.observer is fn, "changed ordinary observer")
    wrapped = FunctionType(fn.__code__, {**fn.__globals__, "episode": checked}, fn.__name__)
    old = bind(earlier.collect, observer=wrapped)(**kwargs)
    parent("calibrated_cache", old)
    require(not items and len(rows) == 240, "ordinary replay incomplete")
    return rows


def packed(**kwargs):
    """Reconstruct the three original results from one verified set of lists."""
    from archive_calibration import measure as stage, run as earlier
    from remote_value import run as rotated
    from remote_abstain import CUT, START, run as returned
    from remote_abstain.observe import observe

    rows, changes, allocations = [], [], []

    def record(prefix, donor, values, native, adaptive):
        lists = []

        def take(*args):
            verified = stage._lists(*args)
            lists.append(verified)
            return verified

        old = bind(stage.one, _lists=take)(prefix, donor, values, native, adaptive)
        require(len(lists) == 1 and len(lists[0]) == 3 and len(prefix) == START
                and len(donor) == CUT, "wrong packed replay")
        full, _, exchanged = lists[0]
        opened, observed = prefix[:CUT], values[0]
        changes.append(observe(allocations, opened, observed, native, *full,
                               old[0][2:4], old[1][:2]))
        intact = trajectory(opened, START, observed, native, *full, old[0][2])
        require(np.array_equal(intact["losses"]["return"], allocations[-1].loss[5]),
                "abstention scores changed")
        swap = trajectory(donor, START, observed, native, *exchanged, old[0][4])
        rows.append(summary(intact, swap, native, old[0][3]))
        return old

    capture = bind(earlier.capture, one=record)
    old = bind(earlier.run, capture=capture)(**kwargs)
    parent("archive_calibration", old)
    middle = rotated.reconcile(dict(rotated.header(old), **rotated.summarize(changes)), old)
    parent("remote_value", middle)
    last = returned.reconcile(dict(returned.header(middle), **returned.summarize(allocations)), middle)
    parent("remote_abstain", last)
    require(len(rows) == len(changes) == len(allocations) == 40, "packed replay incomplete")
    return rows


def run(panel, **kwargs):
    h = header(panel)
    require(np.__version__ == h["numpy"], "use the original NumPy release")
    records = (ordinary if panel == "ordinary" else packed)(**kwargs)
    result = summarize(panel, records)
    require(h == header(panel), "source changed during measurement")
    return reconcile(dict(h, **result))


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
