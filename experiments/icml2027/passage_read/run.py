"""Replay an authenticated panel. Write only its case-free result to stdout."""

from argparse import ArgumentParser
from math import fsum
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

from confirmation_training.binding import bind
from short_report_262 import require

from vote_state import header as earlier_header, parent, wire
from vote_state.observe import summary, trajectory
from vote_state.report import reconcile
from vote_state.stats import summarize

from . import header, previous
from .observe import ARMS, replay
from .report import summarize as estimate
from .verify import validate


def ordinary(**kwargs):
    """Use each just-verified set of postings in the original local, full, swap order."""
    from calibrated_cache import measure as source, run as earlier

    rows, items, evidence = [], [], []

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
            base = trajectory(ids[:12288], 16128, ids[-256:], native, postings,
                              groups, old["calibrated"])
            items.append((base, (ids[:12288], postings, groups, base["losses"])))
            if view == 2:
                rows.append(summary(items[1][0], items[2][0], native, recent))
                evidence.append(replay(crop[-400:-256], 16128, crop[-256:], native,
                                       items[1][1], items[2][1]))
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
    return rows, evidence


def packed(**kwargs):
    """Reconstruct the three original results from one verified set of lists."""
    from archive_calibration import measure as stage, run as earlier
    from remote_value import run as rotated
    from remote_abstain import CUT, START, run as returned
    from remote_abstain.observe import observe

    rows, changes, allocations, evidence = [], [], [], []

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
        evidence.append(replay(prefix[-144:], START, observed, native,
                               (opened, *full, intact["losses"]),
                               (donor, *exchanged, swap["losses"])))
        return old

    capture = bind(earlier.capture, one=record)
    old = bind(earlier.run, capture=capture)(**kwargs)
    parent("archive_calibration", old)
    middle = rotated.reconcile(dict(rotated.header(old), **rotated.summarize(changes)), old)
    parent("remote_value", middle)
    last = returned.reconcile(dict(returned.header(middle), **returned.summarize(allocations)), middle)
    parent("remote_abstain", last)
    require(len(rows) == len(changes) == len(allocations) == 40, "packed replay incomplete")
    return rows, evidence


def aggregate(evidence, targets):
    work = [r["work"] for r in evidence]
    totals = {k: sum(z[k] for z in work) for k in
              ("retrieved", "blocks", "atoms", "outside", "changed")}
    require(len({z["index_bytes"] for z in work}) == 1, "index size mismatch")
    totals.update(index_bytes=work[0]["index_bytes"],
                  max_atoms=max(z["max_atoms"] for z in work),
                  peak_rate=max(z["peak_rate"] for z in work),
                  mean_rate=fsum(z["rate_sum"] for z in work) / targets)
    parts = {}
    for name in ("present", "absent"):
        subset = [r["parts"][name] for r in evidence]
        parts[name] = dict(count=sum(v["count"] for v in subset),
                           supported=sum(v["supported"] for v in subset),
                           contribution=fsum(v["gain"] for v in subset) / targets)
    error = {k: max(z["checks"][k] for z in evidence) for k in ARMS}
    return dict(work=totals, maximum=error, parts=parts)


def run(panel, **kwargs):
    h = header(panel)
    require(np.__version__ == h["numpy"], "require original NumPy")
    records, evidence = (ordinary if panel == "ordinary" else packed)(**kwargs)
    old = reconcile(dict(earlier_header(panel), **summarize(panel, records)))
    previous(panel, old)
    require(len(evidence) == len(records) == 2 * h["pairs"], "incomplete replay")
    losses = [dict(obs["losses"], **{k: row["scores"][k] for k in ("safe", "native", "recent")})
              for row, obs in zip(records, evidence, strict=True)]
    result = dict(source=h, comparison=estimate(panel, losses),
                  evidence=aggregate(evidence, h["targets"]))
    validate(result)
    require(h == header(panel), "implementation changed")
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
