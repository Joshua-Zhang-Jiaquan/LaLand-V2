"""Development-only interrupted memory replay on previously studied ordinary histories."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

from calibrated_cache import measure as old, run as earlier
from confirmation_training.binding import bind
from short_report_262 import require
from vote_state import parent, wire

from . import header
from .index import Index
from .observe import aggregate, episode
from .report import summarize
from .schedule import audit, plan
from .verify import validate


def panel(**kwargs):
    """Retain read-only copies only after verification of the historical replay."""
    histories, losses, cropped = [], [], []

    def record(records):
        packets = []

        def save(ids, arr, *args, diagnostic):
            original = old.episode(ids, arr, *args, diagnostic=diagnostic)
            require(len(ids) == (4096 if not packets else 16384)
                    and diagnostic is (len(packets) == 1), "changed episode order")
            packets.append((ids, arr[0], original["calibrated"]))
            if len(packets) == 3:
                (local, native, recent), (doc, full, _), (swap, control, _) = packets
                require(np.array_equal(native, full) and np.array_equal(full, control)
                        and np.array_equal(local, doc[-4096:])
                        and np.array_equal(local, swap[-4096:]), "changed crop or labels")
                for dst, src in zip((histories, losses, cropped), (doc, native, recent), strict=True):
                    dst.append(src.copy())
                    dst[-1].setflags(write=False)
                packets.clear()
            return original

        # observer creates a closure that looks up episode in its global
        # namespace. Keep the historical modules and closures unmodified.
        fn = old.observer
        require(earlier.observer is fn and fn.__closure__ is None
                and fn.__globals__["episode"] is old.episode, "changed observer")
        intercept = FunctionType(fn.__code__, {**fn.__globals__, "episode": save}, fn.__name__)
        tapped = intercept(records)

        def one(doc, other, native):
            n = len(histories)
            result = tapped(doc, other, native)
            require(not packets and len(histories) == n+1 and np.array_equal(doc, histories[n])
                    and np.array_equal(native, losses[n]), "changed history order")
            if n % 2:
                require(np.array_equal(other, histories[n-1]), "wrong partner")
            return result

        return one

    result = bind(earlier.collect, observer=record)(**kwargs)
    parent("calibrated_cache", result)
    require(len(histories) == len(losses) == len(cropped) == 240, "wrong panel size")
    return tuple(histories), tuple(losses), tuple(cropped)


def run(**kwargs):
    h = header()
    require(h["numpy"] == np.__version__, "wrong NumPy")
    splits, donors, pin = plan()
    require(pin == h["assignment"], "changed assignments")
    histories, native, recent = panel(**kwargs)
    rows = []
    for start in range(0, 240, 60):
        domain = range(start, start+60)
        # Only the opening is exposed to an opening index. The local reader
        # authenticates all 256 prefixes on the separate recipient ending.
        views = {j: histories[j][:12288].copy() for j in domain}
        for v in views.values():
            v.setflags(write=False)
        indexes = {j: Index(v) for j, v in views.items()}
        for i in domain:
            ids = (i, *donors[i//2], i^1)
            rows.append(episode(tuple(views[j] for j in ids), tuple(indexes[j] for j in ids),
                                histories[i][-4096:], native[i], recent[i]))
            if len(rows) % 20 == 0:
                print(len(rows), "interrupted histories verified", file=sys.stderr, flush=True)
        del indexes, views
    # No overlap finding can change the inputs, assignment or predictions.
    flags, overlaps = audit(histories)
    summary = summarize(np.stack([r["means"] for r in rows]), splits, flags)
    result = dict(source=h, comparison=summary, overlap=overlaps, evidence=aggregate(rows))
    validate(result)
    require(h == header(), "source drift")
    return result


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False, description=__doc__)
    p.add_argument("scope", choices=("ordinary",))
    for k in ("root", "pilot", "endpoint", "private", "shared", "primary", "base"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--receipt", required=True)
    options = vars(p.parse_args())
    del options["scope"]
    sys.stdout.buffer.write(wire(run(**options)))
