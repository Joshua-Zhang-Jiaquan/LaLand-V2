"""Reproduce the interrupted experiment before applying any retrospective labels."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

from confirmation_training.binding import bind
from interrupted import observe as old, run as original
from interrupted.schedule import plan
from short_report_262 import near, require
from vote_state import wire

from . import header, parent, report, spans, validate


def capture(openings, bank, ids, native, recent):
    """Inspect completed likelihood checks in the original order with no changes."""
    calls = []

    def proof(parts, observed, mode):
        result = old.product(parts, observed, mode)
        calls.append((parts.copy(), observed.copy(), mode))
        return result

    r = bind(old.episode, product=proof)(openings, bank, ids, native, recent)
    require(len(calls) == 6 and [mode for _, _, mode in calls]
            == ["posterior"]*4 + ["pooled", "fixed"], "changed controls")
    names = ("posterior", "removed", "exchange", "rotate", "pooled", "fixed")
    losses = {k: obs for k, (_, obs, _) in zip(names, calls, strict=True)}
    common = calls[0][0]
    require(all(np.array_equal(parts[:, 0], recent) and
                np.array_equal(parts[:, 2:], common[:, 2:]) for parts, _, _ in calls)
            and np.array_equal(calls[1][0][:, 1], recent)
            and all(np.array_equal(calls[j][0], common) for j in (4, 5)),
            "different inputs to the upper mixtures")
    losses.update(recent=recent, alone=common[:, 1])
    means = dict(zip(old.LEVELS, r["means"], strict=True))
    require(all(near(v.mean(), means[k]) for k, v in losses.items()), "different losses")
    gains = np.stack([losses[k]-losses["posterior"] for k in report.PATHS])
    return r, gains


def run(**kwargs):
    h = header()
    cache = []

    def observe(openings, bank, ids, native, recent):
        row, gains = capture(openings, bank, ids, native, recent)
        cache.append((openings[0].copy(), ids[-256:].copy(), gains))
        return row

    repeated = bind(original.run, episode=observe)(**kwargs)
    parent(repeated)
    require(len(cache) == 240, "wrong recipient count")
    # Complete the earlier report and authenticate it before inspecting runs.
    labels = np.stack([spans.classify(earlier, target) for earlier, target, _ in cache])
    summary = report.summarize(np.stack([v for _, _, v in cache]), labels, plan()[0])
    return validate(dict(source=h, summary=summary))


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False, description=__doc__)
    for k in ("root", "pilot", "endpoint", "private", "shared", "primary", "base"):
        cli.add_argument("--"+k, type=Path, required=True)
    cli.add_argument("--receipt", required=True)
    sys.stdout.buffer.write(wire(run(**vars(cli.parse_args()))))
