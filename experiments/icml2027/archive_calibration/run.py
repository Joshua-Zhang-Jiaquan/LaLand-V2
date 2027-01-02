"""Offline F2 development replay. Only the case-free aggregate goes to stdout."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backoff_state import CUT, run as previous
from confirmation_training.binding import bind
from copy_path import require, run as source

from . import PRIOR, header, parents
from .measure import one
from .stats import summarize
from .table import reconcile


def capture(old, **kwargs):
    """Bind private observers to the authenticated runner without changing global state."""
    docs, records, native, adaptive = [], [], [], []

    def archive(folder, meta):
        verified = source.archive(folder, meta)
        native.extend(verified)
        return verified

    def collect(prefixes, inputs):
        original = previous.collect(prefixes, inputs)

        def panel(pilot, meta):
            verified = original.__globals__["panel"](pilot, meta)
            docs.extend(verified)
            return verified

        def retain(*args, **options):
            out = bound(*args, **options)
            records.extend(inputs)
            return out

        bound = bind(original, archive=archive, panel=panel)
        return retain

    def score(*args):
        result = previous.analysis.score(*args)
        adaptive.append(result[0][-1])
        return result

    observer = SimpleNamespace(score=score, summarize=previous.analysis.summarize)
    replay = bind(previous.run, collect=collect, analysis=observer)(**kwargs)
    raw = json.dumps(replay, indent=2, sort_keys=True, allow_nan=False) + "\n"
    require(replay == old and sha256(raw.encode()).hexdigest() == PRIOR
            and len(docs) == len(records) == len(native) == len(adaptive) == 40,
            "backoff replay changed")
    items = []
    for i, doc in enumerate(docs):
        require(np.array_equal(doc[-256:], records[i][0]), "changed target alignment")
        items.append(one(doc[:-256], docs[i ^ 1][:CUT], records[i], native[i], adaptive[i]))
    return items


def run(**kwargs):
    old, native = parents()
    h = header(old)
    records = capture(old, **kwargs)
    return reconcile(dict(h, **summarize(records)), old, native)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False, description=__doc__)
    for name in ("pilot", "private", "first", "second"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("expected", "receipt", "source", "keyed"):
        parser.add_argument("--"+name, required=True)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, sort_keys=True, allow_nan=False))
