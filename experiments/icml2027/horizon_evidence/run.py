"""Reconstruct the archived controls before running any additional predictor."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from confirmation_training.binding import bind
import short_endpoint as endpoint
from short_endpoint import __main__ as worker
from short_reader_262 import index, report
from . import PREVIOUS, parent, require
from .score import summarize_all


def gather(target):
    def audit(panel, bases, anchors):
        require(not target and len(panel) == 40 and bases.shape == (40, 2, 256)
                and bases.dtype == np.float32, "original panel mismatch")
        values, counts = [], []
        for i, doc in enumerate(panel):
            rows = []

            def retain(ids):
                r = index._rows(ids)  # includes the independent strict-prefix oracle
                rows.append(r)
                return r

            frozen = bind(endpoint._one, _rows=retain)
            checked = bind(endpoint.one, _one=frozen)
            scores, n = checked(doc, panel[i ^ 1], bases[i])
            require(len(rows) == 4, "missing archived scope")
            target.append((rows, doc[-256:], scores))
            values.append(scores)
            counts.append(n)
            print("verified recipient", i+1, file=sys.stderr, flush=True)
        result = report(np.stack(values), tuple(counts), anchors)
        c = result["criteria"]
        c["useful_beyond_262k"] = c.pop("useful_beyond_131k")
        return result
    return audit


def collect(root, pilot, private, rows):
    registered = parent()
    records = []
    replay = bind(worker.run, analyze=gather(records))
    old = replay(root=root, pilot=pilot, private=private, rows=rows,
                 pins=registered["boundaries"], checkpoint=registered["checkpoint"],
                 chain=registered["chain"], receipt=registered["receipt"],
                 expected=registered["evidence"], resume=registered["archive"], replay=True)
    raw = json.dumps(old, indent=2, sort_keys=True, allow_nan=False) + "\n"
    require(old == registered and sha256(raw.encode()).hexdigest() == PREVIOUS,
            "failed to reproduce archived panel")
    print("verified original aggregate", PREVIOUS, file=sys.stderr, flush=True)
    return summarize_all(records)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    for option in ("root", "pilot", "private", "rows"):
        parser.add_argument("--" + option, type=Path, required=True)
    torch.set_num_threads(1)
    print(json.dumps(collect(**vars(parser.parse_args())), sort_keys=True,
                     indent=2, allow_nan=False))
