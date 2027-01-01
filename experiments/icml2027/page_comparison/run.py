"""Repeat the original generated CPU comparison with one prefix-only extra term."""
from argparse import ArgumentParser
from functools import partial
import json
import sys

import torch
from torch.nn import functional as F

from confirmation_training.binding import bind
from equality_probe import run as base
from equality_probe.binding import panel, LAYOUTS
from equality_probe.design import FAMILIES, LABELS, LENGTHS, quartet
from .reader import build, OPTIONS


@torch.no_grad()
def additional(model, arm):
    """Disable the residual at fixed weights. Keep identical contexts and row order."""
    pred = []

    def score(q, pages, mode):
        z, hits = base.predict(model, q, mode, expected=pages)
        pred.append(dict(
            digest=q.digest(), mode=mode, hits=hits,
            nll=F.cross_entropy(z, torch.tensor(LABELS), reduction="none").tolist(),
            margin=(z[:, 91] - z[:, 90]).tolist(), greedy=z.argmax(-1).tolist(),
        ))

    model.eval()
    model.refiner.enabled = False
    try:
        for n in LENGTHS:
            for i in range(FAMILIES):
                score(quartet(False, i, n), base.PAGES, "intact")
        for i in range(LAYOUTS):
            for q in panel(i):
                score(q.q, q.pages, "intact")
    finally:
        model.refiner.enabled = True
    if arm == "P2":
        for i in range(LAYOUTS):
            for q in panel(i):
                score(q.q, q.pages, "no_feedback")
    return pred


def run(arm, operation, emit):
    result = []

    def audit(model, log):
        records = base.binding_check(model, log)
        result.extend(additional(model, arm))
        return records

    runner = bind(base.run, model_for=partial(build, operation=operation), binding_check=audit)
    return dict(runner(arm, emit), operation=operation, extra=result)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--arm", choices=("P1", "P2"), required=True)
    p.add_argument("--operation", choices=OPTIONS, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    out = run(args.arm, args.operation, lambda line: print(args.arm, args.operation, line,
                                                        file=sys.stderr, flush=True))
    print(json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")))
