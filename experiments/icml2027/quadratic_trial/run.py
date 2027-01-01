"""Use the matched training and restart code from soft_pairs with two new heads."""
from argparse import ArgumentParser
import os
from pathlib import Path

import torch

from confirmation_training.binding import bind
from quadratic_read.layer import build, switch
from soft_pairs import run as previous
from .config import STUDIES, conditions, protocol


def probe(net, view, kind, emit):
    # Reuse the previous fixed-weight intervention slot, substituting only the
    # mode it selects. The saved record always carries the real intervention.
    def apply(model, action):
        return switch(model, "additive" if action == "marginal" else action)

    score = bind(previous.probe.__wrapped__, switch=apply)
    with torch.no_grad():
        row = score(net, view, "marginal" if kind == "additive" else kind, emit)
    return dict(row, kind=kind)


def execute(branch, folder, resume=None, emit=previous.message):
    run = bind(previous.execute, protocol=protocol, build=build, conditions=conditions, probe=probe)
    return run("P2", branch, folder, resume, emit=emit)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--branch", choices=STUDIES[1:], required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--resume")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    print(execute(**vars(opts)))
