"""Private, authenticated capture, continuation and clock-free replay."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import torch

from calibrated_latency import run as prior
from confirmation_training.binding import bind
from first_read.score import as_single

from . import ROOT, check, header, pin, schedule, wire
from .receipt import append, prefix
from .request import audit, run_block
from .stats import summarize
from .table import check_binding, check_setup, validate

# Only alter path labels. Keep the original term recovery, exclusions and input order.
panel = bind(prior.panel, schedule=schedule)
recheck = bind(prior.recheck, audit=audit, check_setup=check_setup)


def evaluate(root, folder, source, cases, library, receipt, replay):
    check_binding(source)
    single = None

    def load(directory, provenance):
        nonlocal single
        net = prior.authenticated(directory, provenance).requires_grad_(False)
        single = as_single(net)
        return net

    def block(*args):
        check(single is not None, "missing single-query control")
        return run_block(*args, single=single)

    # Retain pool preparation, timing boundaries, locking, replay and setup attribution.
    driver = bind(prior.evaluate, authenticated=load, run_block=block, prefix=prefix,
                  append=append, recheck=recheck, summarize=summarize, validate=validate)
    return driver(root, folder, source, cases, library, receipt, replay)


_collect = bind(prior.collect, header=header, panel=panel, evaluate=evaluate)


def collect(private, receipt=None, replay=False, **inputs):
    check(type(replay) is bool and (receipt is None or pin(receipt)) and
          (not replay or receipt is not None), "invalid replay or receipt")
    check(not Path(private).resolve().is_relative_to(ROOT.parents[1]),
          "archive must be outside the checkout")
    return _collect(private, receipt, replay, **inputs)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    for key in ("root", "pilot", "endpoint", "ordinary", "shared", "primary", "base", "private"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--replay", action="store_true")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.stdout.buffer.write(wire(collect(**vars(parser.parse_args()))))
