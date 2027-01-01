"""Compare the tiny two-rank Gloo witness and optionally a fresh timing prefix."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from types import SimpleNamespace

from generated_step import local
from stable_device.entry import WORKSPACE, base, bind, require
from . import _run, witnessed


def _prefix(proof, observed, events, leader):
    from sustained_protocol import prefix_issues

    require(all(proof[k] == observed[k] for k in ("torch", "initial", "settings"))
            and len(observed["updates"]) == 2 and observed["allocation"] is None,
            "different CPU prefix setup")
    for count, update in enumerate(observed["updates"], 1):
        require(not prefix_issues(proof, update, count), "different timed CPU update")
    expected = [dict(event="update", **row) for row in observed["updates"]] if leader else []
    require(events == expected, "different CPU timing events")


def _rank(rank, store, result, timing=False):
    import torch
    from generated_step import driver
    from stable_device import settings

    def pair():
        settings.activate(torch)
        events = []
        proof, parts = witnessed(driver.CPU, events.append)
        names = ["n1", "n2", "nr", "c1", "c2", "cr"] if rank == 0 else []
        require(len(parts) == 2 and proof["passed"] and proof["exact"]
                and not proof["instrumented"] and [e["event"] for e in events] == names,
                "inexact or incomplete tiny D2 witness")
        if timing:
            events.clear()
            report = _run(driver.CPU, events.append, _limit=2)
            _prefix(proof, report, events, rank == 0)
        return proof

    bind(driver._rank, run=pair)(rank, store, result)


def _timed(rank, store, result):
    _rank(rank, store, result, timing=True)


def _start(timing):
    line = "from generated_step.driver import _rank"
    require(local.START.count(line) == 1, "changed Gloo launcher")
    target = "_timed as _rank" if timing else "_rank"
    return local.START.replace(line, "from reuse_updates.smoke import " + target)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--timing", action="store_true", help="also compare two fresh updates")
    args = parser.parse_args()
    env = SimpleNamespace(environ=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=WORKSPACE))
    raw = bind(local.launch, START=_start(args.timing), os=env)("witness")
    digest = sha256(raw).hexdigest()
    require(digest == base.DRIVERS[1], f"different tiny D2 fingerprint {digest}")
    print(json.dumps(dict(version="reuse-updates-cpu-v1", synthetic=True, approved=False,
                          credit_hours=0, world=2, exact=True, comparisons=5, witness_sha256=digest,
                          timed_prefix_updates=2 if args.timing else 0), sort_keys=True))
