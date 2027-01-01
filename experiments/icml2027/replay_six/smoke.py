"""Strict tiny Gloo smoke. Print only the aggregate fingerprint."""

if __name__ == "__main__":
    from argparse import ArgumentParser
    from hashlib import sha256
    import json
    import os
    from types import SimpleNamespace

    from generated_step import local
    from stable_device.entry import WORKSPACE, base, bind, require
    from . import per_update

    ArgumentParser(description=__doc__, allow_abbrev=False).parse_args()
    line = "from generated_step.driver import _rank"
    require(local.START.count(line) == 1, "changed Gloo launcher")
    start = local.START.replace(line, "from replay_six.smoke import _rank")
    env = SimpleNamespace(environ=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=WORKSPACE))
    raw = bind(local.launch, START=start, os=env)("witness")
    digest = sha256(raw).hexdigest()
    require(digest == base.DRIVERS[1], f"different tiny D2 fingerprint {digest}")
    print(json.dumps(dict(version="replay-six-cpu-v1", synthetic=True, approved=False,
                          credit_hours=0, world=2, exact=True, comparisons=5, witness_sha256=digest,
                          calls_per_rank_per_integrated_update=per_update("cpu")), sort_keys=True))
    raise SystemExit(0)

import torch
from generated_step import driver
from stable_device import settings
from stable_device.entry import bind, require
from . import witnessed


def pair():
    settings.activate(torch)
    result, parts = witnessed(driver.CPU, lambda event: None)
    require(len(parts) == 2 and result["passed"] and result["exact"]
            and not result["instrumented"], "inexact tiny D2 result")
    return result


_rank = bind(driver._rank, run=pair)
