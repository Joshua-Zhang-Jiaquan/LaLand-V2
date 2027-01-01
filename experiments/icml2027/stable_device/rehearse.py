"""Rehearse all six comparisons and independent streamed attribution on tiny Gloo."""
if __name__ == "__main__":
    from argparse import ArgumentParser
    from hashlib import sha256
    import os
    import sys

    from generated_step import local
    from .entry import bind, WORKSPACE, base, require

    ArgumentParser(allow_abbrev=False).parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = WORKSPACE
    line = "from generated_step.driver import _rank"
    require(local.START.count(line) == 1, "changed launcher imports")
    # Only the rank import changes. Keep the original rehearsal report schema.
    start = local.START.replace(line, "from stable_device.rehearse import _rank")
    raw = bind(local.launch, START=start)("witness")
    require(sha256(raw).hexdigest() == base.DRIVERS[1], "strict Gloo witness changed")
    sys.stdout.buffer.write(raw)
    raise SystemExit(0)

import torch
from generated_step import driver
from . import diagnose, settings
from .entry import bind, require


def pair():
    settings.activate(torch)
    result, parts = diagnose.witnessed(driver.CPU, lambda event: None)
    require(len(parts) == 2 and result["passed"] and result["exact"]
            and torch.are_deterministic_algorithms_enabled()
            and not torch.is_deterministic_algorithms_warn_only_enabled(),
            "strict Gloo pair mismatch")
    return result


_rank = bind(driver._rank, run=pair)
