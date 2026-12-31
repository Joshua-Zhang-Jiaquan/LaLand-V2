"""Collect three warmups and eighteen clean requests. No dispatch probes."""

import argparse
import json
from pathlib import Path
import sys

from restart_audit import check, digest
from . import ORDERS, POLICIES, binding, schedule, summarize


def collect(root):
    schedule()
    identity = binding()
    import numpy as np
    import torch
    from decoder_checks import run
    from reader_cast import run as base
    from reader_cost import fixture

    check(
        not torch.is_autocast_enabled("cpu") and not torch.is_inference_mode_enabled(),
        "unexpected outer inference context",
    )
    x, y = fixture()
    expected = base.reference(run.CK, x, y)
    check(
        identity["fixture"] == digest([x, y])
        and identity["observed"] == expected
        and identity["checkpoint"] == run.CK,
        "reference disagreement",
    )
    net = run.model_for(root)

    def group(index, order):
        rows = []
        for key in order:
            rows.append(base.trial(net, key, x, y, expected))
            check(digest([x, y]) == identity["fixture"], "fixture mutated")
            print(index, key, "verified", file=sys.stderr, flush=True)
        return rows

    warmup = group(0, POLICIES)
    measured = [group(i, order) for i, order in enumerate(ORDERS, 1)]
    check(binding() == identity, "source changed during timing")
    runtime = dict(
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        numpy=np.__version__,
        capability=torch.backends.cpu.get_cpu_capability(),
    )
    body = dict(binding=identity, runtime=runtime, warmup=warmup, measured=measured)
    return dict(
        **body,
        receipt=digest(body),
        report=summarize(warmup, measured, expected["signature"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    print(
        json.dumps(collect(parser.parse_args().root), allow_nan=False, sort_keys=True)
    )
