"""Operator entry points. No submission or model export."""

import argparse
import json
import os
from pathlib import Path
from data import check
from transfer_qualify import fixture, protocol as p, scratch
from . import profile, evidence


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    modes = cli.add_subparsers(dest="action", required=True)
    run = modes.add_parser("run", allow_abbrev=False)
    run.add_argument("--mode", choices=evidence.MODES, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument(
        "--deadline", type=int, required=True, help="End of existing reservation, Unix seconds"
    )
    run.add_argument("--allocation-sha256", required=True)
    inspect = modes.add_parser("review", allow_abbrev=False)
    inspect.add_argument("--path", type=Path, nargs="+", required=True)
    inspect.add_argument("--sha256", nargs="+", required=True)
    for m in (run, inspect):
        m.add_argument("--release-sha256", required=True)
    a = cli.parse_args()
    if a.action == "run":
        return profile.run(a.mode, a.out, a.allocation_sha256, a.release_sha256, a.deadline)
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and len(a.sha256) == len(a.path) == len(set(a.sha256)) == len(set(a.path)) in (2, 4),
        "need private dated receipts and distinct pins in chronological order",
    )
    receipts = []
    for path, pin in zip(a.path, a.sha256, strict=True):
        scratch.private(path)
        receipts.append(p.read_pin(path, pin))
    software = profile.source(a.release_sha256)
    addresses = fixture.addresses()
    if len(receipts) == 2:
        result = dict(
            trials=[evidence.compare(receipts, software, addresses)],
            time_criterion_repeated=None,
            synthetic=True,
            training_dispatch=False,
            approved=False,
        )
    else:
        result = evidence.replicate(receipts[:2], receipts[2:], software, addresses)
    print(
        json.dumps(
            dict(receipt_sha256=a.sha256, software=software, results=result),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
