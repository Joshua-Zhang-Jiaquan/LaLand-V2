"""No scheduler integration. All permissions and receipt pins come from external reviewers."""

import argparse
import json
import os
from pathlib import Path

from data import check
from transfer_qualify import fixture, scratch
from transfer_qualify import protocol as p

from . import driver, evidence


def main():
    cli = argparse.ArgumentParser(allow_abbrev=False)
    actions = cli.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", allow_abbrev=False)
    run.add_argument("--permit", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--permit-sha256", required=True)
    review = actions.add_parser("review", allow_abbrev=False)
    review.add_argument("--path", type=Path, nargs="+", required=True)
    review.add_argument("--sha256", nargs="+", required=True)
    review.add_argument("--permit-sha256", nargs="+", required=True)
    for cmd in (run, review):
        cmd.add_argument("--release-sha256", required=True)
    a = cli.parse_args()
    if a.action == "run":
        scratch.private(a.permit)
        check(not a.permit.is_relative_to(driver.ROOT), "external permit required")
        ticket = p.read_pin(a.permit, a.permit_sha256)
        return driver.run(ticket, a.permit_sha256, a.release_sha256, a.out)
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and len(a.path) == len(set(a.path)) == len(a.sha256) == len(set(a.sha256)) in (2, 4),
        "need distinct chronological receipts on CPU",
    )
    receipts = []
    for path, pin in zip(a.path, a.sha256, strict=True):
        scratch.private(path)
        check(not path.is_relative_to(driver.ROOT), "private receipt required")
        receipts.append(p.read_pin(path, pin))
    pins = driver.source(a.release_sha256)
    result = evidence.review(receipts, pins, fixture.addresses(), a.permit_sha256)
    print(
        json.dumps(
            dict(
                results=result,
                software=pins,
                permit_sha256=a.permit_sha256,
                receipt_sha256=a.sha256,
            ),
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
