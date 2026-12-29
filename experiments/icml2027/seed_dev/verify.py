"""Verify the independently retained publication digest without reading any private rows."""

import argparse
import json
from pathlib import Path

from data import check, sha
from evaluation.long_context import is_hash
from ops.controller import save
from . import protocol as p


def identity(args):
    check(
        all(is_hash(v) for v in (args.sha256, args.dev_sha256, args.report_sha256)),
        "missing receipt digest",
    )
    return dict(
        protocol=p.VERSION,
        arm=p.ARM,
        release=p.PAYLOAD,
        commit=p.ORIGIN,
        source=p.TRAINER,
        observer=p.observer_id(),
        checkpoint=args.sha256,
        development=args.dev_sha256,
        report=args.report_sha256,
    )


def verify(args, complete_sha256):
    marker = p.pinned_json(args.out / "complete.json", complete_sha256)
    check(marker["identity"] == identity(args), "unmatched replay and source pins")
    summary = p.pinned_json(args.out / "aggregate.json", marker["aggregate_sha256"])
    check(
        summary["protocol"] == p.VERSION
        and summary["step"] == 512
        and summary["span"] == p.SPAN
        and summary["scope"] == "development_diagnostic"
        and summary["results"]["legacy_exact_replay"] is True
        and summary["results"]["prefill"]["paired_routes"] == 672
        and summary["results"]["prefill"]["queries"] == 512,
        "incomplete paired results",
    )
    return summary


def publish(args, results, hardware, elapsed):
    payload = dict(
        protocol=p.VERSION,
        scope="development_diagnostic",
        step=512,
        span=p.SPAN,
        hardware=hardware,
        elapsed_seconds=elapsed,
        results=results,
    )
    target = args.out / "aggregate.json"
    save(target, payload, exclusive=True)
    path = args.out / "complete.json"
    save(path, dict(identity=identity(args), aggregate_sha256=sha(target)), exclusive=True)
    checksum = sha(path)
    check(verify(args, checksum) == payload, "publication failed readback")
    return checksum


def parser(description):
    cli = argparse.ArgumentParser(description=description, allow_abbrev=False)
    cli.add_argument("--sha256", required=True, help="S24 training checkpoint byte SHA-256")
    cli.add_argument("--report-sha256", required=True)
    cli.add_argument("--dev-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    return cli


def main(argv=None):
    cli = parser(__doc__)
    cli.add_argument("--complete-sha256", required=True)
    args = cli.parse_args(argv)
    verify(args, args.complete_sha256)
    print(json.dumps(dict(verified=True, protocol=p.VERSION)))


if __name__ == "__main__":
    main()
