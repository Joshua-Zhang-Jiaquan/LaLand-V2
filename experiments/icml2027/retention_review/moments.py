"""Rehearse Phase C optimizer custody against public development checkpoint pins."""

import argparse
import json
from pathlib import Path
import re

from campaign import matrix
from data import check, sha
from evaluation.long_context import digest
from phase_c_intake import evidence, review
from training import config


def one(private, report):
    published = review.load(report)
    name = report.stem
    receipt = published["receipt"]
    check(
        re.fullmatch(r"s[0-9]{2}-[a-z0-9-]+-s42", name)
        and published["status"] == "complete"
        and published["split"] == "development"
        and published["seed"] == 42
        and published["step"] == 512
        and published["positions"] == 268435456
        and published["world"] == 8
        and receipt["id"] == name,
        "expected a closed development screen",
    )
    spec_file = private / "ledger" / name / "001" / "spec.json"
    original = review.load(spec_file)
    check(sha(spec_file) == receipt["spec"] and original["id"] == name, "changed screen recipe")
    extended = config.Recipe(**matrix.extend(original)["config"])
    check(
        config.Recipe(**original["config"]).fixed() == extended.fixed() == published["recipe"],
        "changed optimizer or model",
    )
    folder = private / "results" / name
    side = folder / "step-000512.json"
    before = review.load(side)
    check(
        before["recipe"] == published["recipe"]
        and before["sha256"] == published["checkpoint"]
        and before["source"] == published["source"]
        and before["release_sha256"] == receipt["release"]
        and before["world"] == 8
        and before["seed"] == 42
        and not before.get("blocked"),
        "checkpoint differs from published receipt",
    )
    check(before == evidence.checked_payload(folder, 512, extended), "changed replayed payload")
    return dict(report=sha(report), checkpoint=before["sha256"], receipt=digest(before))


def replay(private, reports):
    check(
        private.resolve() == private and reports and len(set(reports)) == len(reports),
        "invalid rehearsal inputs",
    )
    checked = {f.stem: one(private, f) for f in sorted(reports)}
    check(len(checked) == len(reports), "duplicate arm")
    return dict(
        implementation=sha(Path(__file__).resolve()),
        verifier=review.source(),
        verification="embedded cursor, tensor layouts and optimizer counters",
        split="development",
        step=512,
        seed=42,
        continuation=False,
        approved=False,
        checked=checked,
        count=len(checked),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("reports", type=Path, nargs="+")
    args = cli.parse_args()
    print(json.dumps(replay(args.private, args.reports), allow_nan=False, sort_keys=True, indent=2))
