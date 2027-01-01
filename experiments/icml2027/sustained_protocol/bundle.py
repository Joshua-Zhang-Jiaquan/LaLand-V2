"""Replay both private measurement folders before using a performance reading."""

import argparse
from hashlib import sha256
from pathlib import Path
import stat

from generated_device import bundle as previous
from . import validate
from .entry import STEPS, RID, canonical, pin, require, check_review, spec

EVENTS = tuple(f"event-{n:03d}" for n in range(1, STEPS + 1))
ORDER = ("manifest", "review", "spec", "entered", *EVENTS, "report", "summary", "exit")


def basis(folder, review, meta):
    """Load a passed, authenticated, earlier numerical result for this exact release."""
    check_review(review)
    prior = review["prior"]
    summary, receipt = previous.replay(folder, prior["ticket"], prior["receipt"])
    original, ticket = previous._blob(folder / "manifest.json")
    earlier, original_review = previous._blob(folder / "review.json")
    raw, report_pin = previous._blob(folder / "report.json")
    require(
        ticket == prior["ticket"] and receipt == prior["receipt"]
        and original_review == original["review"] and earlier["closed"] == review["closed"]
        and report_pin == prior["report"] and summary["passed"]
        and meta["commit"] == original["commit"]
        and meta["release"] == original["release"] == review["release"],
        "require successful numerical comparison on this release and reader roster",
    )
    return raw


def _check_dir(folder, names):
    require(
        folder.resolve(strict=True) == folder and folder.is_dir()
        and not folder.stat().st_mode & 0o077
        and {p.name for p in folder.iterdir()} == names,
        "unexpected throughput folder",
    )
    log = (folder / "worker.log").lstat()
    require(stat.S_ISREG(log.st_mode) and log.st_nlink == 1 and not log.st_mode & 0o077,
            "invalid throughput worker log")


def replay(folder, arithmetic, ticket, expected=None):
    """Authenticate every event and rederive the complete timing summary."""
    require(pin(ticket) and (expected is None or pin(expected)), "invalid digest")
    names = {name + ".json" for name in ORDER} | {"worker.log"}
    _check_dir(folder, names)
    data, hashes = {}, {}
    for name in ORDER:
        data[name], hashes[name] = previous._blob(folder / (name + ".json"))
    receipt = sha256(canonical(hashes)).hexdigest()
    require(hashes["manifest"] == ticket and expected in (None, receipt),
            "changed measurement receipt")
    meta, review = data["manifest"], data["review"]
    check_review(review)
    require(
        set(meta) == {"commit", "release", "name", "spec", "review", "phase",
                      "created", "before", "inputs"}
        and pin(meta["commit"]) and meta["name"] == RID + "/001"
        and meta["phase"] == "diagnose" and meta["inputs"] == {}
        and type(meta["before"]) is int and meta["before"] == 0
        and type(meta["created"]) is int and meta["created"] > 0
        and meta["release"] == review["release"]
        and hashes["spec"] == meta["spec"] == review["trial"]
        and hashes["review"] == meta["review"]
        and canonical(data["spec"]) == canonical(spec()),
        "changed profile binding",
    )
    start, end = data["entered"].get("started_ns"), data["exit"].get("ended_ns")
    require(
        type(start) is type(end) is int and 0 < start < end
        and end - start <= spec()["minutes"] * 60_000_000_000
        and canonical(data["entered"]) == canonical(dict(manifest=ticket, started_ns=start))
        and canonical(data["exit"]) == canonical(
            dict(manifest=ticket, status=0, entered_ns=start, ended_ns=end)),
        "missing successful exit",
    )
    prior = basis(arithmetic, review, meta)
    report = data["report"]
    summary = validate(report, prior)
    require(canonical(data["summary"]) == canonical(summary), "changed rate or eligibility")
    require(all(start <= w["start_ns"] < w["end_ns"] <= end for w in report["workers"]),
            "worker outside launcher window")
    require(
        all(canonical(data[key]) == canonical(dict(manifest=ticket, event="update", **update))
            for key, update in zip(EVENTS, report["updates"], strict=True)),
        "per-update observation disagrees",
    )
    _check_dir(folder, names)
    return dict(**summary, launcher_seconds=(end - start) / 1e9), receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--arithmetic", type=Path, required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--receipt")
    args = parser.parse_args()
    result, receipt = replay(args.work, args.arithmetic, args.manifest, args.receipt)
    print(canonical(dict(summary=result, receipt=receipt)).decode())
