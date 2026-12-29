"""Join a closed post hoc development measurement to the committed screen reports."""

import argparse
import re
from pathlib import Path

from ops.controller import require, read, digest, save
from ops.report import attempt
from campaign.matrix import ANCHORS
from campaign.anchor import compare
from .screens import ORIGIN

READER_COMMIT = "2ba9e0524ddb13ee7ffa1dca43ff5fa9f21596add68cd3f16beaec7ccfe29177"


def bind(results, screens, inputs):
    require(len(results) == len(screens) == len(inputs) == 3, "incomplete anchor inventory")
    for result, label in zip(results, ANCHORS, strict=True):
        s = screens[label]
        checkpoint = result["checkpoint"]
        name = f"s{label}-s42"
        require(
            result["split"] == "development"
            and s["recipe"]["id"] == checkpoint["arm"] == name
            and checkpoint["sha256"] == s["checkpoint"] == inputs[f"results/{name}/step-000512.pt"]
            and s["step"] == checkpoint["step"] == 512
            and s["positions"] == checkpoint["positions"] == 268435456,
            "different training checkpoint",
        )


def audit(private, pilot, reports, decision, name):
    from evaluation import route_replay
    from content_reader import replay as reader

    require(name in ("score-routes", "score-content"), "unsupported diagnostic")
    screens = {label: read(reports / f"s{label}-s42.json") for label in ANCHORS}
    require(read(decision) == compare(screens), "unlocked anchor")
    folder, spec, metadata = attempt(private, name)
    work = private / "ledger" / name / "001"
    raw = (work / "worker.log").read_text()
    marker = digest(folder / "complete.json")
    content = name == "score-content"
    require(
        metadata["attempts"] == 1
        and metadata["commit"] == (READER_COMMIT if content else ORIGIN)
        and spec["phase"] == "evaluate"
        and spec["kind"] == "score",
        "unknown replay release",
    )
    if content:
        require(
            re.findall(r"complete.json sha256 ([0-9a-f]{64})", raw) == [marker],
            "receipt not logged",
        )
        results = reader.readback(folder, marker, data=pilot)
        report = reader.matched(results)
    else:
        commitments = re.findall(r"verified route summary ([0-9a-f]{64})", raw)
        require(
            len(commitments) == 3
            and commitments == [r["aggregate"] for r in read(folder / "index.json")["entries"]],
            "route summary log",
        )
        payload = route_replay.readback(folder, marker, data=pilot)
        report = route_replay.matched(payload)
        results = [public for public, _ in payload]
    bind(results, screens, read(work / "manifest.json")["inputs"])
    return dict(
        **report, receipt=metadata, aggregate_commitment=marker, anchor_digest=digest(decision)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("private", "pilot", "reports", "decision", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--name", choices=["score-routes", "score-content"], required=True)
    args = cli.parse_args()
    save(
        args.out,
        audit(args.private, args.pilot, args.reports, args.decision, args.name),
        exclusive=True,
    )
