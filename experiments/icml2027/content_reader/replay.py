"""Authenticate completed receipts and recompute all aggregate claims without inference."""

import argparse
import json
import math
import os
from pathlib import Path

from data import check, save, read
from evaluation import development as dev, linked, route_replay as sealed
from . import panel, report, receipts


def verify_inputs(raw, root):
    """Optional independent reconstruction restricted to the development panel."""
    docs = dev.panel(root)
    for row in raw["language"]:
        x = docs[dev.DOMAINS.index(row["domain"]), row["id"], :16384]
        check(
            dev._digest(x) == row["source"] and dev._digest(x[-dev.SUFFIX :]) == row["suffix"],
            "language document mismatch",
        )
    for row in raw["bindings"]:
        ident = row["identity"]
        d = dev.DOMAINS.index(ident["domain"])
        expected, _, _ = panel.inputs(docs[d, ident["id"]], d, ident["id"])
        check(ident == expected, "binding input mismatch")
    expected = [r for r, _, _ in linked.documents(root, 0, 1)]
    check(
        [{k: d[k] for k in ("id", "domain", "fingerprint", "task")} for d in raw["linked"]]
        == expected,
        "linked input mismatch",
    )


def readback(directory, digest, *, data=None):
    code = receipts.sources()
    files = sealed._receipt(directory, digest)
    index = sealed._artifact(directory, "index.json", files)
    entries = index["entries"]
    check(
        index["split"] == "development"
        and index["protocol"] == report.VERSION
        and index["sources"] == code
        and set(files) == {"index.json", *(f"{i:03d}/complete.json" for i in range(len(entries)))},
        "unexpected scoring inventory or source",
    )
    receipts.validate_entries(entries)
    runs = []
    for i, entry in enumerate(entries):
        name = f"{i:03d}"
        check(
            entry["directory"] == name and files[name + "/complete.json"] == entry["complete"],
            "unbound child receipt",
        )
        child = directory / name
        inventory = sealed._receipt(child, entry["complete"])
        check(
            set(inventory) == {"aggregate.json", "rows.json"}
            and inventory["aggregate.json"] == entry["aggregate"],
            "unbound child artifacts",
        )
        result = sealed._artifact(child, "aggregate.json", inventory)
        raw = sealed._artifact(child, "rows.json", inventory)
        worker = result["worker"]
        check(
            result["split"] == "development"
            and result["protocol"] == report.VERSION
            and result["checkpoint"] == entry["checkpoint"]
            and result["sources"] == code
            and worker["world"] == 8
            and worker["precision"] == "bf16"
            and all(
                math.isfinite(worker[k]) and worker[k] > 0
                for k in ("worker_seconds", "peak_reserved_gib")
            ),
            "changed development worker",
        )
        computed = report.summarize(raw, result["checkpoint"]["retrieval"])
        check(
            result["results"] == computed and computed["paired_inputs"] == entry["paired_inputs"],
            "aggregate does not reconstruct from private records",
        )
        if data is not None:
            verify_inputs(raw, data)
        runs.append(result)
    return runs


def matched(runs):
    receipts.validate_entries(
        [
            dict(checkpoint=r["checkpoint"], paired_inputs=r["results"]["paired_inputs"])
            for r in runs
        ]
    )
    check(
        len(runs) == 3 and all(r["sources"] == runs[0]["sources"] for r in runs),
        "require all three matched frozen checkpoints",
    )
    return dict(
        split="development",
        protocol=report.VERSION,
        exploratory=True,
        anchors={r["checkpoint"]["arm"]: r for r in runs},
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--run", nargs=2, action="append", metavar=("OUT", "COMPLETE_SHA256"), required=True
    )
    cli.add_argument("--data", type=Path, help="optionally verify development input digests")
    cli.add_argument("--matched", type=Path, help="new aggregate-only three-checkpoint review path")
    args = cli.parse_args()
    os.umask(0o077)
    runs = []
    for path, sha in args.run:
        runs.extend(readback(Path(path), sha, data=args.data))
    if args.matched:
        check(not args.matched.exists(), "choose a fresh aggregate review path")
        result = matched(runs)
        save(args.matched, result)
        check(read(args.matched) == result, "review write mismatch")
    print(
        json.dumps(
            dict(
                verified=len(runs), matched=bool(args.matched), reader=receipts.sources()["reader"]
            )
        )
    )


if __name__ == "__main__":
    main()
