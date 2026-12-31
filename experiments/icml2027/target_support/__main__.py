"""Reconcile every lexical prefix and both private receipts before releasing statistics."""

import argparse
import json
from pathlib import Path

from bridge_probe import control, index
from data import check, sha
from evaluation.long_context import digest
from remote_cues import __main__ as source
from remote_cues.paired import strict

from . import classify, summarize

PIN = "3d85e5ffcb0ea8dea0312762a4f113732c1f1ef519f7578cc1ab2c2b50dbd89f"
HERE = Path(__file__).parent


def run(pilot, root, private):
    path = HERE.parent / "remote_cues/evidence"
    paired = path / "paired-2048.json"
    check(sha(paired) == PIN, "changed paired evidence")
    match = json.loads(paired.read_bytes())
    check(
        match["step"] == 2048
        and match["split"] == "development"
        and match["seed"] == 42,
        "different pairing",
    )
    identities = {}
    records = []
    labels = None
    for arm, p in zip(("F1", "F2"), private, strict=True):
        prior = json.loads((path / (arm.lower() + "-2048.json")).read_bytes())
        check(digest(prior) == match["inputs"][arm], "wrong original scores")
        h = match["checkpoints"][arm]
        _, binding, docs, _ = source.verified(root, pilot, 2048, arm, h)
        inputs, chain = source.snapshot(p, prior["receipt"], True)
        check(
            inputs[0] == binding == prior["binding"]
            and chain.hexdigest() == prior["receipt"],
            "unverified cases",
        )
        if labels is None:
            labels = [classify(x) for x in docs]
        identities[arm] = chain.hexdigest()
        rows = []
        for i, item in enumerate(inputs[1:]):
            check(
                set(item) == {"ordinal", "data"} and item["ordinal"] == i,
                "misaligned document",
            )
            strict(item["data"])
            rows.append(item["data"])
        check(source.summary.describe(rows) == prior["groups"], "different aggregate")
        records.append(rows)
    results = summarize(labels, records)
    for name, old in match["groups"].items():
        for field in ("mean", "first"):
            data = results[field][name]
            check(
                data["blocks"] == old["blocks"]
                and data["documents"] == old["documents"],
                "different population",
            )
            for key in (
                "F1_address",
                "F2_address",
                "F1_remaining",
                "F2_remaining",
                "extra_address",
                "F1_context",
                "F2_context",
            ):
                check(
                    abs(
                        data["effects"][key]["conditional"]
                        - old[field][key]["estimate"]
                    )
                    < 1e-10,
                    "paired mean changed",
                )
    return dict(
        split="development",
        step=2048,
        paired=PIN,
        receipt=identities,
        implementation=digest(
            [
                sha(p)
                for p in (
                    HERE / "DESIGN.md",
                    HERE / "__init__.py",
                    __file__,
                    source.__file__,
                    control.__file__,
                    index.__file__,
                )
            ]
        ),
        classifications=digest(labels),
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("pilot", "root"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument(
        "--private", nargs=2, type=Path, required=True, metavar=("F1", "F2")
    )
    print(
        json.dumps(
            run(**vars(parser.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
