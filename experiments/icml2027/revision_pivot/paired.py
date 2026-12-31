"""Reopen both frozen histories and score raw predictions against the current layouts."""

import argparse
import json
from pathlib import Path

import torch

from data import check, sha
from evaluation.long_context import digest
from . import aggregate, run


def paired(root, pilot, expected, private, receipt):
    evidence = {}
    records = {}
    for arm, pin, data, proof in zip(
        ("H1", "F2"), expected, private, receipt, strict=True
    ):
        packet, observations = run.run(
            root, pilot, arm, pin, data, receipt=proof, replay=True
        )
        check(
            packet["receipt"] == proof
            and packet["registration"]["parent"]["identity"]["checkpoint"] == pin,
            "wrong reader",
        )
        evidence[arm] = packet
        records[arm] = observations
    a, b = [pkt["registration"] for pkt in evidence.values()]
    check(
        {k: v for k, v in a.items() if k != "parent"}
        == {k: v for k, v in b.items() if k != "parent"},
        "panel or implementation mismatch",
    )
    check(
        {k: v for k, v in a["parent"].items() if k != "identity"}
        == {k: v for k, v in b["parent"].items() if k != "identity"},
        "parent panel changed",
    )
    check(
        a["parent"]["identity"]["checkpoint"] != b["parent"]["identity"]["checkpoint"],
        "duplicate weights",
    )
    check(
        {
            k: v
            for k, v in a["parent"]["identity"].items()
            if k not in ("arm", "checkpoint")
        }
        == {
            k: v
            for k, v in b["parent"]["identity"].items()
            if k not in ("arm", "checkpoint")
        },
        "training mismatch",
    )
    return dict(
        split="development",
        readers=evidence,
        scorer=digest([sha(aggregate.__file__), sha(__file__)]),
        effects=aggregate.summarize(records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "pilot"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("expected", "receipt", "private"):
        parser.add_argument(
            "--" + key,
            metavar=("H1", "F2"),
            type=Path if key == "private" else str,
            required=True,
            nargs=2,
        )
    torch.set_num_threads(1)
    print(
        json.dumps(
            paired(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
