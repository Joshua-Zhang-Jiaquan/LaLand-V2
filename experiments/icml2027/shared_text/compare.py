"""Pair scalar reader snapshots only after authenticating the common text panel."""

import argparse
import json
import math
from pathlib import Path

PANEL = "a3c6a92a861ad2d8f3b47816bda943abada4b577ed04054a35c214d36245df44"
BYTES = dict(english=4479, chinese=3867, math=3721, qa=3245)
ROSTER = ("F1", "F2", "H1", "H2")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def validate(r):
    check(
        r["documents"] == 16
        and r["panel"] == PANEL
        and r["targets"] == 256
        and r["width"] == 4096,
        "different text scope",
    )
    domains = r["domains"]
    check(
        {k: v["bytes"] for k, v in domains.items()} == BYTES,
        "byte denominators changed",
    )
    rates = [v["bpb"] for v in domains.values()]
    check(
        all(math.isfinite(v) and v > 0 for v in rates)
        and abs(math.fsum(rates) * 0.25 - r["macro_bpb"]) < 1e-12,
        "different macro BPB",
    )


def pair(readers, reference, prior, checkpoints):
    validate(prior)
    validate(reference)
    info = reference["registration"]["info"]
    check(
        info["model"] == "Qwen/Qwen3.5-4B"
        and info["text_parameters"] == 4205751296
        and reference["split"] == "development"
        and reference["registration"]["panel"] == PANEL,
        "wrong reference",
    )
    check(
        all(
            reference[k] == prior[k]
            for k in ("domains", "macro_bpb", "panel", "documents", "width", "targets")
        )
        and all(
            info[k] == prior[k]
            for k in ("model", "text_parameters", "tokenizer", "revision", "checkpoint")
        ),
        "reference mismatch",
    )
    check(
        checkpoints["step"] in (4096, 6144, 8834) and set(readers) == set(ROSTER),
        "unmatched readers",
    )
    effects = {}
    for arm, r in readers.items():
        validate(r)
        validate(r["copy_off"])
        meta = r["identity"]
        check(
            meta["cycle"] == 4
            and meta["arm"] == arm
            and meta["step"] == checkpoints["step"]
            and meta["positions"] == checkpoints["positions"]
            and meta["seed"] == 42
            and meta["checkpoint"] == checkpoints["readers"][arm]["checkpoint"]
            and r["split"] == "development"
            and r["precision"] == reference["registration"]["precision"] == "cpu-bf16"
            and r["text_parameters"] == 200693283,
            "incorrect checkpoint or scoring path",
        )
        effects[arm] = dict(
            pointer_gain_bpb=r["copy_off"]["macro_bpb"] - r["macro_bpb"],
            gap_to_reference_bpb=r["macro_bpb"] - reference["macro_bpb"],
        )
    check(
        len({r["identity"]["checkpoint"] for r in readers.values()}) == 4
        and all(
            len({r["identity"][k] for r in readers.values()}) == 1
            for k in ("release", "source")
        ),
        "incompatible training run",
    )
    return dict(
        step=checkpoints["step"],
        positions=checkpoints["positions"],
        readers=readers,
        reference=reference,
        contrasts=effects,
        split="development",
    )


def build(step, folder, reference, milestones):
    rows = {
        role: json.loads((folder / f"shared-{role}-{step}.json").read_bytes())
        for role in ROSTER
    }
    chosen = [
        row
        for row in json.loads(milestones.read_bytes())["milestones"]
        if row["step"] == step
    ]
    check(len(chosen) == 1, "missing checkpoint receipts")
    prior = (
        Path(__file__).resolve().parents[3]
        / "results/icml2027/cycle-two/qwen4b-development.json"
    )
    return pair(
        rows,
        json.loads(reference.read_bytes()),
        json.loads(prior.read_bytes()),
        chosen[0],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "reference", "milestones"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    print(
        json.dumps(
            build(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
