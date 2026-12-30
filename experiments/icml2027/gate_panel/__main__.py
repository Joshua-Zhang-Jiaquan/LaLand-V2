"""Read the six authenticated step-512 screens and save only aggregate results."""

import argparse
from pathlib import Path

from analysis_dev.screens import SUBJECT, verify_screen
from campaign.matrix import catalog, experiment
from factorial_dev.effects import check
from ops.controller import digest, read, save
from training.config import Recipe

from . import LABELS, PROTOCOL
from .analysis import summarize
from .verify import verify


def build(private, reports):
    recipes = catalog()
    rows, members = {}, {}
    stream = None
    for slot, label in LABELS.items():
        row, ident = verify_screen(private, reports, label, recipes[label])
        spec = experiment(label, recipes[label], SUBJECT)
        path = reports / (spec["id"] + ".json")
        check(
            read(path)["recipe"] == Recipe(**spec["config"]).fixed()
            and digest(path) == ident["report"],
            "unmatched gate recipe",
        )
        current = (ident["data"], ident["screen"], ident["source"])
        if stream is None:
            stream = current
        check(current == stream and row["decoder"] == "diffusion", "unmatched training or decoder")
        rows[slot] = row
        members[slot] = {k: ident[k] for k in ("report", "checkpoint")}
    result = dict(protocol=PROTOCOL, members=members, effects=summarize(rows))
    verify(result, reports)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("private", "reports", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    save(args.out, build(args.private, args.reports), exclusive=True)
