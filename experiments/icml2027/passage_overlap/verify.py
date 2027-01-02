"""Validate the aggregate against the three frozen systems and fixed history order."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re

import numpy as np

from history_profile import GROUPS, bucket
from short_report_262 import keys, require

from . import BASES, EDIT, header, parent, report, wire


def assemble(histories, results, witness):
    """Group target events only after predictions have been made."""
    groups = np.stack([bucket(x) for x in histories])
    s = report.summarize(results, groups)
    return validate(dict(source=header(), witness=witness, comparison=s))


def validate(d):
    keys(d, ("source", "witness", "comparison"))
    require(wire(d["source"]) == wire(header()), "unexpected panel or implementation")
    w = d["witness"]
    keys(w, ("receipts", "records", "replayed", "panel_digest", "linked_targets"))
    require(type(w["records"]) is int and type(w["replayed"]) is int
            and w["records"] == w["replayed"] == 64
            and isinstance(w["receipts"], str) and re.fullmatch("[a-f0-9]{64}", w["receipts"]),
            "incomplete replay")
    for key in ("panel_digest", "linked_targets"):
        require(w[key] == d["source"][key], "incorrect alignment")
    summary = report.validate(d["comparison"])
    earlier = parent()["outcomes"]["mid"]
    old = {v["path"]: v for v in earlier["losses"]}
    matched = {r["anchor"]: r for r in summary["losses"] if r["arm"] == "base"}
    for k in BASES:
        for field in ("mean", "domains"):
            require(matched[k][field] == old[k][field], "different frozen forecast")
        require([summary["groups"][k][g]["targets"] for g in GROUPS] == [14174, 24, 946, 1240],
                "different recurrence profile")
    work = summary["work"]
    require(work["edits"] == len(EDIT) and work["prefixes"] == sum(j + 1 for j in EDIT),
            "missing prefix comparisons")
    return d


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("file", type=Path)
    data = cli.parse_args().file.read_bytes()
    record = json.loads(data)
    require(data == wire(record), "noncanonical result")
    print(report.render(validate(record)["comparison"]), end="")
