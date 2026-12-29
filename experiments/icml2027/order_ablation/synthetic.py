"""Synthetic address-only replay on the panel fixed before the order intervention."""

import argparse
import json
import os
from pathlib import Path

import torch

from chain_dev.mix import Frozen
from chain_pointer import receipts
from chain_transfer import audit, gated_training as gt
from data import check
from layout_transfer import evaluate
from layout_transfer.adapters import frozen_addresses
from . import train

ARTIFACT = "787b69cd38fcf63693dccfda41ec0f9acc609f10f018545dd551501b570259d1"
PANEL = "7263d41e5560646c9328309cd9ad1ad010bbfecb276871641fb1c6f63bd1b231"


def reader(previous, new):
    model = Frozen(previous)
    check(gt.hash_file(new) == ARTIFACT, "changed ablation")
    data = json.loads(new.read_bytes())
    check(data["reader"] == receipts.STATE and data["control"] == audit.ARTIFACT
          and data["sources"] == gt.code() and data["protocol"] == train.VERSION
          and data["trainer"] == gt.hash_file(train.__file__), "sources changed")
    coef = torch.tensor(data["coefficients"], dtype=torch.float64)
    check(coef.shape == (17,) and coef[-1] == 0 and torch.isfinite(coef).all(), "ablation")
    model.coef = coef
    return model


def replay(previous, new, panel):
    check(gt.hash_file(panel) == PANEL, "wrong baseline")
    a = json.loads(panel.read_bytes())
    selected = reader(previous, new)
    out = evaluate(frozen_addresses(selected), baseline="protected_both")
    for name in ("protected_both", "protected_first", "protected_reversed",
                 "lexical_both", "lexical_first"):
        check(out["methods"][name] == a["methods"][name], "baseline changed")
    check(a["manifest_sha256"] == out["manifest_sha256"] and a["selector_sha256"] == audit.ARTIFACT,
          "unmatched design")
    out["selector_sha256"] = ARTIFACT
    out["control_panel_sha256"] = PANEL
    return out


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "ablation", "panel", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    a = cli.parse_args()
    report = replay(a.reference, a.ablation, a.panel)
    with a.out.open("x") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
    print("synthetic", gt.hash_file(a.out))
