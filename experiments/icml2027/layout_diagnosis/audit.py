"""Diagnostic intervention on one selector feature. No training or model generation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from chain_dev.mix import Frozen
from chain_pointer.reader import read_prefix
from chain_transfer import audit, selector
from layout_transfer import evaluate
from layout_transfer.adapters import frozen_addresses
from layout_transfer.panel import require
from layout_transfer.score import Readout
from pair_pointer import frozen_reader


def policies(pair, coef):
    """Keep the two actual support sets and every ID unchanged, replace the last bit only."""
    x = selector.features(pair)
    require(torch.get_num_threads() == 1 and x.device.type == coef.device.type == "cpu",
            "one CPU thread required")
    require(x.dtype == coef.dtype == torch.float64 and coef.shape == (17,)
            and torch.isfinite(coef).all(), "unexpected selector")
    require(np.array_equal(x.numpy(), audit.independent_features(pair)),
            "independent feature mismatch")
    valid = pair.positions[:, 1] >= 0

    def apply(bit):
        z = x.clone()
        z[:, -1] = bit
        return (((z @ coef[1:] + coef[0]) > 0) & valid).numpy()

    lo, hi = apply(0), apply(1)
    observed = selector.apply(pair, coef)[1].numpy()
    require(np.array_equal(observed, np.where(x[:, -1].numpy().astype(bool), hi, lo)),
            "selector decision mismatch")
    return dict(observed=observed, earlier=lo, later=hi)


def intervene(orig, coef):
    """Evaluate both potential decisions for the same prepared protected pair."""

    @torch.inference_mode()
    def read(prefix):
        out = orig(prefix)
        one = out["protected_first"]
        two = out["protected_both"]
        chosen = out["protected_selected"]
        pages = two.pages
        require(all(np.array_equal(pages, x.pages) for x in (one, chosen)), "changed page order")
        pair = read_prefix(torch.from_numpy(prefix.astype(np.int64, copy=True)),
                           torch.from_numpy(pages.copy()))
        decisions = policies(pair, coef)
        arms = {"both": two}
        for label, use in decisions.items():
            retained = pages >= 0
            retained[:, 1] = use
            ids = np.where(use[:, None], two.address, one.address)
            if label == "observed":
                require(np.array_equal(retained, chosen.used)
                        and np.array_equal(ids, chosen.address), "unreconciled address")
            arms[label] = Readout(pages.copy(), ids, retained)
        return arms

    return read


def build(path, mode):
    require(mode in ("panel", "chronology"), "unregistered mode")
    reader = Frozen(path)
    if mode == "panel":
        r = evaluate(frozen_addresses(reader, companion=frozen_reader()), baseline="protected_both")
    else:
        callback = intervene(frozen_addresses(reader), reader.coef)
        r = evaluate(callback, baseline="observed")
        r["intervention"] = "post-hoc-selector-order-bit-only"
    r["selector_sha256"] = audit.ARTIFACT
    return r


def reconcile(panel, chronology):
    """Never treat the post hoc intervention as an independently registered panel."""
    require(panel["baseline"] == "protected_both" and chronology["baseline"] == "observed"
            and chronology["intervention"] == "post-hoc-selector-order-bit-only"
            and chronology["selector_sha256"] == panel["selector_sha256"] == audit.ARTIFACT
            and panel["split"] == "synthetic-development", "condition mismatch")
    for k in ("manifest_sha256", "version", "cases_per_method", "independent_families",
              "bootstrap", "split", "source_offsets", "query_left_shifts"):
        require(panel[k] == chronology[k], "design mismatch")
    for a, b in (("protected_both", "both"), ("protected_selected", "observed")):
        for k in ("conditions", "companion_effects", "within_condition"):
            require(panel["methods"][a][k] == chronology["methods"][b][k],
                    "control changed during intervention")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selector", type=Path, required=True)
    cli.add_argument("--mode", choices=("panel", "chronology"), required=True)
    cli.add_argument("--panel", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    require((a.mode == "chronology") == (a.panel is not None), "supply panel for chronology only")
    result = build(a.selector, a.mode)
    if a.panel:
        reconcile(json.loads(a.panel.read_bytes()), result)
    payload = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    with a.out.open("xb") as file:
        file.write(payload)
    print(a.mode, hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
