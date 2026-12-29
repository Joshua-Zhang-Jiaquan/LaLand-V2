"""Run the public protected-search baseline and apply the veto on unchanged support."""

import numpy as np
import torch

from chain_pointer.reader import read_prefix
from layout_transfer import evaluate
from layout_transfer.adapters import routes
from layout_transfer.panel import PAGE
from layout_transfer.score import Readout
from .gate import RULES, active, decide, require


def address_controls(prefix, reading):
    """Attach vetoes to a supplied CPU address readout. No regenerated IDs are inferred."""
    require(reading.initial is None and reading.generated is None, "address-only interventions")
    q = torch.from_numpy(prefix[:, -PAGE:].astype(np.int64, copy=True))
    raw = torch.from_numpy(reading.address.astype(np.int64, copy=True))
    result = {"raw": reading}
    for mode in RULES:
        keep = decide(q, raw, mode).accepted
        gated = torch.where(keep[:, None], raw, -1).numpy()
        result[mode] = Readout(reading.pages, gated, reading.used)
    return result


def public(net):
    slots = active(net)

    @torch.inference_mode()
    def callback(prefix):
        require(torch.get_num_threads() == 1, "one CPU thread required")
        _, pages = routes(prefix)
        clean = torch.from_numpy(prefix.astype(np.int64, copy=True))
        out = {}
        for code in ("first", "both"):
            selected = pages.copy()
            if code == "first":
                selected[:, 1] = -1
            pair = read_prefix(clean, torch.from_numpy(selected))
            ids = net(pair).top(pair)[:, slots].numpy()
            controls = address_controls(prefix, Readout(pages, ids, selected >= 0))
            out.update({code + "_" + k: v for k, v in controls.items()})
        return out

    return callback


def measure(net):
    result = evaluate(public(net), baseline="both_raw")
    for name, row in result["methods"].items():
        require(not row["generation"], "not a generation study")
        for condition, r in row["conditions"].items():
            del r["by_layout"]
            other = result["methods"][name.split("_")[0] + "_raw"]["conditions"][condition]
            for key in (
                "route_complete",
                "support_complete",
                "used_two",
                "reply_first",
                "reply_second",
            ):
                require(r["counts"].get(key) == other["counts"].get(key), "changed support")
        del row["within_condition"], row["companion_effects"]
        if name != "both_majority":
            del row["versus_baseline"]
    return result
