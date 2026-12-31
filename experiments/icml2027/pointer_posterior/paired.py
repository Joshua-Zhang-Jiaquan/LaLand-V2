"""Replay both private archives before computing matched reader and effect contrasts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from address_state import analysis as registered
from donor_65.members import require, sha
from . import panel, qualify, stats


def distribution(values):
    """Post hoc descriptors only. No document is removed from any primary metric."""
    x = np.asarray(values)
    require(x.shape == (registered.TOTAL,) and np.isfinite(x).all(), "bad differences")
    rows = x.reshape(4, registered.N)
    means = rows.mean(1)
    # Balance domains even after removing exactly one document.
    deltas = (means[:, None] - rows) / (4 * (registered.N - 1))
    remove_one = x.mean() + deltas
    return dict(
        median=float(np.median(x)),
        percentiles_10_90=np.quantile(x, [0.1, 0.9]).tolist(),
        ties_at_abs_1e_minus_12=int((np.abs(x) <= 1e-12).sum()),
        leave_one_document_range=[float(remove_one.min()), float(remove_one.max())],
        leave_one_domain=dict(
            zip(registered.DOMAINS, ((means.sum() - means) / 3).tolist(), strict=True)
        ),
    )


def exploratory(data):
    """Secondary comparisons specified after seeing the F2 16K aggregate."""
    draws = registered.bootstrap()
    results = {}
    for slot in stats.PARTS:
        effects = {}
        for arm in ("F1", "F2"):
            x = data[arm][1][slot]
            effects[arm] = dict(
                static_minus_reset=x["static"] - x["reset"],
                short_minus_static=x["short"] - x["static"],
                short_minus_reset=x["short"] - x["reset"],
                native_minus_static=x["native"] - x["static"],
                native_minus_reset=x["native"] - x["reset"],
                cued_minus_reset=x["cued"] - x["reset"],
                address_mix_minus_static=x["address_mix"] - x["static"],
                address_mix_minus_reset=x["address_mix"] - x["reset"],
            )
            if slot == "first":
                require(
                    np.max(np.abs(effects[arm]["static_minus_reset"])) < 1e-10,
                    "changed initial weights",
                )
        effects["F2_minus_F1"] = {
            k: effects["F2"][k] - v for k, v in effects["F1"].items()
        }
        results[slot] = {
            a: {n: registered.contrast(x, draws) for n, x in tests.items()}
            for a, tests in effects.items()
        }
    return results


def join(data):
    require(set(data) == {"F1", "F2"}, "need both readers")
    inputs, descriptors = {}, {}
    for arm in ("F1", "F2"):
        result, means = data[arm]
        b = result["binding"]
        source = qualify.binding(arm)
        require(
            b["split"] == "development"
            and b["panel"] == registered.PANEL
            and b["model"] == source["identity"]
            and b["inputs"] == source["evidence"]
            and b["proof"] == panel.PROOF
            and b["reference"] == panel.REFERENCE
            and b["prior"] == registered.PINS[arm + "-8834"]
            and b["precision"] == "cpu-bf16"
            and b["version"] == "shared-pointer-v1",
            "paired identity",
        )
        require(
            result["documents"] == registered.TOTAL
            and result["targets"] == registered.TOTAL * 256
            and result["seed"] == 42
            and result["draws"] == registered.DRAWS
            and result["domains"] == 4,
            "paired units",
        )
        for k, v in stats.summary(
            means, result["usage"], registered.bootstrap()
        ).items():
            require(result[k] == v, "paired output differs from observations")
        content = (
            json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode()
        inputs[arm] = dict(
            sha256=sha256(content).hexdigest(),
            receipt=result["receipt"],
            checkpoint=b["model"]["checkpoint"],
        )
        descriptors[arm] = {
            k: distribution(v)
            for k, v in stats.differences(means["all"]).items()
            if k
            in (
                "cued_minus_posterior",
                "static_minus_posterior",
                "reset_minus_posterior",
                "short_minus_posterior",
            )
        }
    a, b = (data[k][0]["binding"] for k in ("F1", "F2"))
    require(
        a["implementation"] == b["implementation"]
        and all(
            a["model"][k] == b["model"][k]
            for k in ("positions", "step", "source", "release", "seed", "cycle")
        ),
        "unmatched readers",
    )
    differences = stats.interaction(data["F1"][1], data["F2"][1])
    for slot, block in differences.items():
        first, second = (data[k][0]["results"][slot] for k in ("F1", "F2"))
        require(
            abs(
                block["F1_minus_F2_posterior"]["mean"]
                - (first["nll"]["posterior"] - second["nll"]["posterior"])
            )
            < 1e-10,
            "reader sign",
        )
        for k, row in block["F2_minus_F1_effects"].items():
            target = second["contrasts"][k]["mean"] - first["contrasts"][k]["mean"]
            require(abs(row["mean"] - target) < 1e-10, "interaction sign")
    return dict(
        inputs=inputs,
        implementation=sha(Path(__file__)),
        panel=registered.PANEL,
        split="development",
        documents=registered.TOTAL,
        targets_per_reader=registered.TOTAL * 256,
        seed=42,
        draws=registered.DRAWS,
        step=8834,
        paired=differences,
        exploratory=descriptors,
        posthoc=exploratory(data),
    )


def study(root, pilot, archive, first, second):
    data = {}
    for arm, receipt in (("F1", first), ("F2", second)):
        folder = archive / ("prob-2ptr-" + arm + "-8834")
        data[arm] = panel.study(root, pilot, archive, folder, arm, receipt, True)
    return join(data)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for arg in ("root", "pilot", "archive"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("first", "second"):
        parser.add_argument("--" + arg, required=True)
    print(
        json.dumps(
            study(**vars(parser.parse_args())),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
