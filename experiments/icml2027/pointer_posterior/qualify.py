"""Qualification on the first three committed calibration rows, prior to any new development scoring."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from address_state.analysis import PINS, PANEL
from copy_state import training, __main__ as fitting
from cued_gate import reader
from distant_sums import custody, reader as native
from donor_65.members import require, sha, read
from window_gain import digest
from . import scoring, probability, network

HERE = Path(__file__).resolve().parent
ARMS = ("F2", "F1")


def binding(arm):
    require(arm in ARMS, "unknown arm")
    key = f"{arm}-8834"
    registered = read(
        HERE.parent / "cued_gate" / "evidence" / ("bothgates-" + key + ".json"),
        PINS[key],
    )
    h = registered["registration"]["binding"]
    ident = h["identity"]
    require(
        registered["split"] == "development"
        and h["panel"] == PANEL
        and ident["seed"] == 42
        and ident["cycle"] == 4
        and ident["step"] == 8834
        and ident["arm"] == arm,
        "wrong source identity",
    )
    return h


def models(root, arm):
    ident = binding(arm)["identity"]
    folder = root / "results" / f"iterative-v4-{arm.lower()}-s42"
    net, current = native.load(folder / "step-008834.pt", ident["checkpoint"], 16384)
    require(current == ident, "checkpoint identity")
    return net, reader.view(net)


def signature():
    from importlib import import_module

    modules = [
        scoring,
        probability,
        network,
        training,
        reader,
        native,
        custody,
        *map(
            import_module,
            (
                "cued_gate.lookup",
                "contiguous_gate.lookup",
                "one_index.reader",
                "copy_state.dense",
                "remote_cues.intervention",
                "bridge_probe.training",
                "copy_state.__main__",
                "confirmation_training.binding",
            ),
        ),
    ]
    return digest(
        [
            sha(HERE / "DESIGN.md"),
            sha(Path(__file__)),
            custody.implementation(4),
            *[sha(Path(m.__file__)) for m in modules],
        ]
    )


def sources(pilot):
    parts, pin = training.sample(pilot)
    require(pin == fitting.DATA, "training population changed")
    inputs = parts[0][:3].copy()
    return inputs, training.unique(inputs)


def run(root, pilot, only=None):
    require(torch.get_num_threads() == 1, "expected one CPU thread")
    inputs, pin = sources(pilot)
    checks = {}
    require(only is None or only in ARMS, "unknown reader")
    for arm in ARMS if only is None else (only,):
        net, cued = models(root, arm)
        audits = []
        with (
            torch.inference_mode(),
            torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
        ):
            for item in inputs:
                x = torch.from_numpy(item.astype(np.int64))[None, :]
                _, proof = scoring.score(net, cued, x, audit=True)
                audits.append(proof)
                del x
        require(sum(r["changed"] for r in audits) > 0, "no switching examples")
        checks[arm] = dict(
            checkpoint=binding(arm)["identity"]["checkpoint"], checks=audits
        )
        del net, cued
        gc.collect()
    return dict(
        implementation=signature(),
        split="training",
        seed=42,
        precision="cpu-bf16",
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        positions=3 * 256,
        cases=pin,
        readers=checks,
    )


def join(a, b):
    common = lambda x: {k: v for k, v in x.items() if k != "readers"}
    require(
        common(a) == common(b)
        and set(a["readers"]) == {"F2"}
        and set(b["readers"]) == {"F1"}
        and a["implementation"] == signature(),
        "wrong split proof",
    )
    return dict(common(a), readers={**a["readers"], **b["readers"]})


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--only", choices=ARMS)
    for arg in ("root", "pilot"):
        p.add_argument("--" + arg, required=True, type=Path)
    print(
        json.dumps(
            run(**vars(p.parse_args())), sort_keys=True, indent=2, allow_nan=False
        )
    )
