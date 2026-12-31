"""Replay only the restore boundary on CPU. CUDA restoration uses the same checks."""

import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path

import torch

from cycle_four import replay
from donor_65.members import require, read, sha
from stream_update.state import state
from training import train
from window_gain import digest

from . import MODES, make
from . import optimizer as opt, optimizer_material as materials

STAMP = "c609f53bc977c447674e1df5f9e19e495e80a1b19693f0dfdc520cbe2ced6ce9"


def verified(root, pilot):
    bound = read(Path(__file__).with_name("optimizer_material.json"), STAMP)
    record, path, meta, recipe, data = materials.material(root, pilot)
    require(
        bound["implementation"] == sha(Path(materials.__file__))
        and bound["plan"] == materials.PIN
        and bound["payload"] == record["checkpoint"]
        and bound["checkpoint_bytes"] == path.stat().st_size
        and bound["release"] == record["training_release"]
        and bound["source"] == record["training_source"]
        and bound["packets"]
        == {
            str(k): dict(tokens=d.info["tokens"], rows=d.info["rows"])
            for k, d in data.items()
        },
        "changed replay inputs",
    )
    return path, meta, recipe, data


def build(mode, device, recipe):
    require(mode in MODES and recipe.arm == "F2", "wrong replay implementation")
    torch.manual_seed(42)
    with torch.device(device):
        model = make(recipe.arm, mode, size="200m").train()
    opt.active(model, recipe, mode)
    require(
        all(
            p.device == device and p.dtype == torch.float32 for p in model.parameters()
        ),
        "wrong device or precision",
    )
    return model, train.optimizer(model, True)


def recover(model, optimizer, path, meta):
    require(
        asdict(model.cfg) == meta["config"]
        and meta["step"] == opt.START
        and meta["sha256"] == materials.registered()["checkpoint"],
        "checkpoint is not the fixed F2 start",
    )
    expected = {k: v for k, v in meta.items() if k != "sha256"}
    actual = replay.checked_restore(path, model, optimizer, expected, meta["sha256"])
    require(
        actual == expected
        and all(g.get("fused") is True for g in optimizer.param_groups),
        "incomplete optimizer restore",
    )
    optimizer.zero_grad(set_to_none=True)
    return state(model, optimizer, opt.START, False)


def audit(root, pilot):
    require(torch.get_num_threads() == 1, "single CPU thread required")
    path, meta, recipe, _ = verified(root, pilot)
    expected = None
    for mode in MODES:
        model, optimizer = build(mode, torch.device("cpu"), recipe)
        result = recover(model, optimizer, path, meta)
        if expected is None:
            expected = result
        require(result == expected, "restore fingerprints differ")
        del model, optimizer
        gc.collect()
    return dict(
        version="cycle-four-f2-restore-v1",
        inputs=STAMP,
        split="training",
        modes=list(MODES),
        restore="cpu",
        steps_after_restore=0,
        checkpoint=meta["sha256"],
        starting_state=expected,
        implementation=digest(
            [
                sha(Path(n))
                for n in (
                    __file__,
                    opt.__file__,
                    replay.__file__,
                    state.__code__.co_filename,
                    make.__code__.co_filename,
                    train.restore.__code__.co_filename,
                )
            ]
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot"):
        parser.add_argument("--" + k, required=True, type=Path)
    print(
        json.dumps(
            audit(**vars(parser.parse_args())),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
