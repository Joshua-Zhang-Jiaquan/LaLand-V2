"""Authenticate the checkpoint layout and the two actual training packets on a CPU.

No training, scheduler access, development text, scratch writes or model fitting.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from cycle_four import campaign, replay
from donor_65.members import read, require, sha
from training import train
from window_gain import digest

from . import MODES, make
from . import optimizer as opt, optimizer_plan as plan


PIN = "b69f415d2cc933eb61a6e895ac11708c3fca8d7929e67545be02eeb5677d7594"


def registered():
    return read(Path(__file__).with_name("optimizer_plan.json"), PIN)


def source(record):
    require(record == registered(), "different replay plan")
    require(
        train.archive_digest() == record["training_release"]
        and campaign.identity("research") == record["training_source"],
        "import the exact immutable training release first",
    )


def material(root, pilot):
    """An unchanged schedule alone cannot authorize a different training release."""
    source(registered())
    record, checkpoint, meta, recipe, paths = plan.pin(root, pilot)
    require(record == registered(), "plan cannot be reproduced")
    data = {}
    for first, (path, info, value) in paths.items():
        require(
            path == train.bundle_path(pilot, first)
            and value == record["packets"][str(first)]
            and all(
                (path / n).is_file() and not (path / n).is_symlink()
                for n in ("rows.json", "tokens.u32", "release.json")
            )
            and sha(path / "release.json") == value,
            "changed or redirected training packet",
        )
        bundle = train.Bundle(path)
        require(
            bundle.info == info
            and bundle.x.shape == (2048, opt.SIZE)
            and not bundle.x.flags.writeable
            and len(bundle.rows) == 2048,
            "unexpected token layout",
        )
        data[first] = bundle
    fresh = plan.layout_summary({k: v.rows for k, v in data.items()}, recipe)
    require(fresh == record["schedule"], "unmatched objective or rank schedule")
    require(checkpoint.is_file() and not checkpoint.is_symlink(), "bad checkpoint")
    return record, checkpoint, meta, recipe, data


def signature(mode):
    """Verify each full-size constructor on the meta device without allocating weights."""
    with torch.device("meta"):
        model = make("F2", mode, size="200m").train()
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    groups = [
        [k for k, p in params.items() if (p.ndim >= 2) == decay]
        for decay in (False, True)
    ]
    return (
        asdict(model.cfg),
        {k: (list(x.shape), str(x.dtype)) for k, x in model.state_dict().items()},
        groups,
        sum(p.numel() for p in model.parameters()),
        sum(p.numel() for p in params.values()),
    )


def inspect_layout(saved, meta, recipe):
    expected = {k: v for k, v in meta.items() if k != "sha256"}
    require(
        set(saved) == {"model", "optimizer", "meta"}
        and saved["meta"] == expected
        and meta["step"] == opt.START
        and recipe.fixed() == meta["recipe"],
        "mismatched payload metadata",
    )
    base = signature("native")
    require(all(signature(mode) == base for mode in MODES[1:]), "constructor mismatch")
    config, shapes, groups, total, trainable = base
    require(
        config == meta["config"]
        and (total, trainable) == (200693283, 200526883)
        and {k: (list(p.shape), str(p.dtype)) for k, p in saved["model"].items()}
        == shapes,
        "model keys, shapes or dtypes changed",
    )
    optim = saved["optimizer"]
    require(
        set(optim) == {"state", "param_groups"} and len(optim["param_groups"]) == 2,
        "expected two AdamW groups",
    )
    names = groups[0] + groups[1]
    require(set(optim["state"]) == set(range(len(names))), "wrong AdamW coverage")
    cursor = 0
    settings = []
    for idx, (members, group) in enumerate(
        zip(groups, optim["param_groups"], strict=True)
    ):
        require(
            group["params"] == list(range(cursor, cursor + len(members)))
            and group["weight_decay"] == 0.1 * idx
            and group["lr"] == recipe.lr(opt.START, replay.TOKENS[opt.START])
            and tuple(group["betas"]) == (0.9, 0.95)
            and group["eps"] == 1e-8
            and group["fused"] is True
            and not any(group[k] for k in ("maximize", "amsgrad", "differentiable")),
            "changed optimizer settings",
        )
        settings.append({k: v for k, v in group.items() if k != "params"})
        cursor += len(members)
    for i, key in enumerate(names):
        entry = optim["state"][i]
        require(
            set(entry) == {"step", "exp_avg", "exp_avg_sq"}
            and entry["step"].shape == ()
            and float(entry["step"]) == opt.START,
            "invalid optimizer counter",
        )
        for which in ("exp_avg", "exp_avg_sq"):
            value = entry[which]
            require(
                (list(value.shape), str(value.dtype)) == shapes[key],
                "wrong moment dtype or layout",
            )
    return dict(
        parameters=total,
        trainable=trainable,
        model_arrays=len(shapes),
        trainable_arrays=len(names),
        adam_group_sizes=list(map(len, groups)),
        adam_moment_arrays=2 * len(names),
        slot=opt.START,
        layout=digest([base, settings]),
    )


def audit(root, pilot):
    record, path, meta, recipe, data = material(root, pilot)
    require(sha(path) == record["checkpoint"], "wrong checkpoint payload")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    verified = inspect_layout(saved, meta, recipe)
    return dict(
        version="cycle-four-optimizer-material-v1",
        split="training",
        plan=PIN,
        release=record["training_release"],
        source=record["training_source"],
        payload=record["checkpoint"],
        checkpoint_bytes=path.stat().st_size,
        constructors=list(MODES),
        training_token_bytes=sum(d.x.nbytes for d in data.values()),
        tensor_inventory=verified,
        packets={
            str(k): dict(tokens=d.info["tokens"], rows=d.info["rows"])
            for k, d in data.items()
        },
        implementation=sha(Path(__file__)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("root", "pilot"):
        parser.add_argument("--" + name, required=True, type=Path)
    print(
        json.dumps(
            audit(**vars(parser.parse_args())),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
