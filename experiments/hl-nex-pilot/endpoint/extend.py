"""Import a verified milestone endpoint to a fresh output without rewriting optimizer state."""

import argparse
from pathlib import Path

import import1250 as lineage
from decision import action
from laland.data import checksum
from laland.hl_config import digest
from laland.hl_train import configuration, options

require = lineage.require
LOW = "58ff81cd4d4262aadcb8933687e58dce7ca2092054f994559e67832be843ca8f"


def prepare(root, prior, pin, evidence, args):
    cli = options(argparse.ArgumentParser()).parse_args(args)
    arm = cli.variant
    require(arm in ("iterative", "low"), "wrong variant")
    require(action(lineage.read(evidence / "comparison.json")).startswith("finish_both_"), "hold")
    replay = lineage.read(evidence / "r01/replay.json")
    require(
        replay["end"] == 2120 and replay["updates"] == 120 and replay["peak_board_gib"] <= 73,
        "recovery has not passed",
    )
    target = lineage.hardware(root / "hardware.log")
    foundation = lineage.OLD / "low/step-00000954"
    base = lineage.original(foundation, "low")
    saved = lineage.original(prior, arm)
    old = saved["run"]
    require(digest(saved) == pin, "changed parent checkpoint")
    start = 2000 if arm == "low" else 2120
    require(saved["step"] == start, "wrong parent step")
    if arm == "low":
        require(pin == LOW, "wrong L checkpoint")
    else:
        require(saved["validation"] == replay["macro_ce"], "wrong recovery endpoint")
    require(
        old["data"] == base["run"]["data"] == checksum(lineage.ROOT / "store/manifest.json"),
        "wrong data",
    )
    require(old["foundation"] == base["files"]["L.pt"] and old["branch"] == 954, "wrong branch")
    for run in (base["run"], old):
        lineage.compatible(run["target"], target)
    require(
        old["history"] == cli.history == (arm == "iterative") and cli.seed == old["seed"] == 42,
        "changed arm",
    )
    require(
        old["precision"] == "bf16-fp32-scan"
        and cli.steps == cli.horizon == old["horizon"] == 3815
        and cli.save_every == old["save_every"] == 250,
        "schedule changed",
    )
    layout = dict(world=8, local=8, sharded=False, micro=8, accumulation=2)
    require(
        old["layout"] == (layout if arm == "iterative" else dict(layout, micro=16, accumulation=1))
        and cli.micro == 8
        and old["world"] == 8,
        "unexpected DDP layout",
    )
    config = configuration(cli)
    config["text_vocab"] = old["config"]["text_vocab"]
    require(
        config == old["config"] and config["windows"] == 128 and config["context"] == 4096,
        "changed recipe",
    )
    # Retain the same 8 physical optimizer replicas and local window partition.
    # Both the foundation proof and the continued low arm require identical layout metadata.
    new = dict(old, target=target, layout=layout)
    lineage.imported(
        foundation, root / "foundation", base, dict(base["run"], target=target, layout=layout)
    )
    lineage.imported(prior, root / arm, saved, new)
    print("validated", arm, start, pin, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("pin")
    p.add_argument("evidence", type=Path)
    p.add_argument("arguments", nargs=argparse.REMAINDER)
    a = p.parse_args()
    prepare(a.root, a.prior, a.pin, a.evidence, a.arguments)
