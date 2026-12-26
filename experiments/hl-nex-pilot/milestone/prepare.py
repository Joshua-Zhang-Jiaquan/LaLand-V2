"""Pin both sides of the comparison and import without changing payloads."""
import argparse
from pathlib import Path

import import1250 as lineage
from laland.data import checksum
from laland.hl_config import digest
from laland.hl_train import configuration, options

require = lineage.require
PARENTS = {
    "low": (1250, "199dacd14db00d772a2a148222d0298de10eef9d70e4de7ed4fcfe285eb213f7"),
    "iterative": (2000, "f8231604680011f7e265cfca9d8c2ffea200039e956d686746572f81a6ef6566"),
}


def prepare(root, control, arguments):
    cli = options(argparse.ArgumentParser()).parse_args(arguments)
    target = lineage.hardware(root / "hardware.log")
    foundation = lineage.OLD / "low/step-00000954"
    base = lineage.original(foundation, "low")
    paths = {"low": control / "low/step-00001250",
             "iterative": lineage.ROOT / "a06/I/iterative/step-00002000"}
    snapshots = {}
    for arm, path in paths.items():
        snap = lineage.original(path, arm)
        require((snap["step"], digest(snap)) == PARENTS[arm], "wrong parent")
        old = snap["run"]
        require(old["foundation"] == base["files"]["L.pt"], "foundation changed")
        require(old["data"] == checksum(lineage.ROOT / "store/manifest.json"), "store changed")
        require(old["layout"] == dict(world=8, local=8, sharded=False, micro=16, accumulation=1),
                "unexpected parent layout")
        lineage.compatible(old["target"], target)
        snapshots[arm] = snap
    lineage.compatible(base["run"]["target"], target)
    for key in ("data", "source", "tokenizer", "branch", "seed", "precision", "horizon", "track"):
        require(snapshots["low"]["run"][key] == snapshots["iterative"]["run"][key], key)
    arm = cli.variant
    parent = snapshots[arm]
    run = parent["run"]
    config = configuration(cli)
    config["text_vocab"] = run["config"]["text_vocab"]
    require(config == dict(run["config"], activation_gib=32, min_power=7), "changed model")
    require(cli.seed == run["seed"] == 42 and cli.horizon == run["horizon"] == 3815
            and cli.save_every == run["save_every"] == 250 and run["branch"] == 954
            and cli.history == run["history"], "schedule mismatch")
    micro, stop = {"low": (16, 2000), "iterative": (8, 2120)}[arm]
    require(cli.micro == micro and cli.steps == stop, "unexpected launch")
    layout = dict(run["layout"], micro=micro, accumulation=16 // micro)
    updated = dict(run, config=config, target=target, layout=layout)
    lineage.imported(foundation, root / "foundation", base, dict(base["run"], target=target))
    lineage.imported(paths[arm], root / arm, parent, updated)
    print("Validated import", arm, parent["step"], layout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    prepare(args.root, args.control, args.arguments)
