"""Pin the late checkpoint and route only training samples to the frozen fitter."""

from pathlib import Path
from types import SimpleNamespace
import argparse
import json

import torch

from confirmation_training.binding import bind
from copy_state import __main__ as baseline, check, dense
from donor_65.members import read, sha
from window_gain import digest


HERE = Path(__file__).parent
EARLY = "f89485c6fe02065a89eb19f9e91ce33be737ff617fbc706c948e19737e8b1aa5"
CHECKPOINT = "6dd9d7b9fb27a46c9a3c9aca1d3ff61d4ab68d0897e22aca78c7d7289bac4e53"


def permitted(early):
    check(
        early["documents"] == 236
        and early["targets"] == 60416
        and early["binding"]["split"] == "development"
        and early["numerical"]["probes"] == 8
        and early["numerical"]["max_dense_error"] < 1e-8
        and early["numerical"]["max_deployed_error"] <= 0.0002,
        "failed early evidence",
    )
    for key in ("C_minus_D", "A_minus_D"):
        check(
            early["results"]["effects"]["16K"]["all"][key]["ci95"][0] > 0,
            "early contrast gate",
        )
    for width in ("16K", "4K"):
        rec = early["results"]["reference"][width]
        check(
            rec["mean_absolute"] < 0.02 and rec["max_absolute"] < 0.1,
            "early replay mismatch",
        )


def registration():
    permitted(read(baseline.DIR / "evidence/development-2048.json", EARLY))
    base = baseline.registration()
    return dict(
        base,
        version="late-copy-logit-residual-v1",
        step=8834,
        checkpoint=CHECKPOINT,
        predecessor=EARLY,
        adapter=digest([sha(HERE / p) for p in ("fit.py", "DESIGN.md")]),
    )


def reader(root):
    path = root / "results/iterative-v4-f2-s42/step-008834.pt"
    model, identity = baseline.load(path, CHECKPOINT, 16384)
    check(
        identity["source"] == baseline.SOURCE
        and identity["release"] == baseline.RELEASE
        and identity["step"] == 8834
        and identity["cycle"] == 4
        and identity["arm"] == "F2"
        and identity["seed"] == 42,
        "unexpected late checkpoint",
    )
    return model


collect = bind(baseline.collect, registration=registration, reader=reader)
evaluate = bind(baseline.evaluate, collect=collect)
adapter = SimpleNamespace(
    reader=reader,
    collect=collect,
    analyze=baseline.analyze,
    group=baseline.group,
    CASES=baseline.CASES,
    DATA=baseline.DATA,
    CHECKPOINT=CHECKPOINT,
)
verify = bind(dense.run, stored=adapter)


def cli():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for field in ("pilot", "root", "private"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--receipt")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--expected")
    args = vars(parser.parse_args())
    report = args.pop("verify")
    if report is not None:
        check(
            args["receipt"] is not None and args["expected"] is not None,
            "missing fit pins",
        )
        del args["replay"]
        return verify(**args, report=report)
    check(args.pop("expected") is None, "unexpected report pin")
    return evaluate(**args)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(cli(), indent=2, sort_keys=True, allow_nan=False))
