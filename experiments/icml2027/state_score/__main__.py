"""Read one frozen checkpoint and print the development aggregate to stdout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import sha
from evaluation.long_context import digest
import state_intervention
from state_loop import layout, recipe

from . import evaluate, load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--arm", choices=recipe.ROSTER, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--release-sha256", required=True)
    p.add_argument("--feedback", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    model, identity = load(
        a.checkpoint,
        a.data,
        arm=a.arm,
        step=a.step,
        sha256=a.sha256,
        release_sha256=a.release_sha256,
    )
    here = Path(__file__).parent
    code = {p.name: sha(p) for p in here.glob("*.py")}
    code["state_intervention"] = sha(Path(state_intervention.__file__))
    result = dict(
        protocol="state-score-v1",
        split="development",
        checkpoint=identity,
        panel=layout.PANEL,
        suffixes=layout.SUFFIXES,
        evaluator=digest(code),
        precision="cpu-fp32",
        torch=str(torch.__version__),
        numpy=np.__version__,
        scores=evaluate(model, a.data, feedback=a.feedback),
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
