"""Exploratory follow-up to near-miss errors. Fresh matched synthetic streams only."""

import argparse
from pathlib import Path
import torch
from .panel import cases, evaluate
from .probe import learn
from .receipts import fingerprint, publish
from .reader import Relay


def replica(index):
    train_seed = 100100 + 2000 * index
    eval_seed = 1031000 + index * 100
    examples = cases(eval_seed, 256)
    reports = {}
    for name, fragment, mixture in (
        ("base", False, "mixture"),
        ("feature", True, "mixture"),
        ("negatives", False, "hard_mixture"),
        ("combined", True, "hard_mixture"),
    ):
        model = Relay(fragments=fragment)
        curve = learn(model, seed=train_seed, mixture=mixture)
        scores = evaluate(model, examples)
        reports[name] = dict(
            train_nll=curve,
            model_sha256=fingerprint(model),
            mixture=mixture,
            fragment=float(model.fragment.detach()) if fragment else None,
            **scores,
        )
        print(
            index,
            name,
            *(
                k + "=" + str(scores["cases"][k]["exact"])
                for k in ("direct", "near", "missing_near", "missing", "dual", "small_alphabet")
            ),
            flush=True,
        )
    return dict(
        scope="exploratory synthetic abstention",
        train_seed=train_seed,
        eval_seed=eval_seed,
        steps=400,
        batch=32,
        rows=256,
        torch=str(torch.__version__),
        models=reports,
    )


def main():
    if not __debug__:
        raise RuntimeError("validation requires Python assertions")
    torch.set_num_threads(1)
    if torch.empty(()).device.type != "cpu":
        raise RuntimeError("CPU only")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = replica(args.replica)
    publish(args.out, report)


if __name__ == "__main__":
    main()
