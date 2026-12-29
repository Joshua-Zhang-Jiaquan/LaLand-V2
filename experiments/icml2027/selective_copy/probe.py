"""Synthetic confidence calibration. One CPU thread, three independent streams."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import torch

from chain_pointer.receipts import publish
from pair_pointer import frozen_reader
from pair_pointer.receipts import MODEL_SHA256
from .gate import METHODS
from .fixtures import CORE, SHIFT, split, twins
from .calibration import calibrate, fit, pool, label
from .report import assess, counts, paired_check


ADDED = ("neighbor", "dual_near", "missing_link", "dense_prose")
UNSEEN = tuple(k for k in SHIFT if k not in ADDED)


def outcomes(m, seed, rows, groups, test):
    return {key: label(m, x) for key, x in split(seed, rows, groups, test).items()}


def run(replica, export=None):
    seed = 14020000 + replica * 10000
    reader = frozen_reader()
    rules = {}
    calibration = {}
    for i, (suffix, group) in enumerate((("", CORE), ("_expanded", CORE + ADDED))):
        train = pool(outcomes(reader, seed + 200 * i, 4608 // len(group), group, False).values())
        held = pool(
            outcomes(reader, seed + 200 * i + 100, 3072 // len(group), group, False).values()
        )
        assert len(train.correct) == 4608 and len(held.correct) == 3072
        for method in METHODS:
            rule = calibrate(fit(method, train), held)
            name = method + suffix
            rules[name] = rule
            if not i and method == "product":
                rules["all_complete"] = replace(rule, threshold=0.0)
            calibration[name] = dict(
                threshold=rule.threshold,
                train=counts(train),
                held=counts(held),
                observed=assess(rule, held),
            )
    if export is not None:
        publish(
            export,
            dict(
                model=MODEL_SHA256, train_seed=seed, rules={k: asdict(r) for k, r in rules.items()}
            ),
        )
    suite = outcomes(reader, seed + 500, 256, CORE + SHIFT, True)
    for k, groups in (("core", CORE), ("added", ADDED), ("unseen", UNSEEN)):
        suite[k] = pool(suite[key] for key in groups)
    summary = {}
    for key, data in suite.items():
        summary[key] = dict(
            observed=counts(data), rules={k: assess(rule, data) for k, rule in rules.items()}
        )
    contrasts = {
        k: paired_check(reader, rules, a, b) for k, (a, b) in twins(seed + 600, 256).items()
    }
    return dict(
        scope="synthetic exact-copy confidence",
        seed=seed,
        model=MODEL_SHA256,
        torch=str(torch.__version__),
        calibration=calibration,
        results=summary,
        twins=contrasts,
    )


def main():
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    torch.set_num_threads(1)
    if torch.empty(()).device.type != "cpu":
        raise RuntimeError("CPU only")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.weights is not None and (
        args.replica or args.weights.exists() or args.out == args.weights
    ):
        parser.error("specify a new distinct file for replica zero")
    result = run(args.replica, args.weights)
    publish(args.out, result)
    for subset in ("core", "added", "unseen", "missing_link", "sum", "direct", "recurring"):
        row = result["results"][subset]
        print(
            args.replica,
            subset,
            row["observed"]["complete"],
            *[
                f"{name} "
                + str(row["rules"][name]["kept"])
                + "/"
                + str(row["rules"][name]["wrong"])
                for name in ("product", "address", "joint", "joint_expanded")
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
