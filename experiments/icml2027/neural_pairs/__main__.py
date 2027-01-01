"""Reduce an authenticated private capture to aggregate readout diagnostics."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from frozen_pairs import SPLITS, load
from pair_access.stats import summarize
from . import RAW, HEADS, Head, White, digest, need

PLAN = "bc48e4b643f99b55d9281f90605a9f0f8164e806b17f6b482d15795ac10add79"


def loss(logits, y):
    # Compute after a complete 96-way forward. This is the only label lookup in evaluation.
    z = logits - logits.max(axis=1, keepdims=True)
    nll = np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]
    need(np.isfinite(nll).all() and nll.min() >= 0, "invalid loss")
    return nll


def compare(difference, draws):
    means = difference[draws].mean(1)
    low, high = np.quantile(means, (0.025, 0.975), method="linear")
    return dict(mean=float(difference.mean()), ci95=[float(low), float(high)],
                positive=int((difference > 0).sum()), negative=int((difference < 0).sum()),
                near=int((np.abs(difference) <= 1e-12).sum()))


def predict(head, x):
    pred = head(x)
    order = np.random.default_rng(42).permutation(len(x))
    # Force a new prediction on every singleton, not a view into the original batch.
    alone = np.concatenate([head(row[None]) for row in x])
    need(np.array_equal(head(x[order]), pred[order]) and np.array_equal(alone, pred),
         "row-order or singleton discrepancy")
    return pred


def panel(scores, losses, logits, targets, binding):
    groups = 4 if binding else 1
    loss_vec = loss(logits, targets)
    answers = logits[:, [90, 91]]
    item = summarize(logits.reshape(-1, groups, 4, 96).tolist(), binding=binding)
    need(abs(item["nll"] - float(loss_vec.mean())) <= 1e-11, "score disagreement")
    need(item["correct"] == int((logits.argmax(axis=1) == targets).sum()),
         "wrong answer order")
    margins = np.abs(answers[:, 1] - answers[:, 0])
    item["near"] = int((margins <= 1e-12).sum())
    item["median_abs_margin"] = float(np.median(margins))
    scores.append(item)
    losses.append(loss_vec.reshape(-1, groups * 4).mean(1))


def paired(data, capture):
    fit = SPLITS["fit"]
    need(len(data["labels"][fit]) == 768, "wrong fit size")
    y = data["labels"].astype(np.int64) + 90
    sources = {k: data[k] for k in ("raw", "pooled")}
    maps = {k: White.fit(v[fit]) for k, v in sources.items()}
    names = [key for key in SPLITS if key != "fit"]
    fits, results = {}, {}
    stats = {key: ([], []) for key in names}
    for name in HEADS:
        key = "raw" if name in RAW else "pooled"
        x = sources[key]
        head = Head.fit(name, maps[key], x[fit], y[fit])
        fixed = head.fingerprint()
        fits[name] = dict(scalars=int(head.weight.size + head.bias.size),
                          fitted_nll=float(loss(head(x[fit]), y[fit]).mean()),
                          digest=fixed, source=key)
        for title in names:
            sl = SPLITS[title]
            z = predict(head, x[sl])
            panel(*stats[title], z, y[sl], title == "binding")
        need(head.fingerprint() == fixed, "a fit changed during scoring")
    for title, (scores, losses) in stats.items():
        rows = dict(zip(HEADS, scores, strict=True))
        by_group = dict(zip(HEADS, losses, strict=True))
        n = len(by_group["aligned"])
        need(n == (12 if title == "binding" else 24), "wrong sampling unit")
        draws = np.random.Generator(np.random.PCG64(42)).integers(0, n, size=(10000, n))
        contrasts = {key: compare(v - by_group["aligned"], draws)
                     for key, v in by_group.items() if key != "aligned"}
        results[title] = dict(scores=rows, minus_aligned=contrasts)
    return dict(version=1, plan=PLAN, capture=capture, numpy=np.__version__,
                rows=1152, fits=fits, whitening={k: digest(x.mean, x.transform)
                                               for k, x in maps.items()},
                seed=42, checks=dict(singletons=3072, permutations=24),
                panels=results, primary=["binding", "minus_aligned", "pooled_pair"],
                training_credit=0, generated=True)


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("directory", type=Path)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    src = Path(__file__).with_name("DESIGN.md")
    need(sha256(src.read_bytes()).hexdigest() == PLAN, "changed plan")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = paired(load(a.directory, a.sha256), a.sha256)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
