"""Scale and direction are frozen before any transfer scores are computed."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import frozen_pairs
import frozen_transfer
from neural_pairs import need
from neural_pairs.__main__ import compare, loss, panel
from neural_views.score import indices
from value_contrast.__main__ import invariant
from value_geometry.__main__ import Geometry, Head
from value_plain.__main__ import Plain, Readout, whitening, project, means
from . import ORDER, FIELDS, TRAIN, TRANSFER, decision, sources


def permutation():
    rng = np.random.Generator(np.random.PCG64(42))
    for _ in range(10000):
        order = rng.permutation(768)
        families = np.sort(order.reshape(-1, 4) // 4, axis=1)
        if np.all(np.diff(families, axis=1) > 0):
            need(sha256(order.astype("<u2").tobytes()).hexdigest() == ORDER, "changed shuffle")
            return order
    raise ValueError("no valid permutation")


def regroup(plain, x, order):
    """Only the centroid covariance changes. Never shuffle classifier training."""
    m = means(project(x.reshape(-1, 16, 16).astype(float), *plain.slots)).reshape(len(x), 2, -1)
    grouped = m[order].reshape(-1, 4, 2, m.shape[-1]).mean(1).reshape(-1, m.shape[-1])
    return replace(plain, second=whitening(grouped))


def ranks(z, orientation, y):
    """All pairs and within-query pairs, giving ties half credit."""
    need(z.shape == y.shape and z.ndim == 1 and len(z) and len(z) % 4 == 0
         and orientation in (-1, 0, 1) and np.isfinite(z).all(), "invalid rank inputs")
    need(np.isin(y, [90, 91]).all() and ((y == 91).reshape(-1, 4).sum(1) == 2).all(),
         "unbalanced query")
    a, b = z[y == 91] * orientation, z[y == 90] * orientation

    def credit(d):
        return (d > 0) + .5 * (d == 0)
    auc = credit(a[:, None] - b[None]).mean()
    matched = credit(a.reshape(-1, 2, 1) - b.reshape(-1, 1, 2)).mean((1, 2))
    return float(auc), matched


def profile(logits, y, z, orientation, limits):
    nll = loss(logits, y)
    binary = np.logaddexp(0., np.where(y == 91, 1., -1.) * (logits[:, 90] - logits[:, 91]))
    need((binary <= nll + 1e-10).all(), "binary loss exceeds total")
    pred = logits.argmax(1)
    outside = (z < limits[0]) | (z > limits[1])
    auc, matched = ranks(z, orientation, y)
    row = dict(nll=float(nll.mean()), binary=float(binary.mean()),
               other=float(np.maximum(nll - binary, 0.).mean()), correct=int((pred == y).sum()),
               non_answer=int((~np.isin(pred, [90, 91])).sum()), rms=float(np.sqrt((z*z).mean())),
               p95=float(np.quantile(abs(z), .95)), outside=int(outside.sum()),
               outside_loss=float(nll[outside].sum()/len(z)), auc=auc, matched=float(matched.mean()))
    return row, nll, matched


def standardized(h, x):
    return ((h.geometry.feature(x, h.name) - h.mean) / h.scale)[:, 0]


def view(heads, fits, limits, transfer, idx, draws, expected):
    x = transfer["raw"][idx]
    stats, nll, rank = {}, {}, {}
    for k, h in heads.items():
        logits = invariant(h, x)
        y = transfer["labels"][idx].astype(np.int64) + 90
        if k != "shuffled":
            s = []
            panel(s, [], logits, y, True)
            need(s[0] == expected[k], "previous transfer score drift")
        row, losses, quartets = profile(logits, y, standardized(h, x),
                                        fits[k]["orientation"], limits[k])
        nll[k] = losses.reshape(12, 16).mean(1)
        rank[k] = quartets.reshape(12, 4).mean(1)
        row["ci95"] = compare(rank[k], draws)["ci95"]
        stats[k] = row
    return dict(stats=stats, loss_gain=compare(nll["shuffled"] - nll["full"], draws),
                rank_gain=compare(rank["full"] - rank["shuffled"], draws))


def measure(training, transfer):
    prior, earlier = sources()
    sl = frozen_pairs.SPLITS["fit"]
    x = training["raw"][sl]
    plain, full = Plain.fit(x.reshape(-1, 16, 16)), Geometry.fit(x)
    need(plain.fingerprint() == prior["geometry"] and full.fingerprint() == earlier["geometry"],
         "different reference geometry")
    original = regroup(plain, x, np.arange(len(x)))
    need(np.array_equal(original.feature(x, "plain"), full.feature(x, "full")),
         "regrouping without shuffling failed to match full")
    shuffled = regroup(plain, x, permutation())
    y = training["labels"][sl].astype(np.int64) + 90
    heads = dict(plain=Readout.fit(plain, "plain", x, y), full=Head.fit(full, "full", x, y),
                 shuffled=Readout.fit(shuffled, "plain", x, y))
    fits, limits = {}, {}
    for k, h in heads.items():
        z = standardized(h, x)
        limits[k] = (z.min(), z.max())
        sign = int(np.sign(h.weight[0, 91] - h.weight[0, 90]))
        row, _, _ = profile(h(x), y, z, sign, limits[k])
        fits[k] = dict(digest=h.fingerprint(), orientation=sign, stats=row)
        if k != "shuffled":
            need(dict(digest=h.fingerprint(), fitted_nll=row["nll"]) == prior["fits"][k],
                 "different reference fit")
    draws = np.random.Generator(np.random.PCG64(42)).integers(0, 12, size=(10000, 12))
    results = {}
    for i, n in enumerate(frozen_transfer.NAMESPACES):
        results[n] = {}
        for j, v in enumerate(frozen_transfer.VIEWS):
            old = prior["namespaces"][n][v]["scores"]
            results[n][v] = view(heads, fits, limits, transfer, indices(i, j), draws, old)
    need(all(h.fingerprint() == fits[k]["digest"] for k, h in heads.items()), "changed fit")
    return dict(**FIELDS, shuffled=shuffled.fingerprint(), fits=fits, namespaces=results,
                replica_unseen=decision(results))


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--transfer", type=Path, required=True)
    a = p.parse_args()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        out = measure(frozen_pairs.load(a.training, TRAIN), frozen_transfer.load(a.transfer, TRANSFER))
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
