"""Replay only the two registered captures, exporting group statistics and hashes."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

import frozen_pairs
import frozen_transfer
from neural_pairs import White, Head, digest, need
from neural_pairs.__main__ import compare, loss, panel, predict
from neural_pairs.table import read
from neural_views.score import indices

from . import (HEADS, HERE, NEW, OLD, PLAN, TRAIN, TRANSFER, PARENT, VIEWS,
               decision, original, sources)
from .score import Scalar, encoders


def fit(train, prior):
    source = read(HERE.parent / "neural_pairs/result.json", PARENT)
    sl = frozen_pairs.SPLITS["fit"]
    x = train["raw"][sl]
    need(len(x) == 768, "wrong training count")
    white = White.fit(x)
    need(digest(white.mean, white.transform) == source["whitening"]["raw"], "changed slot map")
    maps = encoders(white, x)
    y = train["labels"][sl].astype(np.int64) + 90
    heads = {k: Scalar.fit(maps[k], k == "additive", x, y) for k in NEW}
    for k in OLD:
        heads[k] = Head.fit(k, white, x, y)
        need(heads[k].fingerprint() == source["fits"][k]["digest"] == prior["heads"][k],
             "changed reference coefficients")
    meta = {}
    for k, h in heads.items():
        meta[k] = dict(digest=h.fingerprint(), classifier=int(h.weight.size + h.bias.size),
                       encoder=maps[k].fingerprint() if k in NEW else None,
                       fitted_nll=float(loss(h(x), y).mean()))
    need(all(meta[h]["fitted_nll"] == source["fits"][h]["fitted_nll"] for h in OLD),
         "reference training loss drift")
    return heads, meta


def invariant(head, x):
    logits = predict(head, x)
    rng = np.random.default_rng(42)
    order = rng.random(x.shape[:3]).argsort(-1)
    shuffled = np.take_along_axis(x, order[..., None], axis=2)
    need(np.array_equal(head(shuffled), logits) and np.array_equal(head(x[:, ::-1]), logits),
         "slot or page order changes logits")
    return logits


def view(heads, data, idx, draws, expected):
    scores, by_layout = {}, {}
    x = data["raw"][idx]
    for k, head in heads.items():
        logits = (invariant if k in NEW else predict)(head, x)
        s, v = [], []
        panel(s, v, logits, data["labels"][idx].astype(np.int64) + 90, True)
        scores[k], by_layout[k] = s[0], v[0]
        need(len(v[0]) == 12 and (k in NEW or s[0] == expected[k]), "reference score drift")
    candidate = by_layout["contrast"]
    contrasts = {k: compare(by_layout[k] - candidate, draws) for k in HEADS[1:]}
    return dict(scores=scores, minus_contrast=contrasts), candidate


def measure(training, transfer):
    prior = sources()
    heads, meta = fit(training, prior)
    draws = np.random.Generator(np.random.PCG64(42)).integers(0, 12, size=(10000, 12))
    results = {}
    for i, name in enumerate(frozen_transfer.NAMESPACES):
        panels, losses = {}, {}
        for j, condition in enumerate(frozen_transfer.VIEWS):
            old = prior["namespaces"][name]["panels"][condition]["scores"]
            panels[condition], losses[condition] = view(heads, transfer, indices(i, j), draws, old)
        changes = {k: compare(losses[a] - losses[b], draws)
                   for k, (a, b) in original.CHANGES.items()}
        results[name] = dict(panels=panels, changes=changes)
    need(all(heads[h].fingerprint() == meta[h]["digest"] for h in HEADS), "fit changed")
    primary = decision(results["replica"]["panels"]["split"])
    return dict(version=1, plan=PLAN, training=TRAIN, transfer=TRANSFER, parent=PARENT,
                views=VIEWS, fitting_rows=768, rows=1920, seed=42, generated=True,
                training_credit=0, fits=meta, namespaces=results, replica_split=primary)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--transfer", type=Path, required=True)
    args = p.parse_args()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        out = measure(frozen_pairs.load(args.training, TRAIN),
                      frozen_transfer.load(args.transfer, TRANSFER))
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
