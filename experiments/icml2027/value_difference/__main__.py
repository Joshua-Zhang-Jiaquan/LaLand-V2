"""Aggregate replay. Only the two heads over scalar differences are new."""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import frozen_pairs
import frozen_transfer
from neural_pairs import White, digest, need, optimize
from neural_pairs.__main__ import compare, loss, panel
from neural_views.score import indices
from value_contrast.__main__ import invariant
from value_contrast.score import Encoder, Scalar, covariances, direction, moments

from . import DISTANCES, FIELDS, TRAIN, TRANSFER, better, parent


def distance(pair, name):
    need(name in DISTANCES and pair.ndim == 2 and pair.shape[1] == 2
         and pair.dtype == np.float64 and len(pair) and np.isfinite(pair).all(), "bad page scores")
    gap = np.abs(pair[:, :1] - pair[:, 1:])
    return gap * gap if name == "squared" else gap


def check_translation(pair):
    # Absolute FP64 bounds scale with the operands, even near equal scores.
    scale = np.maximum(1., np.abs(pair).max(1, keepdims=True))
    for name in DISTANCES:
        original = distance(pair, name)
        bound = 64. * np.finfo(float).eps * scale**(2 if name == "squared" else 1)
        for c in (1., -1.):
            need(np.all(np.abs(distance(pair + c, name) - original) <= bound),
                 "common translation changed distance")


@dataclass(frozen=True)
class Difference:
    encoder: Encoder
    name: str
    mean: np.ndarray
    scale: float
    weight: np.ndarray
    bias: np.ndarray

    @classmethod
    def fit(cls, encoder, name, x, y):
        z = distance(encoder(x), name)
        mu = z.mean(0)
        scale = float(np.sqrt(np.square(z - mu).mean()))
        need(np.isfinite(scale) and scale > 0., "invalid training scale")
        return cls(encoder, name, mu, scale, *optimize((z - mu) / scale, y))

    def __call__(self, x):
        z = (distance(self.encoder(x), self.name) - self.mean) / self.scale
        logits = z * self.weight + self.bias
        need(np.isfinite(logits).all(), "nonfinite logits")
        return logits

    def fingerprint(self):
        e = self.encoder
        return digest(e.white.mean, e.white.transform, e.center, e.axis, self.mean,
                      np.array([2. if self.name == "squared" else 1., self.scale]),
                      self.weight, self.bias)


def fit(data, prior):
    sl = frozen_pairs.SPLITS["fit"]
    x = data["raw"][sl]
    need(len(x) == 768, "wrong fit size")
    white = White.fit(x)
    mu, w, b = covariances(moments(white(x), False))
    e = Encoder(white, False, mu, direction(w, b))
    need(e.fingerprint() == prior["encoder"], "different projection")
    check_translation(e(x))
    y = data["labels"][sl].astype(np.int64) + 90
    heads = dict(product=Scalar.fit(e, False, x, y))
    heads.update({k: Difference.fit(e, k, x, y) for k in DISTANCES})
    meta = {k: dict(digest=h.fingerprint(), encoder=e.fingerprint(), classifier=192,
                    fitted_nll=float(loss(h(x), y).mean())) for k, h in heads.items()}
    need(meta["product"] == prior, "different product")
    return heads, meta


def view(heads, data, idx, draws, expected):
    x = data["raw"][idx]
    scores, nll, complete = {}, {}, {}
    for k, h in heads.items():
        logits = invariant(h, x)
        y = data["labels"][idx].astype(np.int64) + 90
        s, l = [], []
        panel(s, l, logits, y, True)
        scores[k], nll[k] = s[0], l[0]
        complete[k] = (logits.argmax(1) == y).reshape(12, 16).all(1).astype(np.float64)
        need(complete[k].sum() == s[0]["complete"], "layout discrepancy")
    need(scores["product"] == expected, "product replay mismatch")
    effects = {k: dict(loss=compare(nll["product"] - nll[k], draws),
                       complete=compare(complete[k] - complete["product"], draws))
               for k in DISTANCES}
    pair = heads["product"].encoder(x)
    check_translation(pair)
    return dict(scores=scores, effects=effects), pair


def shifts(a, b):
    # Same rows, with no assumption about native page order across views.
    def rms(d):
        return float(np.sqrt(np.square(d).mean()))
    return dict(midpoint_rms=rms(b.mean(1) - a.mean(1)),
                half_gap_rms=rms((distance(b, "absolute") - distance(a, "absolute")) / 2))


def measure(training, transfer):
    prior = parent()
    heads, meta = fit(training, prior["fits"]["contrast"])
    draws = np.random.Generator(np.random.PCG64(42)).integers(0, 12, size=(10000, 12))
    results = {}
    for i, name in enumerate(frozen_transfer.NAMESPACES):
        panels, pairs = {}, {}
        for j, v in enumerate(frozen_transfer.VIEWS):
            old = prior["namespaces"][name]["panels"][v]["scores"]["contrast"]
            panels[v], pairs[v] = view(heads, transfer, indices(i, j), draws, old)
        results[name] = dict(panels=panels, shifts=shifts(pairs["fresh"], pairs["distractors"]))
    need(all(h.fingerprint() == meta[k]["digest"] for k, h in heads.items()), "changed fit")
    return dict(**FIELDS, fits=meta, namespaces=results, replica_distractor_gain=better(results))


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--training", required=True, type=Path)
    p.add_argument("--transfer", required=True, type=Path)
    args = p.parse_args()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = measure(frozen_pairs.load(args.training, TRAIN),
                         frozen_transfer.load(args.transfer, TRANSFER))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
