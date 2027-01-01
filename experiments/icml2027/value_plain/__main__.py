"""Fit an unpaired page transform. Reuse the frozen scalar SGD and paired evaluation."""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import frozen_pairs
import frozen_transfer
from neural_pairs import digest, need
from neural_pairs.__main__ import loss, panel, compare
from neural_views.score import indices
from value_contrast.__main__ import invariant
from value_geometry.__main__ import Geometry, Head
from . import HEADS, NEW, OLD, FIELDS, TRAIN, TRANSFER, parent, decision


def whitening(x, slots=False):
    """Each row contributes once. The historical slot ridge uses mean eigenvalue."""
    center = x.mean(0)
    z = x - center
    cov = z.T @ z / len(z)
    values, basis = np.linalg.eigh(cov)
    ridge = .0001 * values.mean() if slots else .0001 * cov.trace() / len(cov)
    need(ridge > 0 and values[0] + ridge > 0, "degenerate covariance")
    return center, (basis * (values + ridge)**-.5) @ basis.T, (cov.diagonal() + ridge)**-.5


def project(x, mu, matrix):
    return np.einsum("...i,ij->...j", x - mu, matrix, optimize=False)


def means(x, first=False):
    """Canonical slot reductions on N independent pages with no pair or role axis."""
    order = np.lexsort(np.moveaxis(x[..., ::-1], -1, 0))
    x = np.take_along_axis(x, order[..., None], axis=1)
    if first:
        return x.mean(1)
    gram = np.einsum("nsi,nsj->nij", x, x, optimize=False) / 16
    i, j = np.triu_indices(16)
    return np.ascontiguousarray(gram[:, i, j] * np.where(i == j, 1., np.sqrt(2.)))


@dataclass(frozen=True)
class Plain:
    slots: tuple
    second: tuple
    first: tuple

    @classmethod
    def fit(cls, pages):
        need(pages.shape[1:] == (16, 16) and len(pages) > 1 and pages.dtype.kind == "f"
             and np.isfinite(pages).all(), "expected independent pages")
        x = pages.astype(np.float64, copy=False)
        slots = whitening(x.reshape(-1, 16), slots=True)[:2]
        z = project(x, *slots)
        return cls(slots, whitening(means(z)), whitening(means(z, first=True))[:2])

    def feature(self, x, name):
        need(name in NEW and x.shape[1:] == (2, 16, 16), "invalid pair")
        pages = x.reshape(-1, 16, 16).astype(np.float64, copy=False)
        if name != "raw":
            pages = project(pages, *self.slots)
        p = means(pages, first=name == "first")
        if name == "first":
            p = project(p, *self.first)
        elif name == "plain":
            p = project(p, *self.second[:2])
        elif name == "diagonal":
            p = (p - self.second[0]) * self.second[2]
        return np.square(p[::2] - p[1::2]).sum(1, keepdims=True)

    def fingerprint(self):
        return digest(*self.slots, *self.second, *self.first)


class Readout(Head):
    """Same constant checks, training standardization, SGD and prediction as full."""
    def fingerprint(self):
        return digest(np.array([float(NEW.index(self.name)), self.mean, self.scale]),
                      self.weight, self.bias)


def observe(heads, data, idx, draws, expected):
    x = data["raw"][idx]
    scores, losses = {}, {}
    for k, h in heads.items():
        logits = invariant(h, x)
        s, l = [], []
        panel(s, l, logits, data["labels"][idx].astype(np.int64) + 90, True)
        scores[k], losses[k] = s[0], l[0]
        need(k not in OLD or scores[k] == expected[k], "reference drift")
    effects = {k: compare(losses[k] - losses["plain"], draws) for k in HEADS[1:]}
    return dict(scores=scores, minus_plain=effects)


def measure(training, transfer):
    prior = parent()
    sl = frozen_pairs.SPLITS["fit"]
    x = training["raw"][sl]
    need(len(x) == 768, "fit coverage")
    plain = Plain.fit(x.reshape(-1, 16, 16))
    pin = plain.fingerprint()
    grouped = Geometry.fit(x)  # Historical controls only.
    need(grouped.fingerprint() == prior["geometry"]
         and digest(*plain.slots) == digest(grouped.axis.white.mean, grouped.axis.white.transform),
         "changed reference geometry or slot whitening")
    y = training["labels"][sl].astype(np.int64) + 90
    heads = {k: Readout.fit(plain, k, x, y) for k in NEW}
    heads.update({k: Head.fit(grouped, k, x, y) for k in OLD})
    fits = {k: dict(digest=h.fingerprint(), fitted_nll=float(loss(h(x), y).mean()))
            for k, h in heads.items()}
    need(all(fits[k] == prior["fits"][k] for k in OLD), "changed reference fit")
    draws = np.random.Generator(np.random.PCG64(42)).integers(0, 12, size=(10000, 12))
    results = {}
    for i, name in enumerate(frozen_transfer.NAMESPACES):
        results[name] = {}
        for j, v in enumerate(frozen_transfer.VIEWS):
            old = prior["namespaces"][name][v]["scores"]
            results[name][v] = observe(heads, transfer, indices(i, j), draws, old)
    need(plain.fingerprint() == pin and grouped.fingerprint() == prior["geometry"] and
         all(h.fingerprint() == fits[k]["digest"] for k, h in heads.items()), "changed fits")
    return dict(**FIELDS, geometry=pin, fits=fits, namespaces=results,
                replica_unseen=decision(results["replica"]["unseen"]))


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--transfer", type=Path, required=True)
    args = p.parse_args()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = measure(frozen_pairs.load(args.training, TRAIN),
                         frozen_transfer.load(args.transfer, TRANSFER))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
