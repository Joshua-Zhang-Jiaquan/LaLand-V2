"""Authenticated replay. Keep individual embeddings, keys and outputs private."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import frozen_pairs
import frozen_transfer
from neural_pairs import White, digest, need, optimize
from neural_pairs.__main__ import compare, loss, panel
from neural_views.score import indices
from value_contrast.__main__ import invariant
from value_contrast.score import Encoder, covariances, direction, moments
from value_difference.__main__ import Difference
from . import HEADS, PAIRS, FIELDS, TRAIN, TRANSFER, previous, passes


def codes(x):
    need(x.dtype.str == "<f4" and x.shape[1:] == (2, 16, 16)
         and len(x) and np.isfinite(x).all(), "invalid pages")
    return np.ascontiguousarray(x).view("V64").reshape(len(x), 2, 16)


def dictionary(x):
    """Vectors common to every row of at least one training quartet."""
    need(len(x) % 4 == 0, "incomplete quartet")
    stable = set()
    for rows in codes(x).reshape(-1, 4, 32):
        stable.update(set.intersection(*(set(row.tolist()) for row in rows)))
    return frozenset(stable)


@dataclass(frozen=True)
class Geometry:
    axis: Encoder
    root: np.ndarray
    stable: frozenset

    @classmethod
    def fit(cls, x):
        stable = dictionary(x)
        white = White.fit(x)
        mu, w, b = covariances(moments(white(x), False))
        axis = Encoder(white, False, mu, direction(w, b))
        values, basis = np.linalg.eigh(b)
        ridge = 1.e-4 * b.trace() / len(b)
        root = (basis * (values + ridge)**-0.5) @ basis.T
        return cls(axis, root, stable)

    def project(self, x):
        centered = moments(self.axis.white(x), False) - self.axis.center
        return np.einsum("npi,ij->npj", centered, self.root, optimize=False)

    def surviving(self, x):
        words = codes(x)
        return np.fromiter((k not in self.stable for k in words.ravel().tolist()),
                           dtype=bool, count=words.size).reshape(words.shape)

    def feature(self, x, name):
        if name == "null":
            return np.zeros((len(x), 1))
        if name == "novelty":
            slots = self.axis.white(x) * self.surviving(x)[..., None]
            pair = np.sort(slots, axis=2).sum(2)  # Canonical summation, independent of position.
        else:
            need(name == "full", "unknown feature")
            pair = self.project(x)
        return np.square(pair[:, 0] - pair[:, 1]).sum(1, keepdims=True)

    def diagnostics(self, x):
        pooled = self.project(x).sum(1).reshape(-1, 4, len(self.root))
        changes = pooled - pooled.mean(1, keepdims=True)
        axis = np.linalg.solve(self.root, self.axis.axis)
        along = changes @ (axis / np.linalg.norm(axis))
        counts = self.surviving(x).sum(2)
        return dict(total=float(np.square(changes).sum(-1).mean()),
                    retained=float(np.square(along).mean()), survivors=int(counts.sum()),
                    one_each=int((counts == 1).all(1).sum()))

    def fingerprint(self):
        h = sha256((self.axis.fingerprint() + digest(self.root)).encode())
        for key in sorted(self.stable):
            h.update(key)
        return h.hexdigest()


@dataclass(frozen=True)
class Head:
    geometry: Geometry
    name: str
    mean: float
    scale: float
    weight: np.ndarray
    bias: np.ndarray

    @classmethod
    def fit(cls, geometry, name, x, y):
        z = geometry.feature(x, name)
        constant = bool(np.all(z == z[0]))
        need(not constant or name in ("null", "novelty"), "constant full distance")
        mu = float(z[0, 0] if constant else z.mean())
        scale = 1. if constant else float(np.sqrt(np.square(z - mu).mean()))
        need(np.isfinite(scale) and scale > 0, "invalid fit")
        return cls(geometry, name, mu, scale, *optimize((z - mu) / scale, y))

    def __call__(self, x):
        z = (self.geometry.feature(x, self.name) - self.mean) / self.scale
        logits = z * self.weight + self.bias
        need(np.isfinite(logits).all(), "invalid logits")
        return logits

    def fingerprint(self):
        return digest(np.array([float(HEADS.index(self.name)), self.mean, self.scale]),
                      self.weight, self.bias)


def observe(heads, data, idx, draws, expected):
    scores, losses = {}, {}
    x = data["raw"][idx]
    for k, h in heads.items():
        logits = invariant(h, x)
        if k == "null":
            need(np.all(logits == logits[0]), "null changed")
        s, l = [], []
        panel(s, l, logits, data["labels"][idx].astype(np.int64) + 90, True)
        scores[k], losses[k] = s[0], l[0]
    need(scores["axis"] == expected, "parent score drift")
    effects = {k: compare(losses[a] - losses[b], draws) for k, (a, b) in PAIRS.items()}
    return dict(scores=scores, effects=effects, diagnostics=heads["full"].geometry.diagnostics(x))


def measure(training, transfer):
    prior = previous()
    sl = frozen_pairs.SPLITS["fit"]
    x = training["raw"][sl]
    need(len(x) == 768, "fit coverage")
    g = Geometry.fit(x)
    pin = g.fingerprint()
    fixed = prior["fits"]["squared"]
    need(g.axis.fingerprint() == fixed["encoder"], "changed frozen axis")
    y = training["labels"][sl].astype(np.int64) + 90
    heads = dict(axis=Difference.fit(g.axis, "squared", x, y))
    heads.update({k: Head.fit(g, k, x, y) for k in HEADS[1:]})
    fits = {k: dict(digest=h.fingerprint(), fitted_nll=float(loss(h(x), y).mean()))
            for k, h in heads.items()}
    need(all(v == fixed[k] for k, v in fits["axis"].items()), "changed parent fit")
    draws = np.random.Generator(np.random.PCG64(42)).integers(0, 12, size=(10000, 12))
    results = {}
    for i, name in enumerate(frozen_transfer.NAMESPACES):
        results[name] = {}
        for j, v in enumerate(frozen_transfer.VIEWS):
            old = prior["namespaces"][name]["panels"][v]["scores"]["squared"]
            results[name][v] = observe(heads, transfer, indices(i, j), draws, old)
    need(g.fingerprint() == pin and all(h.fingerprint() == fits[k]["digest"]
         for k, h in heads.items()), "changed parameters")
    return dict(**FIELDS, fits=fits, geometry=pin, dictionary=len(g.stable),
                namespaces=results, replica_unseen=passes(results["replica"]["unseen"]))


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--transfer", type=Path, required=True)
    args = p.parse_args()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = measure(frozen_pairs.load(args.training, TRAIN),
                         frozen_transfer.load(args.transfer, TRANSFER))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
