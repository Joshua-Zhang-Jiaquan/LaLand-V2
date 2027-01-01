"""Sparse 96-token softmax heads for synthetic two-page histories. No model imports."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import exp, fsum, isfinite, log, sqrt
from struct import pack

from pair_access import V, need

SLOTS = {"add": 32, "aligned": 16, "shifted": 16, "cross": 256}


def features(mode, pages):
    """Return integer counts without any position coordinate or token-type rule."""
    need(mode in SLOTS and type(pages) is tuple and len(pages) == 2 and all(
        x is None or (type(x) is bytes and len(x) == 16 and max(x) < V) for x in pages
    ), "invalid selected pages")
    if mode == "add":
        return Counter((x,) for page in pages if page is not None for x in page)
    a, b = pages
    if a is None or b is None:
        return Counter()
    if mode == "shifted":
        b = b[1:] + b[:1]
    pairs = product(a, b) if mode == "cross" else zip(a, b, strict=True)
    return Counter((min(x, y), max(x, y)) for x, y in pairs)


@dataclass
class Work:
    rows: int = 0
    visits: int = 0
    coordinates: int = 0

    def record(self, terms):
        self.rows += 1
        self.visits += sum(terms.values())
        self.coordinates += len(terms)

    def report(self, mode):
        need(0 < self.rows and self.coordinates <= self.visits <= self.rows*SLOTS[mode],
             "feature count")
        return dict(rows=self.rows, visits=self.visits, coordinates=self.coordinates,
                    visits_per_row=self.visits/self.rows,
                    coordinates_per_row=self.coordinates/self.rows)


def distribution(logits):
    need(len(logits) == V and all(isfinite(x) for x in logits), "vocabulary scores")
    largest = max(logits)
    masses = [exp(x - largest) for x in logits]
    total = fsum(masses)
    return tuple(x/total for x in masses), largest + log(total)


class Head:
    """One independent FP64 coefficient for each feature and output ID, plus intercept."""

    def __init__(self, mode):
        need(mode in SLOTS, "unknown head")
        self.mode = mode
        self.scale = 1 / sqrt(SLOTS[mode])
        self.weights = {}
        self.bias = [0.0] * V
        self.steps = 0

    def _predict(self, terms, work):
        if work is not None:
            work.record(terms)
        z = self.bias.copy()
        # A fixed summation order makes a preserved multiset bitwise invariant.
        for key, count in sorted(terms.items()):
            if key in self.weights:
                factor = count * self.scale
                for i, value in enumerate(self.weights[key]):
                    z[i] += factor * value
        return tuple(z)

    def __call__(self, pages, work=None):
        return self._predict(features(self.mode, pages), work)

    def update(self, rows, labels, work=None):
        """One SGD step on four independent vocabulary predictions. Return pre-step NLL."""
        need(len(rows) == len(labels) == 4 and all(type(y) is int and 0 <= y < V for y in labels),
             "one labelled quartet required")
        terms = [features(self.mode, pages) for pages in rows]
        predicted = [self._predict(t, work) for t in terms]
        probs, normalizers = zip(*(distribution(z) for z in predicted), strict=True)
        # Sum the expected and observed counts separately. This keeps cancellation
        # exact for a perfectly balanced coordinate with identical probabilities.
        def apply(weights, counts, scale):
            observed = Counter()
            for y, count in zip(labels, counts, strict=True):
                observed[y] += count
            active = [(p, c) for p, c in zip(probs, counts, strict=True) if c]
            for k in range(V):
                gradient = fsum(p[k] * c for p, c in active) - observed[k]
                weights[k] -= (4.0 / len(rows)) * scale * gradient

        apply(self.bias, (1,) * 4, 1.0)
        for key in sorted(set().union(*terms)):
            if key not in self.weights:
                self.weights[key] = [0.0] * V
            apply(self.weights[key], [t[key] for t in terms], self.scale)
        self.steps += 1
        return fsum(a-z[y] for a, z, y in zip(normalizers, predicted, labels, strict=True))/4

    def digest(self):
        h = sha256(self.mode.encode() + pack("<I96d", self.steps, *self.bias))
        for key, values in sorted(self.weights.items()):
            need(all(isfinite(v) for v in values), "nonfinite coefficients")
            h.update(bytes(key) + pack("<96d", *values))
        need(all(isfinite(v) for v in self.bias), "nonfinite intercept")
        return h.hexdigest()
