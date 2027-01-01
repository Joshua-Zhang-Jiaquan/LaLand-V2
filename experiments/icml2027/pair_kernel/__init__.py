"""Content-only, permutation-invariant page features and a 96-token linear softmax."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import fsum, isfinite
from struct import pack

from pair_access import V, need
from pair_probability import distribution

MODES = ("centered", "raw", "within", "pooled", "null")


def histograms(pages):
    need(type(pages) is tuple and len(pages) == 2 and all(
        p is None or (type(p) is bytes and len(p) == 16 and max(p) < V) for p in pages
    ), "two visible pages or missing masks required")
    return tuple(Counter(p or b"") for p in pages)


def counts(pages):
    """Return cross collisions, unordered within collisions and union cardinality."""
    a, b = histograms(pages)
    if not a or not b:
        return 0, 0, len(a) + len(b)
    cross = within = 0
    keys = a.keys() | b.keys()
    for k in keys:
        n, m = a[k], b[k]
        cross += n*m
        within += (n*(n-1) + m*(m-1)) // 2
    return cross, within, len(keys)


def audit(pages):
    """Outside the measured forwards, independently check the invariances."""
    c, w, bins = original = counts(pages)
    a, b = histograms(pages)
    if a and b:
        norm = sum((a[k]-b[k])**2 for k in range(V))
        need(2*(c-w) == 32-norm, "collision identity")
    rename = bytes((5*i+7) % V for i in range(V)) + bytes(256-V)
    left, right = pages
    permuted = (left[::-1] if left else None, right[3:]+right[:3] if right else None)
    changed = tuple(p.translate(rename) if p else None for p in pages)
    need(original == counts(pages[::-1]) == counts(permuted) == counts(changed),
         "content symmetry")
    return c, w, bins


def displacement(before, after):
    """Classify same-address replacements without knowing their slots or IDs."""
    a, b = histograms(before)
    c, d = histograms(after)
    if not (a and b and c and d):
        return "missing", None
    extra, other = c-a, d-b
    if extra != other:
        return "unequal_additions", None
    removed_left, removed_right = a-c, b-d
    old = [a[k]-b[k] for k in range(V)]
    new = [c[k]-d[k] for k in range(V)]
    need(all(new[k] == old[k] - removed_left[k] + removed_right[k] for k in range(V)),
         "distractor cancellation")
    change = sum(x*x for x in new) - sum(x*x for x in old)
    return ("different" if old != new else "same"), change


@dataclass
class Work:
    rows: int = 0
    visits: int = 0
    bins: int = 0
    active: int = 0

    def report(self):
        need(0 < self.rows and self.active <= self.rows and self.bins <= self.visits <= 32*self.rows,
             "scalar work")
        return dict(rows=self.rows, visits=self.visits, bins=self.bins, active=self.active,
                    visits_per_row=self.visits/self.rows, bins_per_row=self.bins/self.rows)


class Scalar:
    """One FP64 slope and intercept per output ID. No preferred input IDs."""

    def __init__(self, mode):
        need(mode in MODES, "unknown collision feature")
        self.mode = mode
        self.bias = [0.]*V
        self.slope = [0.]*V
        self.steps = 0

    def value(self, pages, work=None):
        c, w, bins = counts(pages)
        x = dict(centered=(c-w)/4, raw=c/4, within=-w/4,
                 pooled=(c+w)/124, null=0.)[self.mode]
        if work is not None:
            work.rows += 1
            work.visits += sum(len(p) for p in pages if p)
            work.bins += bins
            work.active += x != 0.
        return x

    def _logits(self, x):
        return tuple(a+b*x for a, b in zip(self.bias, self.slope, strict=True))

    def __call__(self, pages, work=None):
        return self._logits(self.value(pages, work))

    def update(self, rows, labels, work=None):
        need(len(rows) == len(labels) == 4 and all(type(y) is int and y in range(V) for y in labels),
             "one training quartet")
        xs = [self.value(p, work) for p in rows]
        probs = [distribution(self._logits(x))[0] for x in xs]
        for weights, values in ((self.bias, (1.,)*4), (self.slope, xs)):
            for j in range(V):
                expected = fsum(p[j]*v for p, v in zip(probs, values, strict=True))
                observed = fsum(v for y, v in zip(labels, values, strict=True) if y == j)
                weights[j] -= 4./len(rows)*(expected-observed)
        self.steps += 1

    def digest(self):
        need(all(isfinite(v) for v in self.bias+self.slope), "nonfinite scalar head")
        return sha256(self.mode.encode()+pack("<I192d", self.steps, *self.bias, *self.slope)).hexdigest()
