"""Prefix-only mixtures over group odds, with no tokens or labels in predict()."""

from array import array
from math import exp2, fsum, isfinite, log2, nextafter

import numpy as np

POLICIES = ("original", "static", "listed", "novel", "tree")
_BITS = tuple(range(-3, 4))
_ODDS = tuple(exp2(k) for k in _BITS)
_PRIOR = (-4., -4., -3., -1., -3., -4., -4.)  # normalized base-2 log weights
_MIN = nextafter(0., 1.)


def _split(logs, a, b):
    """Return two conditional scaling factors and the evidence denominators."""
    if not a or not b:
        return 1., 1., None  # deterministic or empty parent
    total = a + b
    p, q = a/total, b/total
    # All denominators lie in [1/8, 8], even when one child is subnormal.
    den = tuple(r*p + q for r in _ODDS)
    weights = tuple(map(exp2, logs))
    norm = fsum(weights)
    terms = tuple(w/d for w, d in zip(weights, den))
    return fsum(r*t for r, t in zip(_ODDS, terms))/norm, fsum(terms)/norm, den


def _learn(logs, den, first):
    if den is None:
        return
    # The accepted child's native likelihood is common to all seven experts.
    # Cancel it before taking logs. Keep the full log tail for later recovery.
    post = [w + ((k if first else 0) - log2(d)) for w, k, d in zip(logs, _BITS, den)]
    pivot = max(post)
    z = pivot + log2(fsum(exp2(w-pivot) for w in post))
    for i, w in enumerate(post):
        logs[i] = w - z


def _scale(x, factor):
    # Saturate only a positive product that rounds all the way to FP64 zero.
    value = x*factor
    return _MIN if x > 0. and value == 0. else value


class State:
    """One document in listed, other seen, unseen order. Observe once per forecast."""

    __slots__ = ("_policy", "_nodes", "_pending")

    def __init__(self, policy):
        if type(policy) is not str or policy not in POLICIES:
            raise ValueError("unknown odds policy")
        n = 2 if policy == "tree" else int(policy in ("listed", "novel"))
        self._policy = policy
        self._nodes = tuple(array("d", _PRIOR) for _ in range(n))
        self._pending = None

    @property
    def state_bytes(self):
        """Adaptive FP64 payload, excluding transient forecast work and object headers."""
        return sum(node.itemsize * len(node) for node in self._nodes)

    def predict(self, mass, peak, priority):
        """Supply three absolute masses, absolute peaks and tie priorities in group order."""
        if self._pending is not None:
            raise RuntimeError("observe the preceding forecast first")
        m, h, order = np.asarray(mass), np.asarray(peak), np.asarray(priority)
        if (m.shape != (3,) or h.shape != (3,) or order.shape != (3,)
                or m.dtype.kind not in "fiu" or h.dtype.kind not in "fiu"
                or order.dtype.kind not in "iu"):
            raise ValueError("expected three probabilities, peaks and integer priorities")
        m, h = tuple(map(float, m)), tuple(map(float, h))
        if (not all(isfinite(v) and ((v == t == 0.) or 0. < t <= v <= 1.)
                    for v, t in zip(m, h)) or abs(fsum(m)-1.) > 1e-12):
            raise ValueError("inconsistent mass or peak")

        name = self._policy
        root = child = None
        if name != "original":
            logs = self._nodes[0] if self._nodes else _PRIOR
            listed, other, novel = m
            if name == "novel":
                u, seen, root = _split(logs, novel, listed+other)
                factors = (seen, seen, u)
            else:
                l, rest, root = _split(logs, listed, other+novel)
                if name == "listed":
                    factors = (l, rest, rest)
                else:
                    second = self._nodes[1] if self._nodes else _PRIOR
                    u, s, child = _split(second, novel, other)
                    factors = (l, rest*s, rest*u)
            # Multiply by the same odds-preserving scale inside each group.
            scaled = tuple(_scale(v, f) for v, f in zip(m, factors))
            norm = fsum(scaled)
            m_out = tuple(v/norm for v in scaled)
            h = tuple(_scale(v, f)/norm for v, f in zip(h, factors))
        else:
            m_out = m

        winner = min(range(3), key=lambda i: (-h[i], int(order[i])))
        self._pending = m, root, child
        return np.array(m_out, dtype=np.float64), np.array(h, dtype=np.float64), winner

    def observe(self, group):
        """Accept a supported group, updating only the visited non-deterministic nodes."""
        if self._pending is None:
            raise RuntimeError("predict before observing an outcome")
        m, root, child = self._pending
        if (not (type(group) is int or isinstance(group, np.integer))
                or not 0 <= group < 3 or not m[int(group)]):
            raise ValueError("unsupported accepted group")
        g = int(group)
        if self._nodes:
            _learn(self._nodes[0], root, g == (2 if self._policy == "novel" else 0))
            if self._policy == "tree" and g != 0:
                _learn(self._nodes[1], child, g == 2)
        self._pending = None
