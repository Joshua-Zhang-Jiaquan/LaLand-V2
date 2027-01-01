"""Train-only standardization, fixed pair features and full-vocabulary heads."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

RAW = ("add", "squares", "aligned", "shifted", "cross")
POOLED = ("pooled_add", "pooled_squares", "pooled_pair")
HEADS = RAW + POOLED
VOCAB = 96


def need(flag, message):
    if not flag:
        raise ValueError(message)


def digest(*arrays):
    h = sha256()
    for a in arrays:
        need(a.dtype == np.float64 and np.isfinite(a).all(), "invalid coefficients")
        h.update(str(a.shape).encode("ascii") + b"\0")
        h.update(a.astype("<f8", copy=False).tobytes(order="C"))
    return h.hexdigest()


def pages(x):
    """Represent pooled summaries as one slot. Always retain the native two sides."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 3:
        x = x[:, :, None, :]
    need(x.ndim == 4 and x.shape[0] > 0 and x.shape[1] == 2
         and x.shape[2] in (1, 16) and x.shape[3] == 16
         and np.isfinite(x).all(), "invalid pair array")
    return x


@dataclass(frozen=True)
class White:
    mean: np.ndarray
    transform: np.ndarray

    def __call__(self, x):
        return np.einsum("...i,ij->...j", pages(x) - self.mean, self.transform, optimize=False)

    @classmethod
    def fit(cls, x):
        flat = pages(x).reshape(-1, 16)
        center = flat.mean(0)
        z = flat - center
        values, vectors = np.linalg.eigh(z.T @ z / len(z))
        ridge = 0.0001 * values.mean()
        need(ridge > 0 and values.min() + ridge > 0, "no feature variation")
        return cls(center, (vectors * (values + ridge) ** -0.5) @ vectors.T)


def feature(name, pair):
    """Per-row sufficient statistic. Avoid allocating an outer product for every slot."""
    pair = pages(pair)
    need(name in HEADS and (pair.shape[2] == 1) == (name in POOLED), "wrong source")
    x, y = pair[:, 0], pair[:, 1]
    family = name.removeprefix("pooled_")
    if family == "add":
        return (x + y).mean(axis=1) / 2

    def mul(u, v):
        return np.einsum("nsi,nsj->nij", u, v, optimize=False) / u.shape[1]

    if family == "squares":
        # No interactions between pages.
        out = (mul(x, x) + mul(y, y)) / 2
    else:
        if family == "cross":
            x, y = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
        if family == "shifted":
            y = np.roll(y, 1, axis=1)
        out = mul(x, y)
        out = (out + out.swapaxes(1, 2)) / 2
    return out.reshape(len(out), 16 * 16)


def optimize(z, labels):
    """All 96 output rows update simultaneously. Order within a quartet is immaterial."""
    need(z.ndim == 2 and len(z) > 0 and len(z) % 4 == 0 and np.isfinite(z).all(),
         "invalid fit rows")
    need(labels.shape == (len(z),) and labels.dtype.kind in "iu"
         and 0 <= labels.min() and labels.max() < VOCAB, "invalid targets")
    w = np.zeros((z.shape[1], VOCAB), dtype=np.float64)
    b = np.zeros(VOCAB, dtype=np.float64)
    for i in range(0, len(z), 4):
        t = z[i:i+4]
        logits = t @ w + b
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p[np.arange(4), labels[i:i+4]] -= 1.0
        # eta / quartet size is 4 / 4.
        w -= t.T @ p
        b -= p.sum(0)
    need(np.isfinite(w).all() and np.isfinite(b).all(), "nonfinite fit")
    return w, b


@dataclass(frozen=True)
class Head:
    name: str
    white: White
    mean: np.ndarray
    scale: float
    weight: np.ndarray
    bias: np.ndarray

    @classmethod
    def fit(cls, name, white, source, targets):
        z = feature(name, white(source))
        mean = z.mean(0)
        z = z - mean
        scale = float(np.sqrt(np.square(z).sum(1).mean()))
        need(np.isfinite(scale) and scale > 0, "invalid feature RMS")
        return cls(name, white, mean, scale, *optimize(z / scale, targets))

    def __call__(self, pairs):
        z = (feature(self.name, self.white(pairs)) - self.mean) / self.scale
        logits = np.einsum("ni,ij->nj", z, self.weight, optimize=False) + self.bias
        need(np.isfinite(logits).all(), "invalid logits")
        return logits

    def fingerprint(self):
        return digest(self.white.mean, self.white.transform, self.mean, np.array([self.scale]),
                      self.weight, self.bias)
