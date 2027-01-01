"""Training-only direction estimation and scalar classification in FP64."""
from dataclasses import dataclass

import numpy as np

from neural_pairs import White, digest, need, optimize


def moments(x, linear):
    """Page means of whitened vectors or their symmetric outer products."""
    need(x.dtype == np.float64 and x.ndim == 4 and x.shape[1:] == (2, 16, 16)
         and len(x) and np.isfinite(x).all(), "invalid slots")
    # Fix FP summation order without looking at the original slot index.
    order = np.lexsort(np.moveaxis(x[..., ::-1], -1, 0))
    x = np.take_along_axis(x, order[..., None], axis=2)
    if linear:
        return x.mean(2)
    gram = np.einsum("npsi,npsj->npij", x, x, optimize=False) / 16
    i, j = np.triu_indices(16)
    return np.ascontiguousarray(gram[..., i, j] * np.where(i == j, 1., np.sqrt(2.)))


def covariances(m):
    need(m.ndim == 3 and len(m) > 0 and len(m) % 4 == 0 and m.shape[1] == 2
         and m.dtype == np.float64 and np.isfinite(m).all(), "incomplete fit quartets")
    d = m.shape[-1]
    rows = m.reshape(-1, 4, 2, d)
    centroid = rows.mean(1, keepdims=True)
    residuals = (rows - centroid).reshape(-1, d)
    means = centroid.reshape(-1, d)
    center = means.mean(0)
    means = means - center
    return center, residuals.T @ residuals / len(residuals), means.T @ means / len(means)


def direction(w, b=None):
    """Top generalized direction, or the leading within-quartet direction."""
    root = np.eye(len(w))
    if b is not None:
        values, vectors = np.linalg.eigh(b)
        ridge = 1.e-4 * b.trace() / len(b)
        need(ridge > 0 and values[0] + ridge > 0, "degenerate between covariance")
        root = (vectors * (values + ridge)**-0.5) @ vectors.T
    a = root @ w @ root.T
    values, vectors = np.linalg.eigh((a + a.T) / 2)
    need(values[-1] > 0 and values[-1] - values[-2] > 1.e-10 * values[-1],
         "ambiguous leading direction")
    u = root.T @ vectors[:, -1]
    u /= np.linalg.norm(u)
    return u if u[np.argmax(abs(u))] > 0 else -u


@dataclass(frozen=True)
class Encoder:
    white: White
    linear: bool
    center: np.ndarray
    axis: np.ndarray

    def __call__(self, x):
        m = moments(self.white(x), self.linear)
        return np.einsum("npi,i->np", m - self.center, self.axis, optimize=False)

    def fingerprint(self):
        return digest(self.white.mean, self.white.transform, self.center, self.axis)


def encoders(white, x):
    """Quartet membership enters here only. Both sides use the same map."""
    slots = white(x)
    mu, w, b = covariances(moments(slots, False))
    quadratic = Encoder(white, False, mu, direction(w, b))
    within = Encoder(white, False, mu, direction(w))
    mu, w, b = covariances(moments(slots, True))
    linear = Encoder(white, True, mu, direction(w, b))
    return dict(contrast=quadratic, within=within, linear=linear, additive=quadratic)


def feature(scores, additive):
    x, y = scores.T
    return ((x + y) / 2 if additive else x * y)[:, None]


@dataclass(frozen=True)
class Scalar:
    encoder: Encoder
    additive: bool
    mean: np.ndarray
    scale: float
    weight: np.ndarray
    bias: np.ndarray

    @classmethod
    def fit(cls, encoder, additive, x, labels):
        z = feature(encoder(x), additive)
        mean = z.mean(0)
        z = z - mean
        scale = float(np.sqrt(np.square(z).mean()))
        need(np.isfinite(scale) and scale > 0, "constant training feature")
        return cls(encoder, additive, mean, scale, *optimize(z / scale, labels))

    def __call__(self, x):
        z = (feature(self.encoder(x), self.additive) - self.mean) / self.scale
        logits = z * self.weight + self.bias
        need(np.isfinite(logits).all(), "invalid logits")
        return logits

    def fingerprint(self):
        e = self.encoder
        return digest(e.white.mean, e.white.transform, e.center, e.axis, self.mean,
                      np.array([float(self.additive), self.scale]), self.weight, self.bias)
