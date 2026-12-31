"""A scalar predictive state for a fixed two-page copy head. NumPy reference."""

from dataclasses import dataclass

import numpy as np

RIDGE = 1e-4
WIDTH = 32
DIMENSIONS = {"B": 1, "C": 3, "D": 4}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sigmoid(t):
    """Includes the zero-support posterior at minus infinity."""
    return np.exp(-np.logaddexp(0.0, -t))


def potential(u, d):
    """Log partition increment. An impossible event stays impossible."""
    return np.logaddexp(0.0, u + d) - np.logaddexp(0.0, u)


def state(gate, posterior):
    """Consume the target after making the prediction. Reset every block."""
    g, q = np.asarray(gate, dtype=np.float64), np.asarray(posterior, dtype=np.float64)
    check(
        g.shape == q.shape
        and g.ndim >= 1
        and g.shape[-1] == WIDTH
        and ((0 <= g) & (g <= 1) & (0 <= q) & (q <= 1)).all(),
        "expected aligned probability blocks",
    )
    s = np.zeros_like(g)
    for t in range(1, WIDTH):
        s[..., t] = (7 * s[..., t - 1] + (q[..., t - 1] - g[..., t - 1])) / 8
    return s


@dataclass(frozen=True)
class Record:
    """One aligned array per statistic, final axis is the block position.

    u is the original copy logit. z is the original posterior logit after
    observing the token. cost is the normalized trained-mixture log loss.
    """

    u: np.ndarray
    z: np.ndarray
    cost: np.ndarray

    def __post_init__(self):
        u, z, loss = self.u, self.z, self.cost
        check(
            all(
                isinstance(v, np.ndarray) and v.dtype == np.float64
                for v in (u, z, loss)
            )
            and u.ndim >= 2
            and u.shape == z.shape == loss.shape
            and u.shape[-1] == WIDTH
            and u.size > 0
            and np.isfinite(u).all()
            and (np.isfinite(z) | np.isneginf(z)).all()
            and np.isfinite(loss).all()
            and (loss >= 0).all(),
            "invalid copy evidence",
        )

    def features(self):
        g, q = sigmoid(self.u), sigmoid(self.z)
        first = np.zeros_like(g)
        first[..., 0] = 1
        return np.stack((np.ones_like(g), 2 * g - 1, first, state(g, q)), -1)

    def shifts(self, weights):
        check(set(weights) == set(DIMENSIONS), "expected all three fits")
        x = self.features()
        out = {"A": np.zeros_like(self.u)}
        for key, p in DIMENSIONS.items():
            w = np.asarray(weights[key], dtype=np.float64)
            check(w.shape == (p,) and np.isfinite(w).all(), "invalid coefficients")
            if key == "D":
                out["D_zero"] = x[..., :3] @ w[:3]
                out[key] = out["D_zero"] + x[..., 3] * w[3]
            else:
                out[key] = x[..., :p] @ w
        return out

    def changed(self, d):
        check(
            d.shape == self.u.shape and np.isfinite(d).all(),
            "invalid residual",
        )
        change = potential(self.u, d) - potential(self.z, d)
        upper = potential(self.u, d) - sigmoid(self.z) * d
        check(
            np.isfinite(change).all()
            and (change <= upper + 1e-10).all()
            and (self.cost + change >= -1e-9).all(),
            "invalid loss increment or Jensen bound",
        )
        return self.cost + change


def objective(w, x, u, q):
    """Convex offset logistic fit with the trained component posterior as label."""
    d = x @ w
    p = sigmoid(u + d)
    n = len(u)
    loss = np.mean(potential(u, d) - q * d) + RIDGE * (w @ w) / 2
    grad = x.T @ (p - q) / n + RIDGE * w
    curvature = (x.T * (p * (1 - p))) @ x / n + RIDGE * np.eye(len(w))
    return loss, grad, curvature


def solve(record, x):
    u = record.u.ravel()
    q = sigmoid(record.z.ravel())
    w = np.zeros(x.shape[-1], dtype=np.float64)
    x = np.ascontiguousarray(x.reshape(len(u), len(w)))
    for i in range(61):
        bound, grad, h = objective(w, x, u, q)
        error = float(np.linalg.norm(grad, ord=np.inf))
        if error < 1e-8:
            loss = record.changed((x @ w).reshape(record.u.shape))
            delta = float(np.mean(loss - record.cost))
            check(delta <= bound + 1e-10 and bound <= 1e-10, "failed training check")
            return dict(
                weights=w.tolist(),
                iterations=i,
                gradient=error,
                bound=float(bound),
                training_gain=-delta,
            )
        check(i < 60, "optimization did not converge")
        update = np.linalg.solve(h, grad)
        descent = grad @ update
        check(descent > 0, "nonpositive Newton decrement")
        for j in range(40):
            scale = 0.5**j
            alt = w - scale * update
            candidate = objective(alt, x, u, q)[0]
            if candidate <= bound - 1e-4 * scale * descent + 1e-15:
                w = alt
                break
        else:
            raise ValueError("line search failed")
    raise AssertionError("unreachable")


def fit(record):
    x = record.features()
    return {key: solve(record, x[..., :p]) for key, p in DIMENSIONS.items()}
