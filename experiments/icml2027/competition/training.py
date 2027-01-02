"""One-thread training recipe for the matched posterior feedback comparison."""

from dataclasses import dataclass
from hashlib import sha256
from math import cos, pi, sqrt

import numpy as np

from sketch_trial.training import TrainingRow
from . import objective

DIM = 1168
EPOCHS = 32
STEPS = 48
MODES = ("once", "fixed", "update")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _array(x):
    return (type(x) is np.ndarray and x.shape == (DIM,) and x.dtype == np.float64
            and np.isfinite(x).all())


def _natural(i, low, high):
    _require(type(i) is int and low <= i <= high, "outside schedule")


def permutations():
    """A fresh generator decouples order from changes to initialization."""
    rng = np.random.Generator(np.random.PCG64(42))
    rows = np.stack([rng.permutation(192) for _ in range(EPOCHS)]).astype("<i4")
    rows.setflags(write=False)
    return rows


def rate(j):
    """One-based update, including both endpoints of the schedule."""
    _natural(j, 1, STEPS * EPOCHS)
    if j <= STEPS:
        return .01 * j / STEPS
    return .001 + .0045 * (1 + cos(pi * (j - STEPS) / ((EPOCHS-1) * STEPS)))


@dataclass(frozen=True)
class State:
    mode: str
    step: int
    params: np.ndarray
    first: np.ndarray
    second: np.ndarray

    def check(self):
        _natural(self.step, 0, STEPS * EPOCHS)
        _require(type(self.mode) is str and self.mode in MODES, "unknown transition")
        _require(all(_array(x) for x in (self.params, self.first, self.second)),
                 "invalid parameters or optimizer")
        _require((self.second >= 0).all(), "negative second moment")
        if not self.step:
            _require(not self.first.any() and not self.second.any(), "dirty initialization")
        return self

    def digest(self):
        """Use a canonical independent checksum for the model plus optimizer."""
        self.check()
        h = sha256(b"competition-v1/" + self.mode.encode() + self.step.to_bytes(4, "little"))
        for u in (self.params, self.first, self.second):
            h.update(u.astype("<f8", copy=False).tobytes())
        return h.hexdigest()


def start(mode):
    rng = np.random.Generator(np.random.PCG64(42))
    p = np.concatenate([*(rng.standard_normal((d, 16)).ravel() / sqrt(d)
                          for d in (40, 16, 16)), np.zeros(16)])
    return State(mode, 0, p, np.zeros_like(p), np.zeros_like(p)).check()


def update(state, gradient):
    """One AdamW update with the already averaged data gradient."""
    state.check()
    j = state.step + 1
    alpha = rate(j)
    _require(_array(gradient), "invalid gradient")
    norm = float(np.linalg.norm(gradient))
    _require(np.isfinite(norm), "nonfinite gradient norm")
    g = gradient / max(1., norm)
    m = .9 * state.first + .1 * g
    v = .99 * state.second + .01 * (g * g)
    d = (m / (1. - .9**j)) / (np.sqrt(v / (1. - .99**j)) + 1e-8)
    p = (1. - .01 * alpha) * state.params - alpha * d
    return State(state.mode, j, p, m, v).check(), norm


def _batch(state, theta, order, fetch):
    """Sum per-document gradients in the fixed order. All documents have 256 targets."""
    _require(len(order) == 4 and len(set(order)) == 4, "wrong batch")
    grad = np.zeros(DIM)
    total = 0.
    candidates = 0
    for i in order:
        _natural(i, 0, 191)
        row = fetch(i)
        _require(isinstance(row, TrainingRow) and row.arm == "S" and row.index == i,
                 "expected the selected training-side S row")
        row.validate()
        width = np.diff(row.batch.ptr)
        _require(((width >= 15) & (width <= 79)).all(), "wrong sparse width")
        cost, g = objective(row.batch, theta, state.params, state.mode, row.y, row.logp)
        _require(np.isfinite(cost) and _array(g), "invalid training output")
        grad += g
        total += cost
        candidates += len(row.batch.words)
    state, norm = update(state, grad / 4.)
    return state, total / 4., norm, candidates


def epoch(state, theta, fetch):
    """Advance a full epoch. Callers authenticate rows and persist complete boundaries."""
    state.check()
    _require(state.step % STEPS == 0, "incomplete epoch")
    e = state.step // STEPS
    _natural(e, 0, EPOCHS-1)
    if e == 0:
        _require(state.digest() == start(state.mode).digest(), "wrong initial parameters")
    order = permutations()[e]
    losses, norms, counts = [], [], []
    before = state.digest()
    for row in order.reshape(STEPS, 4):
        state, value, norm, candidates = _batch(state, theta, row.tolist(), fetch)
        losses.append(value)
        norms.append(norm)
        counts.append(candidates)
    _require(state.step == (e+1)*STEPS, "incomplete update sequence")
    stats = dict(epoch=e+1, step=state.step, before=before, after=state.digest(),
                 order=sha256(order.tobytes()).hexdigest(), targets=192*256,
                 candidates=sum(counts), updates=STEPS, rate_first=rate(state.step-STEPS+1),
                 rate_last=rate(state.step), loss=float(np.mean(losses)),
                 mean_gradient_norm=float(np.mean(norms)), max_gradient_norm=max(norms),
                 clipped=sum(value > 1. for value in norms))
    return state, stats
