"""A second affine decision on the support selector's existing features."""

from dataclasses import dataclass

import torch
from chain_dev import mix
from chain_transfer import audit, selector
from data import check

SCALE = 1_000_000
FLOOR = -(1 << 60)
DIM = 16
RANK = 3


@dataclass(frozen=True)
class Observations:
    features: torch.Tensor
    top: torch.Tensor


def observe(reader, items):
    """Only the selected pair and most recent page enter. No target or task."""
    pair = mix.collect(items)
    x = selector.features(pair)
    check(
        torch.equal(x, torch.from_numpy(audit.independent_features(pair)).double()),
        "feature replay mismatch",
    )
    _, top, _ = reader.address(items)
    return Observations(x.to(torch.int64), top)


def checked(x, top):
    n = len(x)
    check(
        n > 0
        and x.dtype == top.dtype == torch.int64
        and x.device.type == top.device.type == "cpu"
        and x.shape == (n, DIM)
        and top.shape == (n, 4)
        and bool(((x >= 0) & (x <= 16)).all())
        and bool((x[:, -1] <= 1).all())
        and bool(((top >= -1) & (top < 248070)).all()),
        "invalid copy decision inputs",
    )
    return (top >= 0).all(-1)


def coefficients(x, positive):
    check(
        x.ndim == 2
        and x.shape[1] == DIM
        and x.dtype == torch.int64
        and positive.shape == x.shape[:1]
        and positive.dtype == torch.bool
        and selector.RIDGE == 0.001,
        "invalid calibration fit",
    )
    fitted = selector.fit(x.double(), positive, ~positive)
    check(fitted.abs().max() < 10000, "coefficient range")
    return (fitted * SCALE).round().long().tolist()


def scores(obs, weights):
    valid = checked(obs.features, obs.top)
    check(
        type(weights) is list
        and len(weights) == DIM + 1
        and all(type(w) is int and abs(w) <= 10000 * SCALE for w in weights),
        "invalid coefficients",
    )
    raw = obs.features @ torch.tensor(weights[1:], dtype=torch.int64) + weights[0]
    return torch.where(valid, raw, FLOOR)


def threshold(values):
    check(
        values.shape == (3072, 2, 8) and values.dtype == torch.int64,
        "calibration requires both lengths in each training document",
    )
    maxima = values.flatten(1).amax(1)
    chosen = max(0, int(torch.topk(maxima, RANK).values[-1]))
    check(int((maxima > chosen).sum()) < RANK, "unresolved calibration ties")
    return chosen


def decide(obs, weights, cutoff):
    check(type(cutoff) is int and 0 <= cutoff < 2**60, "invalid abstention threshold")
    return scores(obs, weights) > cutoff
