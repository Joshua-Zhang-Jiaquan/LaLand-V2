"""Whole-pair likelihood and contiguous-interval diagnostics for one frozen panel."""

from math import log

import numpy as np

import short_reader_262 as development
from reader_transfer_131.effects import EPS, weights as training_weights

VIEWS = ("intact", "truncated", "exchanged")
POLICIES = ("buffer", "full", "uncapped", "cap", "half", "proposal")
PRIMARY = ("buffer", "half", "cap", "truncated", "exchanged")
CAP = log(2) / 4
LIMIT = CAP + 1e-9


def _validate(loss, primary):
    development.require(
        type(loss) is dict and type(primary) is bool, "one panel and a boolean flag"
    )
    b = loss.get("buffer")
    development.require(isinstance(b, np.ndarray) and b.ndim == 4, "missing buffer")
    pairs = len(b)
    policies = POLICIES + (("filtered",) if pairs == 36 else ())
    development.require(
        pairs in (20, 36) and (pairs == 20 or not primary) and set(loss) == set(policies),
        "wrong panel, policies or primary flag",
    )
    for x in loss.values():
        development.require(
            isinstance(x, np.ndarray)
            and not np.ma.isMaskedArray(x)
            and x.shape == (pairs, 2, 3, 256)
            and x.dtype == np.float64
            and np.isfinite(x).all()
            and x.min() >= 0,
            "expected complete nonnegative FP64 losses",
        )
    development.require(
        all(np.array_equal(b[:, :, i], b[:, :, 0]) for i in (1, 2)),
        "buffer changed under a distant intervention",
    )
    if pairs == 36:
        # The training crop leaves exactly the buffered index. Floating-point
        # mixture arithmetic can still round B slightly when combining B with B.
        development.require(
            np.array_equal(loss["full"][:, :, 1], b[:, :, 1])
            and all(np.max(np.abs(x[:, :, 1] - b[:, :, 1])) <= 2e-10 for x in loss.values()),
            "truncated training view must equal buffer",
        )
    return pairs, policies


def _worst(excess):
    """Maximal excess including the empty interval, independently per recipient and view."""
    run = np.zeros(excess.shape[:-1], dtype=np.float64)
    best = np.zeros_like(run)
    # Reset at a negative running sum. A very large earlier improvement must
    # never round a later positive interval away when subtracting prefix sums.
    for increment in np.moveaxis(excess, -1, 0):
        np.add(run, increment, out=run)
        np.maximum(run, 0, out=run)
        np.maximum(best, run, out=best)
    return best


def _estimator(pairs):
    if pairs == 20:
        rng = np.random.Generator(np.random.PCG64(42))
        w = np.stack([development.fractions(10, rng) for _ in development.GROUPS])
    else:
        w = training_weights()

    def estimate(vector):
        development.require(
            vector.shape == (pairs,) and np.isfinite(vector).all(), "missing reciprocal pairs"
        )
        if pairs == 20:
            row, boot, _ = development.summarize(vector.reshape(2, 10), w)
        else:
            boot = w @ vector
            row = dict(
                mean=float(vector.mean()),
                ci95=np.quantile(boot, (0.025, 0.975)).tolist(),
                by_domain=dict(en=float(vector[:3].mean()), math=float(vector[3:].mean())),
            )
        row.update(
            positive=int((vector > EPS).sum()),
            negative=int((vector < -EPS).sum()),
            ties=int((np.abs(vector) <= EPS).sum()),
        )
        return row, boot

    return estimate


def _panel(loss, primary):
    pairs, policies = _validate(loss, primary)
    estimate = _estimator(pairs)
    levels, risk = {}, {}
    for key in policies:
        x = loss[key]
        excess = x - loss["buffer"]
        span = _worst(excess)
        if key in ("proposal", "cap", "half", "filtered"):
            development.require(span.max() <= LIMIT, "contiguous excess exceeds quarter bit")
        if key == "uncapped":
            development.require(np.cumsum(excess, axis=-1).max() <= LIMIT, "uncapped prefix excess")
        levels[key], risk[key] = {}, {}
        for i, view in enumerate(VIEWS):
            levels[key][view] = estimate(x[:, :, i].mean((1, 2)))[0]
            worst = span[:, :, i]
            risk[key][view] = dict(
                worst=estimate(worst.mean(axis=1))[0],
                max_interval=float(worst.max()),
                intervals_above_cap=int((worst > LIMIT).sum()),
            )
    out = dict(pairs=pairs, recipients=2 * pairs, targets=512 * pairs, levels=levels, risk=risk)
    proposal = loss["proposal"]
    alternatives = dict(
        buffer=loss["buffer"][:, :, 0],
        half=loss["half"][:, :, 0],
        cap=loss["cap"][:, :, 0],
        truncated=proposal[:, :, 1],
        exchanged=proposal[:, :, 2],
        uncapped=loss["uncapped"][:, :, 0],
        full=loss["full"][:, :, 0],
    )
    if pairs == 36:
        alternatives["filtered"] = loss["filtered"][:, :, 0]
    contrasts, errors = {}, []
    for name, other in alternatives.items():
        row, boot = estimate((other - proposal[:, :, 0]).mean((1, 2)))
        contrasts[name] = row
        if pairs == 20 and name in PRIMARY:
            errors.append(np.abs(boot - row["mean"]))
    out["contrasts"] = contrasts
    if pairs == 20:
        radius = float(np.quantile(np.maximum.reduce(errors), 0.95))
        out["radius"] = radius
        for k in PRIMARY:
            mu = contrasts[k]["mean"]
            contrasts[k]["band95"] = [mu - radius, mu + radius]
        if primary:
            wins = [k for k in PRIMARY if contrasts[k]["band95"][0] > 0]
            out["criteria"] = dict(
                positive_lower_band=wins,
                all_five=len(wins) == len(PRIMARY),
                useful_beyond_131k="truncated" in wins and "exchanged" in wins,
            )
    return out


def summarize(loss, *, primary):
    """Analyze one neural length and checkpoint in registered pair order.

    Axes are pair, recipient, view and target. Positive contrasts favor the intact
    proposal. Levels and contrasts are nats per target. Risk uses cumulative nats
    and counts recipients whose worst span exceeds the allowance by over 1e-9.
    Only the caller can attest panel order and the primary 4K neural capture.
    """
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _panel(loss, primary)
    except FloatingPointError as exc:
        raise ValueError("nonfinite panel calculation") from exc
