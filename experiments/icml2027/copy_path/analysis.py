"""Prespecified losses and paired contrasts across the identical recipient suffixes."""

from collections import Counter
from math import fsum

import numpy as np

from dual_history import crop
from short_reader_262 import index
from suffix_cache import oracle
from window_gain import DRAWS, STRATA, fractions, summary

from . import LOG_TWO, State, require, restrict
from .reference import losses as independent

SCOPE = {11650: (262144, 130816), 11778: (524288, 258048)}
CONTROLS = ("near", "full", "local", "fixed", "scalar", "buffer", "exchange")
CANDIDATE = "keyed"
NAMES = (*CONTROLS, CANDIDATE)
ACTIVITY = (
    "match",
    "inherited",
    "remote_inherited",
    "correct_remote_inherited",
    "different_distribution",
)
EPS = 1e-12


def _variation(a, b):
    left, right = dict(a.atoms), dict(b.atoms)
    return 0.5 * (
        abs(a.base - b.base)
        + fsum(
            abs(left.get(y, 0.0) - right.get(y, 0.0))
            for y in left.keys() | right.keys()
        )
    )


def _run(sequence, local, rows, mode, start, cut, contrast=None):
    estimates = []
    forecasts = []
    counts = Counter(dict.fromkeys(ACTIVITY, 0))
    state = State(mode)
    for j, row in enumerate(rows):
        f = state.predict(row, start + j)
        forecasts.append(f.predictive)
        if contrast is not None:
            counts["match"] += int(bool(f.parts))
            counts["different_distribution"] += int(
                _variation(f.predictive, contrast[j]) > EPS
            )
            active = dict(state.active)
            repeated = [(p, y) for p, y, _ in f.parts if p - 1 in active]
            remote = [y for p, y in repeated if p < cut]
            counts["inherited"] += int(bool(repeated))
            counts["remote_inherited"] += int(bool(remote))
        y = sequence[j]
        if contrast is not None:
            counts["correct_remote_inherited"] += int(y in remote)
        value, state = f.observe(y, local[j])
        estimates.append(value)
    observed = np.asarray(estimates)
    error = float(np.max(np.abs(observed - independent(sequence, local, rows, mode))))
    prefix = np.cumsum(observed - np.asarray(local))
    require(
        np.isfinite(prefix).all() and max(prefix) <= LOG_TWO + 2e-10 and error < 2e-10,
        "reference or prefix bound",
    )
    return observed, forecasts, counts, error, max(0.0, float(prefix.max()))


def _cropped(ids, full, start):
    result = []
    for j, row in enumerate(full):
        kept = restrict(row, start)
        expected = oracle._scan(ids[start : len(ids) - 256 + j])
        require(
            crop(row, start) == expected
            and kept == tuple((p + start, y, m) for p, y, m in expected),
            "mismatched posting after crop",
        )
        result.append(kept)
    return result


def score(ids, partner, neural, step):
    width, cut = SCOPE[step]
    for q in (ids, partner):
        require(
            type(q) is np.ndarray
            and q.dtype == np.dtype("<u4")
            and q.shape == (width,)
            and q.max() < 248070,
            "invalid development IDs",
        )
    require(
        type(neural) is np.ndarray
        and neural.shape == (256,)
        and neural.dtype == np.float64
        and np.array_equal(neural.astype(np.float32), neural)
        and np.isfinite(neural).all()
        and neural.min() >= 0,
        "wrong local neural channel",
    )
    y = ids[-256:]
    original = index._rows(ids)
    near = _cropped(ids, original, width - 4096)
    buffer = _cropped(ids, original, cut)
    swap = np.concatenate((partner[:cut], ids[cut:]))
    exchanged = index._rows(swap)
    require(
        np.array_equal(swap[cut:], ids[cut:])
        and all(restrict(r, cut) == b for r, b in zip(exchanged, buffer, strict=True)),
        "exchange modified the recipient",
    )
    # The two original predictors must reproduce the authenticated public means.
    result = dict(
        near=index._posterior(neural, y, near),
        full=index._posterior(neural, y, original),
    )
    local = result["near"].tolist()
    observations = tuple(y.tolist())
    scalar = None
    errors = []
    excess = {}
    for label, rows, mode in (
        ("scalar", original, "scalar"),
        ("fixed", original, "fixed"),
        ("local", near, "keyed"),
        ("buffer", buffer, "keyed"),
        ("exchange", exchanged, "keyed"),
        ("keyed", original, "keyed"),
    ):
        z, forecasts, events, error, worst = _run(
            observations,
            local,
            rows,
            mode,
            width - 256,
            cut,
            contrast=scalar if label == CANDIDATE else None,
        )
        if label == "scalar":
            scalar = forecasts
        errors.append(error)
        excess[label] = worst
        result[label] = z
    return np.stack([result[k] for k in NAMES]), events, max(errors), excess


def _summary(values, weights):
    draws = sum(w @ v for w, v in zip(weights, values, strict=True)) * 0.5
    return summary(values, draws, STRATA[:2]), draws


def _section(x, weights):
    groups = {name: x[:, :, j] for j, name in enumerate(NAMES)}
    levels = {k: _summary(v, weights)[0] for k, v in groups.items()}
    errors = []
    contrasts = {}
    for k in CONTROLS:
        delta = groups[k] - groups[CANDIDATE]
        data, draws = _summary(delta, weights)
        flat = delta.reshape(-1)
        positives = np.flatnonzero(flat > EPS)
        removed = positives[np.argsort(-flat[positives], kind="stable")[:3]]
        data.update(
            better=int(len(positives)),
            worse=int((flat < -EPS).sum()),
            tied=int((abs(flat) <= EPS).sum()),
            median=float(np.median(flat)),
            excluded=int(len(removed)),
            trimmed=float(np.delete(flat, removed).mean()),
        )
        contrasts[k] = data
        errors.append(abs(draws - data["mean"]))
    radius = float(np.quantile(np.stack(errors).max(axis=0), 0.95))
    for d in contrasts.values():
        d["band95"] = [d["mean"] - radius, d["mean"] + radius]
    return dict(levels=levels, contrasts=contrasts, radius=radius)


def aggregate(items, parent):
    require(len(items) == 40, "complete recipient inventory required")
    scores, counts, errors, risk = zip(*items, strict=True)
    scores = np.stack(scores)
    require(
        scores.dtype == np.float64
        and scores.shape == (40, 8, 256)
        and np.isfinite(scores).all()
        and scores.min() >= 0,
        "bad paths",
    )
    rng = np.random.Generator(np.random.PCG64(42))
    weights = [fractions(10, rng) for _ in range(2)]
    panel = scores.reshape(2, 10, 2, 8, 8, 32)
    results = {}
    for k, slots in (
        ("all", slice(None)),
        ("first", slice(1)),
        ("later", slice(1, None)),
    ):
        seen = _section(panel[..., slots].mean(axis=(2, 4, 5)), weights)
        for name, prior in (("near", "short.local"), ("full", "short.full")):
            x = seen["levels"][name]
            y = parent["results"]["outcomes"][k]["paths"][prior]
            require(
                np.allclose(
                    [x["mean"], *x["ci95"], *[x["by_domain"][i] for i in STRATA[:2]]],
                    [y["mean"], *y["ci95"], *[y["by_domain"][i] for i in STRATA[:2]]],
                    atol=2e-10,
                    rtol=0,
                ),
                "parent score mismatch",
            )
        results[k] = seen
    contrasts = results["all"]["contrasts"]
    wins = [k for k in CONTROLS if contrasts[k]["band95"][0] > 0]
    criteria = dict(
        positive_lower=wins,
        existing=all(k in wins for k in ("near", "full")),
        position=all(k in wins for k in ("fixed", "scalar")),
        distance=all(k in wins for k in ("local", "buffer", "exchange")),
        all_seven=len(wins) == len(CONTROLS),
    )
    activity = {}
    for label, group in (
        ("all", counts),
        ("english", counts[:20]),
        ("chinese", counts[20:]),
    ):
        activity[label] = {k: sum(r[k] for r in group) for k in ACTIVITY}
    return dict(
        results=results,
        criteria=criteria,
        activity=activity,
        max_error=max(errors),
        max_prefix={k: max(q[k] for q in risk) for k in NAMES[2:]},
        bootstrap=dict(seed=42, draws=DRAWS, clusters=20, per_language=10),
    )
