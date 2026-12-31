"""Independent likelihood checks and paired F2 history-guard contrasts in nats."""

from math import log

import numpy as np

import dual_history_stats as pairs

BETA = 2.0**-0.25
R = 1.0 - BETA
SCORE, PREFIX = 2e-10, 1e-9


def _validate(x, shape):
    if (
        not isinstance(x, np.ndarray)
        or np.ma.isMaskedArray(x)
        or x.dtype != np.float64
        or x.shape != shape
        or not np.isfinite(x).all()
        or (x < 0).any()
    ):
        raise ValueError("expected finite nonnegative FP64 losses on the registered panel")


def _causal(paths):
    """Recover the next conditional from child likelihoods through the preceding token."""
    anchor = paths["buffer"][0]
    weights = []
    for x, _ in paths.values():
        log_mass = np.zeros_like(x)
        log_mass[..., 1:] = np.cumsum(anchor[..., :-1] - x[..., :-1], axis=-1)
        weights.append(log_mass)
    shift = np.maximum.reduce(weights)
    for w, (_, prior) in zip(weights, paths.values(), strict=True):
        w -= shift
        w += log(prior)
    normalizer = np.logaddexp.reduce(weights)
    for w, (x, _) in zip(weights, paths.values(), strict=True):
        w -= normalizer
        w -= x
    result = -np.logaddexp.reduce(weights)
    if result.min() < -pairs.TOL:
        raise ValueError("mixture exceeds unit probability")
    return np.maximum(0.0, result)


def _prefix(actual, paths):
    """Every prefix must satisfy sum_j prior_j exp(L_actual - L_j) = 1."""
    norms, maxima, caps = [], {}, {}
    for key, (loss, prior) in paths.items():
        regret = np.cumsum(actual - loss, axis=-1)
        maxima[key], caps[key] = float(regret.max()), -log(prior)
        if maxima[key] > caps[key] + PREFIX:
            raise ValueError("prefix regret exceeds prior budget")
        norms.append(regret - caps[key])
    error = float(np.abs(np.logaddexp.reduce(norms)).max())
    if error > PREFIX:
        raise ValueError("inconsistent prefix likelihood")
    return dict(max_prefix_error=error, max_prefix_regret=maxima, prefix_regret_cap=caps)


def _audit(actual, **paths):
    error = np.abs(actual - _causal(paths))
    first, peak = float(error[..., 0].max()), float(error.max())
    if first > pairs.TOL or peak > SCORE:
        raise ValueError("incorrect blind prior or causal update")
    return dict(max_blind_error=first, max_dynamic_error=peak, **_prefix(actual, paths))


def _harm(gain):
    return np.maximum(-gain.mean(-1, keepdims=True), 0.0)


def _effects(values, original, child, strict, guarded):
    _validate(values, (36, 2, 2, 4, 3, 256))
    for arr in (original, child, strict, guarded):
        _validate(arr, (36, 2, 2, 2, 256))
    b = np.broadcast_to(values[..., 1, 2, None, :], child.shape)
    f = values[..., 2:4, 2, :]
    audit = dict(
        original=_audit(original, buffer=(b, 0.5), full=(f, 0.5)),
        strict=_audit(strict, buffer=(b, 0.5), child=(child, 0.5)),
        guarded=_audit(guarded, buffer=(b, BETA), full=(f, R / 2), child=(child, R / 2)),
        via_original_strict=_prefix(
            guarded, dict(buffer=(b, 1 - 2 * R), original=(original, R), strict=(strict, R))
        ),
    )

    def control(name, key, other):
        paths = {"buffer": (b, BETA), key: (other, R)}
        candidate = _causal(paths)
        audit[name] = _prefix(candidate, paths)
        return candidate

    full_budget = control("full_budget", "full", f)
    strict_budget = control("strict_budget", "child", child)
    audit["via_budget_split"] = _prefix(
        guarded, dict(full_budget=(full_budget, 0.5), strict_budget=(strict_budget, 0.5))
    )

    live = guarded[..., 0, :]
    gains = {
        name: b[..., 0, :] - x[..., 0, :]
        for name, x in (("recipient", guarded), ("original", original), ("strict", strict))
    }
    effects = dict(
        over_buffer=gains["recipient"],
        swap=guarded[..., 1, :] - live,
        reduced_harm=_harm(gains["original"]) - _harm(gains["recipient"]),
        over_original=original[..., 0, :] - live,
        over_strict=strict[..., 0, :] - live,
        over_full_budget=full_budget[..., 0, :] - live,
        over_strict_budget=strict_budget[..., 0, :] - live,
    )
    additive = max(
        float(np.abs(effects["over_buffer"] - gains[k] - effects["over_" + k]).max())
        for k in ("original", "strict")
    )
    if additive > SCORE:
        raise ValueError("inconsistent paired differences")
    audit["max_additive_error"] = additive
    return effects, gains, audit


def _table(effects, draws):
    table = pairs._table(effects, draws)
    for row in table.values():
        del row["reduced_harm"]["active_targets"]
    return table


def summarize(values, original, child, strict, guarded, previous=None):
    """Return intact reference minus guard and exchanged minus intact guard.

    The caller authenticates postings and identical panel order across steps. Inputs
    use the dual-history cache axes, then four arrays with pair, recipient, neural
    width, history and target axes. Harm clips each recipient's mean excess above
    buffered loss before averaging over all 72. Pass the earlier five-array tuple
    for paired later-minus-earlier changes using the same strata and draws.
    """
    if previous is not None and (not isinstance(previous, tuple) or len(previous) != 5):
        raise ValueError("expected a previous five-array tuple")
    rng = np.random.Generator(np.random.PCG64(42))
    draws = np.column_stack(
        (rng.integers(3, size=(pairs.DRAWS, 3)), 3 + rng.integers(33, size=(pairs.DRAWS, 33)))
    )
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            effects, gains, audit = _effects(values, original, child, strict, guarded)
            out = dict(
                pairs=36,
                parents=72,
                targets=18432,
                cluster_counts=dict(en=3, math=33),
                seed=42,
                draws=pairs.DRAWS,
                tolerance=pairs.TOL,
                audit=audit,
                scores=_table(effects, draws),
            )
            for name, gain in gains.items():
                out[name + "_risk"] = {
                    w: pairs._risk(gain[:, :, i]) for i, w in enumerate(pairs.NEURAL)
                }
            if previous is not None:
                before, _, out["previous_audit"] = _effects(*previous)
                out["change"] = _table({k: v - before[k] for k, v in effects.items()}, draws)
    except FloatingPointError as exc:
        raise ValueError("nonfinite history-guard calculation") from exc
    return out
