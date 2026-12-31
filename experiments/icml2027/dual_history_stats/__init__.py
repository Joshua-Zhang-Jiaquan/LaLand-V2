"""Audit two history-length mixtures and summarize paired, seed-conditional gains."""

import numpy as np

NEURAL = ("neural65", "neural131")
DRAWS = 10000
TOL = 1e-12
LN2 = float(np.log(2.0))


def _validate(base, values, dynamic, static):
    for x, shape in (
        (base, (36, 2, 2, 256)),
        (values, (36, 2, 2, 4, 3, 256)),
        (dynamic, (36, 2, 2, 2, 256)),
        (static, (36, 2, 2, 2, 256)),
    ):
        if (
            not isinstance(x, np.ndarray)
            or np.ma.isMaskedArray(x)
            or x.dtype != np.float64
            or x.shape != shape
            or not np.isfinite(x).all()
            or (x < 0).any()
        ):
            raise ValueError("expected finite nonnegative FP64 losses on the registered panel")


def _audit(b, f, dynamic, static):
    """Use log likelihoods of completed prefixes to reconstruct both conditional losses."""
    odds = np.cumsum(b - f, axis=-1)
    prior = np.zeros_like(odds)
    prior[..., 1:] = odds[..., :-1]
    log_b = -np.logaddexp(0.0, prior)
    log_f = -np.logaddexp(0.0, -prior)
    expected = -np.logaddexp(log_b - b, log_f - f)
    fixed = LN2 - np.logaddexp(-b, -f)
    blind = max(float(np.max(np.abs(x[..., 0] - fixed[..., 0]))) for x in (dynamic, static))
    causal = float(np.max(np.abs(expected - dynamic)))
    equal = float(np.max(np.abs(fixed - static)))
    if blind > TOL or max(causal, equal) > 2e-10:
        raise ValueError("blind, causal or static history weights disagree")

    # The prefix probability is the average of the two sequence probabilities.
    # Center on the stronger expert to avoid subtracting
    # two large cumulative losses or exponentiating unbounded log odds.
    regret = np.maximum(np.cumsum(dynamic - b, axis=-1), np.cumsum(dynamic - f, axis=-1))
    exact = LN2 - np.logaddexp(0.0, -np.abs(odds))
    discrepancy = float(np.max(np.abs(regret - exact)))
    if discrepancy > 1e-9 or regret.max() > LN2 + 1e-9:
        raise ValueError("prefix likelihood or one-bit regret bound violated")
    return dict(
        max_blind_error=blind,
        max_dynamic_error=causal,
        max_static_error=equal,
        max_prefix_error=discrepancy,
        max_prefix_regret=float(regret.max()),
        prefix_regret_cap=LN2,
    )


def _effects(base, values, dynamic, static):
    _validate(base, values, dynamic, static)
    buffered = values[..., 1, 2, :]
    histories = values[..., 2:4, 2, :]
    audit = _audit(buffered[..., None, :], histories, dynamic, static)
    full = histories[..., 0, :]
    live = dynamic[..., 0, :]
    return (
        dict(
            over_buffer=buffered - live,
            over_full=full - live,
            over_static=static[..., 0, :] - live,
            swap=dynamic[..., 1, :] - live,
            over_base=base - live,
            full_length=buffered - full,
            full_swap=histories[..., 1, :] - full,
            full_over_base=base - full,
        ),
        audit,
    )


def _cell(x, draws):
    """Pool directions before resampling so each reciprocal pair carries one vote."""
    pairs = x.mean(axis=(1, 2))
    sampled = pairs[draws].mean(axis=1)
    omit = (pairs.sum() - pairs) / 35
    active = np.abs(x) > TOL
    return dict(
        mean=float(pairs.mean()),
        ci95=np.percentile(sampled, [2.5, 97.5]).tolist(),
        by_domain=dict(en=float(pairs[:3].mean()), math=float(pairs[3:].mean())),
        positives=int((pairs > TOL).sum()),
        negatives=int((pairs < -TOL).sum()),
        ties=int((np.abs(pairs) <= TOL).sum()),
        omit_pair=[float(omit.min()), float(omit.max())],
        active_pairs=int(active.any((1, 2)).sum()),
        active_recipients=int(active.any(2).sum()),
        active_targets=int(active.sum()),
    )


def _table(effects, draws):
    return {
        width: {name: _cell(delta[:, :, i], draws) for name, delta in effects.items()}
        for i, width in enumerate(NEURAL)
    }


def _risk(gain):
    """Candidate minus buffered mean NLL per recipient. Both means include all 72."""
    increase = -gain.mean(axis=-1)
    positive = np.maximum(increase, 0.0)
    return dict(
        recipients=increase.size,
        regressions=int((increase > TOL).sum()),
        max_increase=float(increase.max()),
        mean_increase=float(increase.mean()),
        max_positive_increase=float(positive.max()),
        mean_positive_increase=float(positive.mean()),
    )


def summarize(base, values, dynamic, static, previous=None):
    """Summarize nats saved per target for two fixed neural widths.

    The caller authenticates pair order, cache outputs and labels. Use 36 pairs
    (3 English, 33 math), two directions, neural 65K then 131K, and 256 targets.
    Before targets, values inserts the four cache histories and three policies of
    cache_131_stats. Dynamic and static insert intact then exchanged full history.
    Positive swap means higher loss after exchange. Each over_* gain subtracts
    intact dynamic loss from the indicated reference. The full_* controls use
    intact full loss and full_length uses the buffer as reference. An earlier tuple
    adds later-minus-earlier paired changes with identical bootstrap draws.
    """
    if previous is not None and (not isinstance(previous, tuple) or len(previous) != 4):
        raise ValueError("expected previous (base, values, dynamic, static)")
    rng = np.random.Generator(np.random.PCG64(42))
    draws = np.column_stack(
        (rng.integers(3, size=(DRAWS, 3)), 3 + rng.integers(33, size=(DRAWS, 33)))
    )
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            current, audit = _effects(base, values, dynamic, static)
            out = dict(
                pairs=36,
                parents=72,
                targets=18432,
                cluster_counts=dict(en=3, math=33),
                seed=42,
                draws=DRAWS,
                tolerance=TOL,
                audit=audit,
                scores=_table(current, draws),
                full_recipient_risk={
                    k: _risk(current["full_length"][:, :, i]) for i, k in enumerate(NEURAL)
                },
                recipient_risk={
                    k: _risk(current["over_buffer"][:, :, i]) for i, k in enumerate(NEURAL)
                },
            )
            if previous is not None:
                before, out["previous_audit"] = _effects(*previous)
                change = {name: x - before[name] for name, x in current.items()}
                out["change"] = _table(change, draws)
    except FloatingPointError as exc:
        raise ValueError("nonfinite dual-history calculation") from exc
    return out
