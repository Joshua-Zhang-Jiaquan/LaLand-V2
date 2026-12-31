"""Paired F2 development contrasts for a stricter full-history cache child."""

import numpy as np

import dual_history_stats as dual


def _harm(gain):
    # Average the episode before taking the positive part. Keep every recipient.
    return np.maximum(-gain.mean(axis=-1, keepdims=True), 0.0)


def _effects(base, values, original, child, dynamic, static):
    dual._validate(base, values, original, child)
    dual._validate(base, values, dynamic, static)
    b = values[..., 1, 2, :]
    buffer = b[..., None, :]
    full = values[..., 2:4, 2, :]
    # Only the old dynamic output is supplied. Reconstruct its static control
    # for the common audit, without reporting self-agreement as a measurement.
    old_static = dual.LN2 - np.logaddexp(-buffer, -full)
    old = dual._audit(buffer, full, original, old_static)
    del old["max_static_error"]
    audit = dict(original=old, dynamic=dual._audit(buffer, child, dynamic, static))

    prior, live = original[..., 0, :], dynamic[..., 0, :]
    old_gain, gain = b - prior, b - live
    effects = dict(
        over_buffer=gain,
        over_original=prior - live,
        over_child=child[..., 0, :] - live,
        over_static=static[..., 0, :] - live,
        swap=dynamic[..., 1, :] - live,
        over_base=base - live,
        reduced_harm=_harm(old_gain) - _harm(gain),
    )
    return effects, old_gain, audit


def _table(effects, draws):
    table = dual._table(effects, draws)
    for metrics in table.values():
        # The last axis holds one mean per recipient, without token attribution.
        del metrics["reduced_harm"]["active_targets"]
    return table


def summarize(base, values, original, child, dynamic, static, previous=None):
    """Return nats per target on 36 reciprocal pairs in original F2 panel order.

    The caller authenticates postings, labels and row alignment. Both dynamic
    policies mix the same buffered posterior with a second posterior. The original
    uses full history and the new one uses child. The last four arrays are shaped
    [pair, recipient, neural width, intact or swapped, target]. Static uses child.

    Each over_* subtracts intact new dynamic loss from its reference. Swap is
    swapped minus intact new dynamic. Reduced harm averages old minus new positive
    recipient mean increases against the buffer across all 72 recipients. Supply
    the six earlier arrays as a tuple to obtain paired late-minus-early changes.
    """
    if previous is not None and (not isinstance(previous, tuple) or len(previous) != 6):
        raise ValueError("expected a previous six-array tuple")
    rng = np.random.Generator(np.random.PCG64(42))
    draws = np.column_stack(
        (rng.integers(3, size=(dual.DRAWS, 3)), 3 + rng.integers(33, size=(dual.DRAWS, 33)))
    )
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            current, old_gain, audit = _effects(base, values, original, child, dynamic, static)
            out = dict(
                pairs=36,
                parents=72,
                targets=18432,
                cluster_counts=dict(en=3, math=33),
                seed=42,
                draws=dual.DRAWS,
                tolerance=dual.TOL,
                audit=audit,
                scores=_table(current, draws),
                recipient_risk={
                    k: dual._risk(current["over_buffer"][:, :, i])
                    for i, k in enumerate(dual.NEURAL)
                },
                original_risk={k: dual._risk(old_gain[:, :, i]) for i, k in enumerate(dual.NEURAL)},
            )
            if previous is not None:
                before, _, out["previous_audit"] = _effects(*previous)
                out["change"] = _table({k: v - before[k] for k, v in current.items()}, draws)
    except FloatingPointError as exc:
        raise ValueError("nonfinite strict-history calculation") from exc
    return out
