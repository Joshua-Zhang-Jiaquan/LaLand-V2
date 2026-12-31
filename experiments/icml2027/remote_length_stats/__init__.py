"""One-index history gains on ten reciprocal pairs per language in English and Chinese.

The caller authenticates the final checkpoint, row order, child losses and
posting scans. Every gain is a reference NLL minus the candidate's NLL.
"""

import numpy as np

from dual_history_stats import TOL, _audit, _risk
from remote_effect import _intervals

NEURAL = ("neural262", "neural524")
SLOTS = {"all": slice(None), "first": slice(1), "later": slice(1, None)}


def _validate(x, shape):
    if (
        not isinstance(x, np.ndarray)
        or np.ma.isMaskedArray(x)
        or x.dtype != np.float64
        or x.shape != shape
        or not np.isfinite(x).all()
        or (x < 0).any()
    ):
        raise ValueError("expected finite nonnegative FP64 NLLs for 40 ordered recipients")


def _terms(base, buffered, full, dynamic, static):
    intact = full[:, :, 0]
    live = dynamic[:, :, 0]
    return dict(
        over_buffer=buffered - live,
        over_full=intact - live,
        over_static=static[:, :, 0] - live,
        over_base=base - live,
        swap=dynamic[:, :, 1] - live,
        full_length=buffered - intact,
        full_swap=full[:, :, 1] - intact,
    )


def _risks(gain):
    """Average candidate minus buffered NLL per recipient before computing risk."""
    return {
        width: {
            scope: _risk(gain[:, i].reshape(40, 8, 32)[:, :, slots].reshape(40, -1))
            for scope, slots in SLOTS.items()
        }
        for i, width in enumerate(NEURAL)
    }


def _scores(terms):
    # One shared matrix of pair multiplicities across widths, scopes and effects.
    cells = _intervals(
        {
            (width, key): x[:, i].reshape(40, 8, 32)
            for i, width in enumerate(NEURAL)
            for key, x in terms.items()
        }
    )
    return {
        width: {scope: {key: cells[scope][width, key] for key in terms} for scope in SLOTS}
        for width in NEURAL
    }


def _criteria(primary):
    useful = all(primary[k]["ci95"][0] > 0 for k in ("over_buffer", "swap"))
    adaptive = useful and all(primary[k]["ci95"][0] > 0 for k in ("over_full", "over_static"))
    return dict(useful=useful, adaptive=adaptive)


def summarize(base, buffered, full, dynamic, static):
    """Audit both mixtures and return paired effects, recipient risks and criteria.

    Base and buffered have shape [40, 2, 256] in neural width order 262K, 524K.
    Full posterior, dynamic and equal-blend losses insert intact then exchanged
    history before the targets. The suffix contains eight 32-token blocks.
    Audit all 256 predictions before splitting slots. Only the intact 262K
    neural base over the complete suffix determines the two criteria.
    """
    for x in (base, buffered):
        _validate(x, (40, 2, 256))
    for x in (full, dynamic, static):
        _validate(x, (40, 2, 2, 256))
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            audit = _audit(buffered[:, :, None, :], full, dynamic, static)
            terms = _terms(base, buffered, full, dynamic, static)
            scores = _scores(terms)
            return dict(
                parents=40,
                pairs=20,
                targets=10240,
                cluster_counts=dict(en=10, zh=10),
                scope_targets=dict(all=10240, first=320, later=9920),
                draws=10000,
                seed=42,
                tolerance=TOL,
                scores=scores,
                recipient_risk=_risks(terms["over_buffer"]),
                full_recipient_risk=_risks(terms["full_length"]),
                criteria=_criteria(scores["neural262"]["all"]),
                audit=audit,
            )
    except FloatingPointError as exc:
        raise ValueError("nonfinite paired history statistic") from exc
