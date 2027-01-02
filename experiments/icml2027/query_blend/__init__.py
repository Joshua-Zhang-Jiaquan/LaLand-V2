"""Paired fixed-weight query and transfer contrasts on 64 aligned histories."""

from .report import (CONTRASTS, MODES, PAIRS, PATHS, VIEWS, decisions,
                     render, validate)

__all__ = ["MODES", "PATHS", "VIEWS", "summarize", "render", "validate"]


def _family(metric, values):
    from width_trial import _reduce

    effects, vectors = [], []
    for i, (label, pair) in enumerate(zip(CONTRASTS, PAIRS, strict=True)):
        fixed = broken = None
        if pair is None:
            # The two interactions are contrasts of paired document gains.
            # No unique pair of forecasts determines a correction count.
            delta = vectors[1] - vectors[0 if i == 5 else 3]
        else:
            before, after = (values[key] for key in pair)
            if metric == "loss":
                delta = (before - after).mean(axis=1)
            else:
                delta = after.mean(axis=1) - before.mean(axis=1)
                fixed = int((after & ~before).sum())
                broken = int((before & ~after).sum())
        row = dict(contrast=label, wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                   losses=int((delta < 0).sum()))
        if metric == "hit":
            row.update(fixed=fixed, broken=broken)
        effects.append((row, delta))
        vectors.append(delta)
    # Interactions enter the same simultaneous family as the ten simple effects.
    family = _reduce([], effects)
    return {k: v for k, v in family.items() if k not in ("losses", "interactions")}


def summarize(loss, hit):
    """Reduce FP64 NLLs and Boolean hits keyed by (mode, path).

    Each 64 by 256 array uses identical ordered accepted targets. Documents
    alternate English, Chinese, math and QA. The caller binds the inputs and
    computes each probability blend before taking its log or greedy argmax.
    """
    import numpy as np
    from width_trial import _keys, _matrix, _means

    _keys(loss, VIEWS)
    _keys(hit, VIEWS)
    x = {key: _matrix(loss[key]) for key in VIEWS}
    h = {key: _matrix(hit[key], np.bool_) for key in VIEWS}
    levels = [dict(mode=k[0], path=k[1], loss=_means(x[k].mean(axis=1)),
                   hit=_means(h[k].mean(axis=1)), correct=int(h[k].sum())) for k in VIEWS]
    nll = _family("loss", x)
    summary = dict(levels=levels, loss=nll, hit=_family("hit", h),
                   checks=decisions(nll["effects"]))
    validate(summary)
    return summary
