"""Locate a forecast in its accepted history after scoring. Descriptive use only."""

import math

import numpy as np

from width_trial import _bootstrap, _DRAWS, _SEED

GROUPS = ("early_only", "kept", "suffix", "unseen")
CONTRASTS = (("native", "contextual"), ("calibrated", "contextual"),
             ("context_alternative", "contextual"), ("lookup4", "calibrated"))
READERS = tuple(sorted({x for pair in CONTRASTS for x in pair}))


def require(condition, why):
    if not condition:
        raise ValueError(why)


def classify(words):
    require(isinstance(words, np.ndarray) and words.shape == (16384,) and words.dtype.kind in "iu"
            and 0 <= words.min() and words.max() < 248070, "invalid complete history")
    last = {int(v): i for i, v in enumerate(words[:16128])}
    out = np.empty(256, dtype=np.uint8)
    for i, y in enumerate(words[16128:]):
        pos = last.get(int(y), -1)
        out[i] = 3 if pos < 0 else 0 if pos < 12288 else 1 if pos < 16128 else 2
        last[int(y)] = 16128 + i
    return out


def describe(groups, loss, hit):
    require(groups.dtype == np.uint8 and groups.shape == (64, 256) and (groups < 4).all(),
            "invalid target groups")
    require(set(loss) == set(hit) == set(READERS), "incomplete frozen readers")
    for k in READERS:
        require(loss[k].shape == hit[k].shape == groups.shape and loss[k].dtype == np.float64
                and hit[k].dtype == np.bool_ and np.isfinite(loss[k]).all()
                and loss[k].min() >= -1e-5, "invalid forecasts")
    rows, loss_columns, point_columns, totals = [], [], [], []
    for left, right in CONTRASTS:
        delta = loss[left] - loss[right]
        changed = hit[right].astype(np.int8) - hit[left].astype(np.int8)
        for j, name in enumerate(GROUPS):
            selected = groups == j
            count = int(selected.sum())
            loss_columns.append((delta * selected).mean(axis=1))
            point_columns.append(100. * (changed * selected).mean(axis=1))
            rows.append(dict(left=left, right=right, group=name, targets=count,
                             documents=int(selected.any(1).sum()),
                             corrected=int((changed[selected] > 0).sum()),
                             regressed=int((changed[selected] < 0).sum()),
                             inside_loss=float(delta[selected].mean()) if count else None,
                             inside_points=100. * float(changed[selected].mean()) if count else None))
        totals.append(dict(left=left, right=right, loss=float(delta.mean()),
                           points=float(100. * changed.mean())))
    limits = {}
    for key, columns in (("loss", loss_columns), ("points", point_columns)):
        data = np.column_stack(columns)
        limits[key], effects = _bootstrap(data, len(rows))
        for row, effect in zip(rows, effects, strict=True):
            row[key] = effect
        for j, total in enumerate(totals):
            group = rows[4*j:4*j+4]
            require(sum(x["targets"] for x in group) == groups.size and
                    math.isclose(total[key], sum(x[key]["mean"] for x in group),
                                 abs_tol=1e-12, rel_tol=0.), "nonadditive partition")
    return dict(draws=_DRAWS, seed=_SEED, targets=int(groups.size), critical=limits,
                contributions=rows, totals=totals)


def grouped_screen(groups, frozen, trained):
    """Use complete document means only. GPU outputs have no token-level scores."""
    require(groups.dtype == np.uint8 and groups.shape == (64, 256) and (groups < 4).all(),
            "invalid target groups")
    for x in frozen, trained:
        require(x.shape == (64, 2) and x.dtype == np.float64 and np.isfinite(x).all()
                and x.min() >= 0 and x[:, 1].max() <= 1
                and np.all(x[:, 1] * 256 == np.rint(x[:, 1] * 256)), "invalid document forecasts")
    count = np.sum(groups == 0, axis=1)
    ranked = np.argsort(count.reshape(16, 4), axis=0, kind="stable") * 4 + np.arange(4)
    require(np.array_equal(np.sort(ranked.ravel()), np.arange(64)), "lost observations")
    delta = (frozen - trained) * [1., -100.]
    result = []
    for label, subset in (("lower", ranked[:8]), ("higher", ranked[8:])):
        slots = subset.ravel()
        result.append(dict(group=label, documents=len(slots), targets=256 * len(slots),
                           early_only=int(count[slots].sum()), loss=float(delta[slots, 0].mean()),
                           points=float(delta[slots, 1].mean())))
    for i, k in enumerate(("loss", "points")):
        require(math.isclose(sum(z[k] for z in result) / 2, delta[:, i].mean(),
                             abs_tol=1e-12, rel_tol=0.), "missing documents")
    return dict(halves=result, domains_tied_at_boundary=int(
                (count[ranked[7]] == count[ranked[8]]).sum()))
