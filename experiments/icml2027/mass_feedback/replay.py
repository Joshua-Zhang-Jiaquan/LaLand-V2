"""Predeclared odds replay on two 64-document development readers.

Accept already verified group forecasts and score the same observed sequence
under each intervention. Each state is local to one reader and one document.
No raw IDs, forecasts, outcomes or per-document scores enter the report.
"""

from math import log

import numpy as np

from history_strata import GROUPS
from width_trial import _bootstrap, _means, _positive, _DRAWS, _SEED

from .groups import Forecast, Observation, require
from .state import POLICIES, State

READERS = ("contextual", "context_alternative")
PAIRS = (("original", "static"), ("original", "listed"), ("original", "novel"),
         ("original", "tree"), ("static", "tree"))
LIMITS = dict(original=0., listed=log(2.), novel=log(2.), tree=log(4.))


def document(forecast, observation, policy):
    """Return scores and the predicted novelty probability for a single history."""
    state = State(policy)
    length = len(forecast.mass)
    nll = np.empty(length)
    between = np.empty(length)
    hits = np.empty(length, bool)
    novelty = np.empty(length)
    for i in range(length):
        # Only probabilities and the original tie order are visible to predict.
        m = forecast.mass[i]
        new, _, winner = state.predict(m, forecast.peak[i], forecast.priority[i])
        require(abs(new.sum() - 1.) < 1.e-12 and np.array_equal(m > 0, new > 0),
                "mass or support changed")
        novelty[i] = new[2]
        g = int(observation.group[i])
        state.observe(g)
        nll[i] = observation.loss[i] + (log(m[g]) - log(new[g]))
        between[i] = -log(new[g])
        hits[i] = observation.correct[i, winner]
        if policy == "original":
            require(winner == observation.original[i] and nll[i] == observation.loss[i],
                    "original probability or winner changed")
    require(np.isfinite(nll).all() and np.all(nll >= between - 1.e-8),
            "invalid conditional loss")
    if policy in LIMITS:
        require((nll - observation.loss).cumsum().max() <= LIMITS[policy] + 1.e-9,
                "prefix mixture bound")
    return nll, hits, between, novelty


def cases(matrices):
    """Validate the document axis, label coverage and event assignment."""
    require(set(matrices) == set(READERS), "reader set")
    for reader in READERS:
        f, a = matrices[reader]
        for part in (*f, a.correct):
            require(part.shape == (64, 256, 3), "wrong group shape")
        require(a.correct.dtype == bool and a.group.dtype.kind in "iu"
                and a.original.dtype.kind in "iu" and a.loss.dtype == np.float64,
                "invalid outcome types")
        for part in (a.group, a.loss, a.original):
            require(part.shape == (64, 256), "wrong observation shape")
        require(np.all(a.group < 3) and np.all(a.group >= 0)
                and np.all((a.original >= 0) & (a.original < 3))
                and not np.any(a.correct & (np.arange(3) != a.group[:, :, None])),
                "invalid answer group")
        for d in range(64):
            yield reader, Forecast(*(x[d] for x in f)), Observation(*(x[d] for x in a))


def _score(matrices):
    scored = {k: {p: [] for p in POLICIES} for k in READERS}
    for reader, f, a in cases(matrices):
        for p in POLICIES:
            scored[reader][p].append(document(f, a, p))
    return {r: {p: tuple(map(np.stack, zip(*values, strict=True)))
                for p, values in arm.items()} for r, arm in scored.items()}


def _levels(paths, history):
    out = []
    unseen = history == 3
    for reader in READERS:
        original = paths[reader]["original"][0]
        base_between = paths[reader]["original"][2]
        for policy in POLICIES:
            nll, hit, between, novelty = paths[reader][policy]
            require(np.allclose(nll - between, original - base_between, rtol=0., atol=1.e-12),
                    "changed within-group loss")
            excess = (nll - original).cumsum(1)
            out.append(dict(
                reader=reader, policy=policy, state_bytes=State(policy).state_bytes,
                loss=_means(nll.mean(1)), points=_means(100.*hit.mean(1)),
                between=_means(between.mean(1)), conditional=_means((nll - between).mean(1)),
                novelty=_means(novelty.mean(1)), unseen_loss=float(nll[unseen].mean()) if unseen.any() else None,
                max_prefix_excess=float(excess.max()), max_document_excess=float(excess[:, -1].max()),
                upper_bound=LIMITS.get(policy)))
    return out


def summarize(matrices, history):
    require(history.shape == (64, 256) and history.dtype.kind in "iu"
            and np.all((history >= 0) & (history < 4)), "history partition")
    paths = _score(matrices)
    rows, loss, points = [], [], []
    for reader in READERS:
        observed = matrices[reader][1]
        require(np.array_equal(observed.group == 2, history == 3), "novelty disagreement")
        for left, right in PAIRS:
            l, x, *_ = paths[reader][left]
            r, y, *_ = paths[reader][right]
            diff = l - r
            wins, losses = y & ~x, x & ~y
            loss.append(diff.mean(1))
            points.append(100. * (y.astype(np.int8) - x.astype(np.int8)).mean(1))
            bins = {}
            for j, name in enumerate(GROUPS):
                mask = history == j
                bins[name] = dict(count=int(mask.sum()), corrected=int(wins[mask].sum()),
                                  regressed=int(losses[mask].sum()),
                                  contribution=float(diff[mask].sum() / history.size),
                                  inside=float(diff[mask].mean()) if mask.any() else None)
            require(abs(diff.mean() - sum(b["contribution"] for b in bins.values())) < 1.e-12,
                    "nonadditive loss")
            rows.append(dict(reader=reader, left=left, right=right,
                             corrected=int(wins.sum()), regressed=int(losses.sum()), history=bins))
    critical = {}
    for k, data in (("loss", loss), ("points", points)):
        critical[k], effects = _bootstrap(np.column_stack(data), len(rows))
        for row, effect in zip(rows, effects, strict=True):
            row[k] = effect
    verdicts = {}
    for reader in READERS:
        main, control = [row["loss"] for row in rows if row["reader"] == reader and row["right"] == "tree"]
        verdicts[reader] = dict(useful_tree=_positive(main) and main["mean"] >= .002,
                                adaptation=_positive(control))
    return dict(documents=64, targets=history.size, draws=_DRAWS, seed=_SEED,
                observed_novelty=_means((history == 3).mean(1)), critical=critical, effects=rows,
                levels=_levels(paths, history), verdicts=verdicts)
