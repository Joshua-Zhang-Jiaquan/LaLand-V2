"""All-target paired inference and separate local support and concentration diagnostics."""
from math import log

import numpy as np

from confirmation_training.binding import bind
from copy_path import analysis as parent, require
from window_gain import DRAWS, STRATA, fractions

from . import CUT, START, TARGETS, State, lookup, reference

TOL = 2e-10
CONTROLS = ("base", "fixed", "buffer", "exchange")
VIEWS = ("intact", "buffer", "exchange")
NAMES = (*CONTROLS, "backoff")
_section = bind(parent._section, NAMES=NAMES, CANDIDATE="backoff", CONTROLS=CONTROLS)
SUPPORT = ("active", "covered", "remote", "remote_hit", "crossing")
DOMAINS = STRATA[:2]


def episode(base, observed, gates, groups, cut):
    """The fixed prior is also computed on alternate views for numerical auditing."""
    adaptive, fixed = State(), State("fixed")
    scores = np.empty((2, TARGETS), dtype=np.float64)
    flags = np.zeros((3, len(SUPPORT), TARGETS), dtype=bool)
    votes = np.zeros(3, dtype=int)
    for i, (gate, rows) in enumerate(zip(gates, groups, strict=True)):
        f = adaptive.predict(gate, rows)
        u = fixed.predict(gate, rows)
        y, b = observed[i], float(base[i])
        scores[0, i], adaptive = f.observe(y, b)
        scores[1, i], fixed = u.observe(y, b)
        if not any(rows):
            require(np.all(scores[:, i] == b), "inactive score drift")
        for j, row in enumerate(rows):
            votes[j] += len(row)
            flags[j, :, i] = (bool(row), any(t == y for _, t in row),
                              any(p < cut for p, t in row),
                              any(p < cut and t == y for p, t in row),
                              any(p-j-1 < cut <= p for p, t in row))
    oracle = reference.losses(base, observed, groups)
    error = float(np.max(np.abs(scores - oracle)))
    require(error < TOL and np.max(np.cumsum(scores[0]-base)) <= log(2)+TOL,
            "marginal likelihood or prefix bound")
    return scores, flags, votes, error


def score(prefix, opening, observed, base, gates, *, cut=CUT):
    """Use the intact exact gate and B in every view, including the exchanged view."""
    require(len(opening) == cut and len(observed) == len(gates) == TARGETS
            and base.shape == (TARGETS,) and base.dtype == np.float64, "incomplete channels")
    full, buffer = lookup.verified(prefix, observed, gates, cut)
    exchange, check = lookup.verified(np.concatenate((opening, prefix[cut:])), observed, gates, cut)
    require(check == buffer, "exchange affected the buffer")
    views = (full, buffer, exchange)
    paths, flags, votes, errors = zip(*(episode(base, observed, gates, rows, cut)
                                       for rows in views), strict=True)
    scores = np.stack((base, paths[0][1], paths[1][0], paths[2][0], paths[0][0]))
    changed = np.array([[a != b for a, b in zip(full, rows, strict=True)] for rows in views[1:]])
    return scores, np.stack(flags), np.stack(votes), changed, max(errors)


def _counts(flags):
    return {k: int(x.sum()) for k, x in zip(SUPPORT, flags, strict=True)}


def _activity(x, flags, votes, changed, eligible):
    views = {}
    for j, name in enumerate(VIEWS):
        all_lengths = flags[:, j].any(axis=1)  # histories, metrics, target
        any_length = all_lengths.transpose(1, 0, 2)
        counts = _counts(any_length)
        for key, mask in zip(SUPPORT, any_length, strict=True):
            counts[key+"_histories"] = int(mask.any(axis=1).sum())
            counts[key+"_pairs"] = int(mask.reshape(-1, 2*TARGETS).any(axis=1).sum())
        counts["keys"] = [dict(**_counts(flags[:, j, k].transpose(1, 0, 2)),
                               votes=int(votes[:, j, k].sum())) for k in range(3)]
        views[name] = counts
    effects = {}
    for i, key in enumerate(CONTROLS):
        gain = x[:, i] - x[:, -1]
        wins, losses = gain > parent.EPS, gain < -parent.EPS
        require(wins.sum() + losses.sum() <= eligible, "changed predictions on closed gate")
        item = dict(wins=int(wins.sum()), losses=int(losses.sum()),
                    positive=float(np.maximum(gain, 0).mean()),
                    negative=float(np.minimum(gain, 0).mean()))
        if i >= 2:
            mask = changed[:, i-2]
            item.update(changed=int(mask.sum()), changed_gain=float(gain[mask].sum()/gain.size),
                        unchanged_gain=float(gain[~mask].sum()/gain.size))
        effects[key] = item
    return dict(eligible=eligible, views=views, effects=effects)


def _parts(panel, weights, previous):
    result = {}
    for slot, subset in (("all", slice(None)), ("first", slice(1)), ("later", slice(1, None))):
        pairs = panel[..., subset].mean(axis=(2, 4, 5))
        section = _section(pairs, weights)
        def level(x):
            return [x["mean"], *x["ci95"], *[x["by_domain"][k] for k in DOMAINS]]
        old = previous["results"][slot]["levels"]["keyed"]
        require(np.allclose(level(old), level(section["levels"]["base"]), rtol=0, atol=TOL),
                "keyed trajectory changed")
        for i, key in enumerate(CONTROLS):
            gains = np.sort((pairs[:, :, i] - pairs[:, :, -1]).ravel())
            n = min(3, int(np.sum(gains < -parent.EPS)))
            section["contrasts"][key].update(losses_removed=n, without_worst=float(gains[n:].mean()))
        result[slot] = section
    return result


def summarize(items, previous):
    require(len(items) == 40 and DOMAINS == ("english", "chinese") and DRAWS == 10000,
            "incomplete cohort")
    x, flags, votes, changes, errors = map(np.stack, zip(*items, strict=True))
    require(x.shape == (40, 5, 256) and x.dtype == np.float64 and np.isfinite(x).all()
            and x.min() >= 0 and flags.shape == (40, 3, 3, 5, 256) and changes.shape == (40, 2, 256)
            and votes.shape == (40, 3, 3) and 0 <= errors.min() <= errors.max() < TOL,
            "invalid backoff observations")
    activity = {}
    for domain, rows in (("all", slice(None)), ("english", slice(20)), ("chinese", slice(20, 40))):
        sites = len(x[rows])*TARGETS - previous["activity"][domain]["match"]
        activity[domain] = _activity(x[rows], flags[rows], votes[rows], changes[rows], sites)
    rng = np.random.Generator(np.random.PCG64(42))
    weights = [fractions(10, rng) for _ in DOMAINS]
    parts = _parts(x.reshape(2, 10, 2, 5, 8, 32), weights, previous)
    wins = [k for k in CONTROLS if parts["all"]["contrasts"][k]["band95"][0] > 0]
    regret = {}
    for i, k in enumerate(NAMES[1:], 1):
        delta = x[:, i] - x[:, 0]
        excess = np.cumsum(delta, axis=1)
        one = log(64/63) if k == "fixed" else log(32/31)
        require(delta.max() <= one + TOL and
                excess.max() <= (256*one if k == "fixed" else log(2))+TOL, "excess NLL")
        regret[k] = dict(worst_token=float(max(0., float(delta.max()))),
                         worst_prefix=max(0., float(excess.max())),
                         worst_suffix=float(excess[:, -1].max()),
                         regressions=int((excess[:, -1] > TOL).sum()))
    return dict(results=parts, activity=activity, regret=regret, max_error=float(errors.max()),
                criteria=dict(positive_lower=wins, joint=len(wins)==4),
                bootstrap=dict(seed=42, draws=DRAWS, clusters=20, per_language=10))
