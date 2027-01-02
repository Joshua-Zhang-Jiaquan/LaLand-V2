"""NumPy-only reduction. No model, file, data-store or scheduling interface."""

from math import log

import numpy as np

from .check import (DRAWS, EPS, MODES, PAIRS, PRIMARY, SEED, TARGETS, TERMS, TOL,
                    TOTAL, VERSION, metadata_check, require, verify)


def _stack(pairs):
    require(type(pairs) is list and len(pairs) == PAIRS, "need exactly twenty pairs")
    names = (*MODES, "length", "hits")
    values = {k: [] for k in names}
    for i, pair in enumerate(pairs):
        require(type(pair) is tuple and len(pair) == 3 and type(pair[0]) is str
                and pair[0] == ("zh" if i == 0 else "math"), "changed pair schedule")
        for side in pair[1:]:
            require(type(side) is dict and side.keys() == set(names), "missing or extra vectors")
            for k in names:
                x = side[k]
                require(type(x) is np.ndarray and x.dtype == np.float64
                        and x.shape == (TARGETS,) and np.isfinite(x).all() and (x >= 0).all(),
                        "invalid float64 vector")
                if k not in MODES:
                    require((x <= 4).all() and np.equal(x, np.floor(x)).all(),
                            "length and vote counts must be integers from zero to four")
                values[k].append(x)
    return {k: np.stack(v).reshape(PAIRS, 2, TARGETS) for k, v in values.items()}


def _audit(x):
    off = x["length"] == 0
    require(not x["hits"][off].any(), "vote on a missing opening")
    unchanged = {}
    for k in ("remote", "fixed"):
        error = np.abs(x[k][off] - x["recent"][off]).max(initial=0.)
        require(error <= TOL, "inactive opening changed the prediction")
        unchanged[k] = float(error)
    worst = {}
    for k in ("remote", "swapped"):
        # Restart after every recipient. Include zero excess at the empty prefix.
        prefix = np.cumsum(x[k] - x["recent"], axis=-1)
        require(prefix.max() <= log(2.) + TOL, "prefix excess above log(2)")
        worst[k] = float(prefix.max(initial=0.))
    return dict(max_prefix_excess=worst, inactive_max_abs=unchanged)


def _effects(delta):
    pairs = {k: d.mean(axis=(1, 2)) for k, d in delta.items()}
    primary = np.column_stack([pairs[k] for k in PRIMARY])
    rng = np.random.Generator(np.random.PCG64(SEED))
    sample = rng.integers(PAIRS, size=(DRAWS, PAIRS))
    draws = primary[sample].mean(axis=1)
    means = {k: float(v.mean()) for k, v in pairs.items()}
    errors = np.abs(draws - [means[k] for k in PRIMARY]).max(axis=1)
    errors.sort()
    radius = float(np.quantile(errors, .95, method="linear"))
    j = int(.95 * (DRAWS - 1))
    stats = {}
    for key, values in pairs.items():
        pos = int((values > EPS).sum())
        neg = int((values < -EPS).sum())
        drop = min(3, pos)
        m = means[key]
        stats[key] = dict(mean=m, positive=pos, negative=neg, tied=PAIRS-pos-neg,
                          median=float(np.median(values)), excluded=drop,
                          trimmed=float(np.sort(values)[:PAIRS-drop].mean()) if drop else m,
                          band95=[m-radius, m+radius] if key in PRIMARY else None)
    band = dict(generator="PCG64", seed=SEED, draws=DRAWS, stratified=False,
                quantile=.95, method="linear", bracket=errors[j:j+2].tolist(),
                radius=radius, passed=all(stats[k]["band95"][0] > 0 for k in PRIMARY))
    return stats, band


def _means(values, group=slice(None)):
    return {k: float(arr[group].mean()) for k, arr in values.items()}


def _coverage(x, delta):
    length, hits = x["length"], x["hits"]

    def section(mask):
        n = int(mask.sum())
        sums = {k: float(v[mask].sum()) for k, v in delta.items()}
        return dict(targets=n, fraction=n/TOTAL, direct=int((hits[mask] > 0).sum()),
                    target_votes=int(hits[mask].sum()),
                    conditional={k: v/n for k, v in sums.items()} if n else None,
                    contribution={k: v/TOTAL for k, v in sums.items()})

    return dict(by_length={str(j): section(length == j) for j in range(5)},
                support=dict(active=section(length > 0), direct=section(hits > 0),
                             missed=section((length > 0) & (hits == 0)),
                             no_direct=section(hits == 0)))


def aggregate(domain_pairs, metadata):
    metadata_check(metadata)
    x = _stack(domain_pairs)
    try:
        with np.errstate(over="raise", invalid="raise"):
            bounds = _audit(x)
            nll = {k: x[k] for k in MODES}
            delta = {k: x[a] - x[b] for k, (a, b) in TERMS.items()}
            effects, band = _effects(delta)
            domains = {}
            for name, group, n in (("zh", slice(1), 1), ("math", slice(1, None), 19)):
                domains[name] = dict(pairs=n, targets=n*2*TARGETS, means=_means(nll, group),
                                     differences=_means(delta, group))
            result = dict(version=VERSION, metadata=metadata.copy(), pairs=PAIRS,
                          parents=2*PAIRS, targets=TOTAL, means=_means(nll), domains=domains,
                          effects=effects, simultaneous=band, bounds=bounds,
                          coverage=_coverage(x, delta))
    except FloatingPointError as err:
        raise ValueError("nonfinite intermediate in distant comparison") from err
    return verify(result)
