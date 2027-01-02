"""Paired width and offer statistics for the fixed development panel."""

from collections.abc import Mapping

import numpy as np

from .report import render

__all__ = ["histories", "offers", "render"]
_MODELS = ("F1", "F2")
_DOMAINS = ("English", "Chinese", "math", "QA")
_PATHS = ("N4", "N16", "R4", "R16", "C4_4", "C4_16", "C16_4", "C16_16")
_EFFECTS = (("C4_4", "C4_16"), ("C16_4", "C16_16"), ("C4_16", "C16_16"),
            ("N16", "C4_16"), ("C4_16", "R16"), ("R4", "R16"))
_INTERACTIONS = (("N4", "R4"), ("N16", "R16"), ("N4", "C4_4"), ("N16", "C16_16"))
_VIEWS = tuple((m, w) for m in _MODELS for w in (4, 16))
_READERS = ("original", "counts", "expected")
_SEED = 177313
_DRAWS = 20_000


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _keys(d, keys):
    _check(isinstance(d, Mapping) and set(d) == set(keys), "wrong set of views or readers")


def _matrix(x, dtype=np.float64):
    _check(isinstance(x, np.ndarray) and x.shape == (64, 256) and x.dtype == dtype,
           "expected a 64 by 256 FP64 loss or Boolean hit array")
    x = np.asarray(x)
    if dtype == np.float64:
        _check(np.isfinite(x).all() and (x >= 0).all(), "invalid loss")
    return x


def _means(x):
    means = [float(x[i::4].mean()) for i in range(4)]
    overall = float(x.mean())
    _check(np.isclose(overall, np.mean(means), rtol=1e-13, atol=1e-14), "domain pooling mismatch")
    return dict(mean=overall, domains=dict(zip(_DOMAINS, means)))


def _bootstrap(docs, size):
    """Columns share draws. Only the first size columns enter the simultaneous band."""
    rng = np.random.Generator(np.random.PCG64(_SEED))
    boot = np.empty((_DRAWS, docs.shape[1]), np.float64)
    offsets = np.arange(4)[None, :, None]
    # Keep each temporary resampled matrix below 2 MiB.
    for start in range(0, _DRAWS, 200):
        rows = boot[start:start + 200]
        sample = 4 * rng.integers(16, size=(len(rows), 4, 16)) + offsets
        rows[:] = docs[sample].mean(axis=(1, 2))
    obs = np.array([v.mean() for v in docs.T])
    # With fixed stratum sizes even a domain-specific constant has no sampling variation.
    fixed = (docs.reshape(16, 4, -1) == docs[:4]).all(axis=(0, 1))
    boot[:, fixed] = obs[fixed]
    sd = boot.std(axis=0, ddof=1)
    fixed |= (np.ptp(boot, axis=0) == 0) | (sd == 0)
    sd[fixed] = 0.
    low, high = np.quantile(boot, [.025, .975], axis=0, method="linear")
    use = np.flatnonzero(~fixed[:size])
    critical = None
    if len(use):
        z = (boot[:, use] - obs[use]) / sd[use]
        critical = float(np.quantile(np.max(np.abs(z), axis=1), .95, method="linear"))
        _check(np.isfinite(critical), "invalid critical value")
    stats = []
    for j, vector in enumerate(docs.T):
        row = _means(vector)
        row.update(sd=float(sd[j]), pointwise=[float(low[j]), float(high[j])],
                   descriptive=bool(fixed[j]))
        if j < size:
            half = 0. if fixed[j] else critical * float(sd[j])
            row["simultaneous"] = [row["mean"] - half, row["mean"] + half]
        stats.append(row)
    return critical, stats


def _reduce(losses, effects, interactions=()):
    size = len(effects)
    items = [*effects, *interactions]
    critical, stats = _bootstrap(np.column_stack([d for _, d in items]), size)
    for row, (labels, _) in zip(stats, items):
        row.update(labels)
    return dict(documents=64, targets=64 * 256, draws=_DRAWS, seed=_SEED, critical=critical,
                losses=losses, effects=stats[:size], interactions=stats[size:])


def _positive(row):
    return not row["descriptive"] and row["simultaneous"][0] > 0


def histories(paths):
    """Reduce eight (64, 256) loss arrays per model. Domain index is row modulo four."""
    _keys(paths, _MODELS)
    losses, effects, interactions = [], [], []
    gains = {}
    for model in _MODELS:
        _keys(paths[model], _PATHS)
        x = {k: _matrix(paths[model][k]) for k in _PATHS}
        for path in _PATHS:
            losses.append(dict(model=model, path=path, **_means(x[path].mean(axis=1))))
        for a, b in _EFFECTS:
            effects.append((dict(model=model, left=a, right=b), (x[a] - x[b]).mean(axis=1)))
        for native, path in _INTERACTIONS:
            gains[model, path] = (x[native] - x[path]).mean(axis=1)
    for native, path in _INTERACTIONS:
        interactions.append((dict(native=native, path=path), gains["F2", path] - gains["F1", path]))
    out = _reduce(losses, effects, interactions)
    e = out["effects"]
    out["checks"] = dict(
        F1_longer_lookup=_positive(e[0]) and _positive(e[1]),
        F2_longer_lookup=_positive(e[6]) and _positive(e[7]),
        F2_useful_cost=_positive(e[9]) and not e[8]["descriptive"] and e[8]["simultaneous"][1] < .01,
    )
    return out


def _count(d, key, maximum=256):
    x = d.get(key) if isinstance(d, Mapping) else None
    _check(isinstance(x, (int, np.integer)) and not isinstance(x, bool) and 0 <= x <= maximum,
           f"invalid {key} count")
    return int(x)


def _counts(loss, hit, rows, reference):
    _check(len(rows) == len(reference) == 64, "expected per-document counts")
    scalar = ("exact", "short", "empty", "multi", "with_history", "eligible", "native_accesses")
    per_reader = ("changed", "loss_changed", "top_changed", "ambiguous")
    sums = dict.fromkeys((*scalar, "max_offers"), 0)
    sums.update({k: dict.fromkeys(_READERS, 0) for k in per_reader})
    for i, (row, ref) in enumerate(zip(rows, reference)):
        c = {k: _count(row, k, 256 * 12 if k == "native_accesses" else 256) for k in scalar}
        for k in ("exact", "short", "empty"):
            _check(c[k] == _count(ref, k), "reference lookup mismatch")
        m = _count(row, "max_offers", 12)
        _check(c["exact"] + c["short"] + c["empty"] == 256
               and max(c["eligible"], c["with_history"]) <= c["multi"] <= 256 - c["empty"]
               and 2 * c["multi"] <= c["native_accesses"] <= 4 * c["exact"] + 12 * c["short"]
               and m <= c["native_accesses"] <= m * (256 - c["empty"])
               and (m > 1) == (c["multi"] > 0), "inconsistent offer counts")
        for k in scalar:
            sums[k] += c[k]
        sums["max_offers"] = max(sums["max_offers"], m)
        for k in per_reader:
            _keys(row.get(k), _READERS)
        for key in _READERS:
            r = {k: _count(row[k], key) for k in per_reader}
            if key == "original":
                _check(r["ambiguous"] == _count(ref, "ambiguous") and r["changed"] == 0,
                       "reference ambiguity or change mismatch")
            _check(r["loss_changed"] == np.count_nonzero(loss[key][i] != loss["original"][i])
                   and r["loss_changed"] <= min(c["eligible"], r["changed"])
                   and np.count_nonzero(hit[key][i] != hit["original"][i]) <= r["top_changed"]
                   and r["top_changed"] <= r["changed"] <= c["with_history"], "change mismatch")
            for k in per_reader:
                sums[k][key] += r[k]
    return sums


def offers(views, reference):
    """Reduce stacked offer_trace and context_copy results, with 64 separate count records."""
    _keys(views, _VIEWS)
    _keys(reference, _VIEWS)
    losses, effects, counts = [], [], []
    for model, width in _VIEWS:
        raw, flags, rows = views[model, width]
        base, correct, ref = reference[model, width]
        _keys(raw, _READERS)
        _keys(flags, _READERS)
        loss = {k: _matrix(raw[k]) for k in _READERS}
        hit = {k: _matrix(flags[k], np.bool_) for k in _READERS}
        _check(np.array_equal(loss["original"], _matrix(base))
               and np.array_equal(hit["original"], _matrix(correct, np.bool_)), "reference mismatch")
        total = _counts(loss, hit, rows, ref)
        counts.append(dict(model=model, width=width, **total))
        for k in _READERS:
            losses.append(dict(model=model, width=width, reader=k, **_means(loss[k].mean(axis=1)),
                               hit_rate=float(hit[k].mean())))
        for k in ("original", "counts"):
            up = int(np.count_nonzero(hit["expected"] & ~hit[k]))
            down = int(np.count_nonzero(hit[k] & ~hit["expected"]))
            labels = dict(model=model, width=width, left=k, right="expected",
                          hit_pp=100 * (up - down) / hit[k].size, corrections=up, regressions=down)
            effects.append((labels, (loss[k] - loss["expected"]).mean(axis=1)))
    out = _reduce(losses, effects)
    out["counts"] = counts
    target = out["effects"][-2:]
    support = all(_positive(e) for e in target)
    out["checks"] = dict(F2_16K_offer_support=support,
                         F2_16K_practical=support and all(e["mean"] >= .001 for e in target))
    return out
