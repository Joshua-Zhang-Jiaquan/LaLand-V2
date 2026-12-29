"""Reconstruct the ordinary packet from the frozen reader and independently recounted IDs."""

import math

import numpy as np

from prefix_counts.scalar import tilt

_V = 248070
_ARMS = ("fallback", "native", "raw", "guarded", "shuffle")
_SEEDS = {"first": 26001, "second": 26003}


def _need(ok, text):
    if not ok:
        raise ValueError(text)


def _outside(prefix, positions):
    """Recount from scratch, excluding both raw pages even if one was later masked."""
    pages = prefix.reshape(-1, 16)
    a, b = positions
    last = len(pages) - 1
    _need(0 <= a < last and -1 <= b < last and a != b, "invalid raw retrieval")
    keep = np.ones(last, dtype=bool)
    keep[a] = False
    if b >= 0:
        keep[b] = False
    history = pages[:-1][keep].astype(np.int64, copy=False).ravel()
    return np.bincount(history, minlength=_V), len(history)


def _proposals(ids, weights, fallback):
    """Add in address order in FP32, with exactly one bin per distinct valid token."""
    valid = ids >= 0
    keys, bins = np.unique(ids[valid], return_inverse=True)
    _need(len(keys) and not np.any(weights[:, ~valid]), "invalid retained support")
    pooled = np.zeros((len(keys), 4), dtype=np.float32)
    np.add.at(pooled, bins, weights[:, valid].T.astype(np.float32))
    peak = pooled.max(axis=0)
    unique = (pooled == peak).sum(axis=0) == 1
    return np.where(unique & (peak > fallback), keys[pooled.argmax(axis=0)], -1)


def _alternatives(ids, native, fallback, original, count, rng):
    """Construct all four arms before consulting a target. Fallback is the FP32 original."""
    _need(
        np.array_equal(original, _proposals(ids, native, fallback)),
        "independent FP32 baseline differs",
    )
    distinct = list(dict.fromkeys(x for x in ids.tolist() if x >= 0))
    values = [int(count[x]) for x in distinct]
    permuted = rng.permutation(values).tolist()
    results = [native]
    reverts = []
    for j, assignment in enumerate((values, permuted)):
        lookup = dict(zip(distinct, assignment, strict=True))
        counts = [lookup.get(x, 0) for x in ids.tolist()]
        adjusted = np.array([tilt(slot.tolist(), counts, -1) for slot in native])
        changed = _proposals(ids, adjusted, fallback) != original
        if j == 0:
            results.append(adjusted)
        restored = adjusted.copy()
        restored[changed] = native[changed]
        _need(
            np.array_equal(original, _proposals(ids, restored, fallback)),
            "guard failed to restore the whole proposal",
        )
        reverts.append(int(changed.sum()))
        results.append(restored)
    return np.stack(results), reverts


def _losses(ids, arms, count, n, target):
    """Five active sums and one common inactive sum. Pool all matching lanes."""
    prior = (count[target] + 1 / _V) / (n + 1)
    active = [-math.fsum(math.log(p) for p in prior[:4])]
    idle = -math.fsum(math.log(p) for p in prior[4:])
    match = ids[None, :] == target[:4, None]
    totals = [math.fsum(slot) for slot in arms[0]]
    for weights in arms:
        probabilities = []
        for j, total in enumerate(totals):
            scale = max(1.0, total)
            mass = math.fsum(weights[j, match[j]])
            probabilities.append((1 - 0.5 * total / scale) * prior[j] + 0.5 * mass / scale)
        active.append(-math.fsum(math.log(p) for p in probabilities))
    return [*active, idle]


def _rows(metadata, data, mix, reader, seed):
    """Use exactly the protected retrieval and the frozen FP32 reader, with no new fit."""
    rng = np.random.Generator(np.random.PCG64(seed))
    batch, losses = [], []
    reverts = np.zeros(2, dtype=np.int64)
    for row, source in zip(metadata, data, strict=True):
        if row["task"] != "plain":
            continue
        ids = np.asarray(source)
        _need(
            ids.shape == (16384,)
            and ids.dtype.kind in "iu"
            and 0 <= ids.min() <= ids.max() < _V
            and not row["answers"]
            and not row["annotations"],
            "wrong ordinary input",
        )
        pairs, _ = mix.language_pairs(ids)
        batch.extend(zip([ids] * 8, range(16128, 16384, 32), pairs, strict=True))
        if len(batch) < 256:
            continue
        pair = mix.collect([item for _, _, item in batch])
        kept, _ = mix.selector.apply(pair, reader.coef)
        prediction = reader.reader(kept)
        addresses = prediction.address[:, :4].double().numpy()
        fallback = prediction.fallback[:, :4].numpy()
        original = prediction.top(kept)[:, :4].numpy()
        retained = kept.tokens.flatten(1).numpy()
        _need(
            fallback.dtype == np.float32 and not prediction.address[:, 4:].count_nonzero(),
            "unexpected reader precision or active slots",
        )
        for j, (source, cut, item) in enumerate(batch):
            count, n = _outside(source[:cut], item[2])
            arms, changed = _alternatives(
                retained[j], addresses[j], fallback[j], original[j], count, rng
            )
            reverts += changed
            losses.append(_losses(retained[j], arms, count, n, source[cut : cut + 32]))
        batch.clear()
    _need(not batch and len(losses) == 24576, "incomplete ordinary packet")
    return np.asarray(losses).reshape(3072, 8, 6).sum(axis=1), reverts


def _limits(gaps, draws=10000):
    """Count multiplicities rather than gathering losses, then interpolate sorted draws."""
    rng = np.random.Generator(np.random.PCG64(25094))
    n = len(gaps)
    samples = np.empty((draws, 2))
    for start in range(0, draws, 40):
        dest = samples[start : start + 40]
        shape = (len(dest), n)
        index = rng.integers(0, n, size=shape)
        index += n * np.arange(len(dest))[:, None]
        freq = np.bincount(index.ravel(), minlength=index.size).reshape(shape)
        dest[:] = np.einsum("ij,jk->ik", freq, gaps, optimize=False) / n
    samples.sort(axis=0)
    bounds = []
    for q in (0.025, 0.975):
        x = (draws - 1) * q
        j = int(x)
        bounds.append(samples[j] + (x - j) * (samples[j + 1] - samples[j]))
    return np.array(bounds).T


def _compare(rows, reverts, report):
    def near(a, b):
        _need(type(b) in (float, int) and abs(a - b) < 5e-12, "loss or interval mismatch")

    for key, actual in zip(("guarded", "shuffle"), reverts, strict=True):
        expected = report["reverts"][key]
        _need(type(expected) is int and actual == expected, "reversion count mismatch")
    scores = report["scores"]
    for j, name in enumerate(_ARMS):
        score = scores[name]
        near(math.fsum(rows[:, j]) / (32 * len(rows)), score["active"])
        near(math.fsum(rows[:, 5]) / (224 * len(rows)), score["inactive"])
        _need(score["inactive"] == scores["fallback"]["inactive"], "inactive change")
        near(math.fsum(rows[:, j] + rows[:, 5]) / (256 * len(rows)), score["all"])
    gaps = (rows[:, 3, None] - rows[:, [1, 4]]) / 256
    for j, interval in enumerate(_limits(gaps)):
        paired = report["paired"][("native", "shuffle")[j]]
        near(math.fsum(gaps[:, j]) / len(rows), paired["change"])
        for a, b in zip(interval, paired["interval95"], strict=True):
            near(a, b)
        _need((interval[1] < 0) == (paired["interval95"][1] < 0), "interval decision changed")


def verify(root, reader, role, report):
    """Recheck one ordinary report using the caller's authenticated training inputs."""
    _need(role in _SEEDS, "wrong packet role")
    from copy_calibration import fit
    from .packets import load

    metadata, data = load(root, role, fit)
    with fit.torch.inference_mode(), fit.torch.autocast("cpu", enabled=False):
        rows, reverts = _rows(metadata, data, fit.mix, reader, _SEEDS[role])
    _compare(rows, reverts, report)
