"""Paired document statistics for the fixed 64-document contextual-reader comparison."""

from collections.abc import Mapping
from hashlib import sha256
import json

import numpy as np

CHOICE = "contextual"
ORIGINAL = ("native", "edit", "complete", "shared", "cache", "context_alternative")
CONTROLS = (*ORIGINAL, "calibrated")
READERS = (*CONTROLS, CHOICE)
DOMAINS = ("english", "chinese", "math", "qa")
ARCHIVE = "447430f49da93e6ee2c89a51e8e0ffaf3ef6b0166e81335f913ad5c580748be3"
SHAPE = (64, 256)
SIGN_DRAWS, BOOT_DRAWS, BLOCK = 100_000, 20_000, 500


def _levels(loss, hit):
    if not all(isinstance(m, Mapping) and set(m) == set(READERS) for m in (loss, hit)):
        raise ValueError("expected exactly the eight frozen readers")
    costs, accuracy, successes = {}, {}, {}
    for k in READERS:
        x, ok = np.asarray(loss[k]), np.asarray(hit[k])
        if (x.shape != SHAPE or ok.shape != SHAPE or x.dtype != np.float64
                or ok.dtype != np.bool_ or not np.isfinite(x).all() or x.min() < -1.e-5
                or np.ma.isMaskedArray(loss[k]) or np.ma.isMaskedArray(hit[k])):
            raise ValueError("invalid document or target arrays")
        costs[k] = x.mean(axis=1, dtype=np.float64)
        accuracy[k] = ok.mean(axis=1)
        successes[k] = ok
    return costs, accuracy, successes


def _changes(hits):
    current = hits[CHOICE]
    result = {}
    for k, ok in hits.items():
        correct = int(ok.sum())
        added = int((current & ~ok).sum())
        lost = int((~current & ok).sum())
        if correct + added - lost != int(current.sum()):
            raise ArithmeticError("inconsistent paired target counts")
        result[k] = dict(correct=correct, added=added, lost=lost)
    return result


def _compare(contrasts):
    """Use the same sign matrices and stratified bootstrap indices for every row."""
    n = SHAPE[0]
    rng = np.random.default_rng(624179)
    threshold = np.abs(contrasts.sum(1)) - 1.e-12
    exceed = np.zeros(len(contrasts), dtype=np.int64)
    for _ in range(SIGN_DRAWS // BLOCK):
        signs = 2 * rng.integers(2, size=(BLOCK, n), dtype=np.int8) - 1
        for j, row in enumerate(contrasts):
            exceed[j] += np.count_nonzero(np.abs(signs @ row) >= threshold[j])

    rng = np.random.default_rng(177313)
    samples = np.zeros((len(contrasts), BOOT_DRAWS), dtype=np.float64)
    groups = np.arange(n) % len(DOMAINS)
    for i in range(len(DOMAINS)):
        strata = contrasts[:, groups == i]
        for start in range(0, BOOT_DRAWS, BLOCK):
            take = rng.choice(strata.shape[1], size=(BLOCK, strata.shape[1]))
            for j, row in enumerate(strata):
                samples[j, start:start + BLOCK] += row[take].sum(axis=1)

    result = []
    for row, count, sums in zip(contrasts, exceed, samples, strict=True):
        wins = int(np.count_nonzero(row > 1.e-10))
        losses = int(np.count_nonzero(row < -1.e-10))
        result.append(dict(
            mean=float(row.mean()), wins=wins, losses=losses, ties=n - wins - losses,
            p=(int(count) + 1) / (SIGN_DRAWS + 1),
            ci95=np.quantile(sums / n, [.025, .975]).tolist(),
            domains=[float(row[groups == i].mean()) for i in range(len(DOMAINS))],
        ))
    return result


def _family(rows, refs, *, loss):
    ordered = sorted(refs, key=lambda k: rows[k]["p"])
    bound = 0.
    results = {}
    for i, k in enumerate(ordered):
        bound = max(bound, min(1., (len(ordered) - i) * rows[k]["p"]))
        r = dict(rows[k], holm=bound)
        if loss:
            r["passes"] = r["mean"] >= .01 and r["ci95"][0] > 0 and bound < .05
        results[k] = r
    return {k: results[k] for k in refs}


def _points(effect):
    return dict(mean=100 * effect["mean"], ci95=[100 * v for v in effect["ci95"]],
                domains=[100 * v for v in effect["domains"]])


def _canonical(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))


def verify_archive(summary, archive):
    """Match the seven previous readers and both six-test families exactly."""
    if isinstance(archive, bytes):
        if sha256(archive).hexdigest() != ARCHIVE:
            raise ValueError("different transfer archive")
        archive = json.loads(archive)
    if not isinstance(archive, Mapping):
        raise ValueError("expected archive bytes or a verified mapping")
    expected = summary["reproduction"]
    for k, value in expected.items():
        old = archive.get(k)
        if k in ("nll", "accuracy", "change") and isinstance(old, Mapping):
            old = {name: old.get(name) for name in value}
        if _canonical(old) != _canonical(value):
            raise ValueError(f"transfer reproduction mismatch in {k}")
    return True


def summarize(loss, hit, *, archive=None):
    """Aggregate paired traces without returning document or token predictions."""
    costs, accuracy, correct = _levels(loss, hit)
    contrasts = np.stack([costs[k] - costs[CHOICE] for k in CONTROLS]
                         + [accuracy[CHOICE] - accuracy[k] for k in CONTROLS])
    if not np.isfinite(contrasts).all():
        raise ValueError("nonfinite document means")
    effects = _compare(contrasts)
    losses = dict(zip(CONTROLS, effects[:len(CONTROLS)], strict=True))
    hits = dict(zip(CONTROLS, effects[len(CONTROLS):], strict=True))
    changes = _changes(correct)

    def report(refs):
        keys = (*refs, CHOICE)
        return dict(
            choice=CHOICE, documents=SHAPE[0], positions=SHAPE[0] * SHAPE[1],
            domain_counts=[SHAPE[0] // len(DOMAINS)] * len(DOMAINS), primary=list(refs),
            nll={k: float(costs[k].mean()) for k in keys},
            accuracy={k: float(accuracy[k].mean()) for k in keys},
            change={k: changes[k] for k in keys},
            comparison=_family(losses, refs, loss=True),
            accuracy_differences=_family(hits, refs, loss=False),
        )

    result = report(CONTROLS)
    result["reproduction"] = report(ORIGINAL)
    if archive is not None:
        verify_archive(result, archive)
    result["accuracy_points"] = {k: _points(v) for k, v in hits.items()}
    result["domain_changes"] = {
        name: _changes({k: x[i::len(DOMAINS)] for k, x in correct.items()})
        for i, name in enumerate(DOMAINS)
    }
    return result
