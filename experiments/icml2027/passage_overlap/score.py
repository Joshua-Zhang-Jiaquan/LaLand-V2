"""Score only after committing the query, the four histograms and all posterior weights."""

from collections import Counter
from math import exp, fsum, log, log1p
from types import MappingProxyType

import numpy as np

from passage_read.reference import Reference
from passage_trust.evidence import verify
from passage_trust.index import Index
from short_report_262 import require

from . import BASES, EDIT, MIXES, PATHS

RATES = (0., 1/128, 1/32, 1/8)


def _distribution(ids):
    n = ids.size
    return MappingProxyType({w: count / n for w, count in Counter(ids.tolist()).items()})


def _selected(index, reference, opening, query, rotated):
    item = index.read(query, rotated=rotated)
    blocks, weights, _ = reference.read(query, rotated=rotated)
    require(item.blocks == blocks and item.scores == weights, "changed addresses")
    # Sorting all selected tokens counts every duplicate independently.
    halves = opening.reshape(48, 256)[[(b + 24 * rotated) % 48 for b in blocks], 128:]
    words, counts = np.unique(halves, return_counts=True)
    pairs = tuple((int(w), int(n) / halves.size) for w, n in zip(words, counts, strict=True))
    require(item.atoms == pairs, "changed value mass")
    return item


def _allow(logs):
    num = fsum((1. - r) * exp(z) for z, r in zip(logs[1:], RATES[1:], strict=True))
    return exp(logs[0]) <= num


def _rate(logs):
    w = tuple(map(exp, logs))
    return fsum(r * a for r, a in zip(RATES, w, strict=True)) / fsum(w)


def _conditional(nll, mass, rate):
    if not rate:
        return nll
    if not mass:
        return nll - log1p(-rate)
    a, b = log1p(-rate) - nll, log(mass) + log(rate)
    return max(0., -(max(a, b) + log1p(exp(-abs(a-b)))))


def _update(w, loss, mass):
    terms = ([v - _conditional(loss, mass, r) for v, r in zip(w, RATES, strict=True)]
             if mass else [v + log1p(-r) for v, r in zip(w, RATES, strict=True)])
    best = max(terms)
    return tuple(v - best for v in terms)


def _anchors(losses):
    require(set(losses) == set(BASES), "changed anchor")
    for row in losses.values():
        require(type(row) is np.ndarray and row.dtype == np.float64 and row.shape == (256,)
                and np.isfinite(row).all() and (row >= 0).all(), "invalid teacher-forced losses")


def _run(x, losses, *, witness=False, through=255):
    require(type(x) is np.ndarray and x.shape == (16384,) and x.dtype == np.uint32
            and x.max() < 248070, "wrong IDs")
    require(type(through) is int and 0 <= through < 256, "invalid last position")
    _anchors(losses)
    opening = x[:12288].copy()
    index, ref = Index(opening), Reference(opening)
    fixed = {"pool": _distribution(opening.reshape(48, 256)[:, 128:].ravel()),
             "bag": _distribution(opening)}
    for name, h in fixed.items():
        obs = opening if name == "bag" else opening.reshape(48, 256)[:, 128:].ravel()
        ids, counts = np.unique(obs, return_counts=True)
        require(len(h) == len(ids) and all(h[int(w)] == int(c) / len(obs)
                for w, c in zip(ids, counts, strict=True)), "changed counts")
    arms = [(a, k) for a in BASES for k in MIXES]
    logs = {key: (0.,) * 4 for key in arms}
    checks = {key: [] for key in arms}
    costs = {a: {"base": losses[a].copy(), **{k: np.empty(through + 1) for k in MIXES}}
             for a in BASES}
    record = []
    work = dict(reads=0, votes=0, blocks=0, changed=0, occupied=0, atoms=0,
                pool=len(fixed["pool"]), bag=len(fixed["bag"]),
                stops={a: dict(reads=0, blocks=0) for a in BASES})
    accepted = np.empty(400, np.uint32)
    accepted[:144] = x[16128-144:16128]
    for i in range(through+1):
        enabled = {key: key[1] != "stop" or _allow(w) for key, w in logs.items()}
        query = accepted[i:i+128].copy()
        require(np.array_equal(query, x[16128+i-144:16128+i-16]), "wrong query age")
        item = _selected(index, ref, opening, query, False)
        rotated = _selected(index, ref, opening, query, True)
        require(item.blocks == rotated.blocks and item.scores == rotated.scores,
                "rotation changed selection")
        work["reads"] += 1
        work["votes"] += item.votes
        work["blocks"] += len(item.blocks)
        work["changed"] += int(item.atoms != rotated.atoms)
        work["occupied"] += int(bool(item.atoms))
        work["atoms"] += len(item.atoms)
        chosen = MappingProxyType(dict(item.atoms))
        distributions = dict(fixed, select=chosen, stop=chosen,
                             rotate=MappingProxyType(dict(rotated.atoms)))
        prepared = {}
        for key in arms:
            a, k = key
            h = distributions[k] if enabled[key] else None
            prepared[key] = h, _rate(logs[key]) if h else 0.
            if k == "stop" and enabled[key]:
                work["stops"][a]["reads"] += 1
                work["stops"][a]["blocks"] += len(item.blocks)
        if witness:
            # The two fixed histograms depend only on immutable opening IDs.
            record.append((item, rotated, tuple((enabled[k], logs[k], prepared[k][1])
                                                for k in arms)))
        y = int(x[16128+i])
        for key in arms:
            a, k = key
            nll = float(losses[a][i])
            h, rate = prepared[key]
            mass = h.get(y, 0.) if h else 0.
            value = _conditional(nll, mass, rate)
            costs[a][k][i] = value
            checks[key].append((enabled[key], bool(h), 1., 0., mass, nll, nll, rate, value))
            if h:
                logs[key] = _update(logs[key], nll, mass)
        accepted[144+i] = y
    return costs, checks, work, record


def evaluate(x, losses, *, edits=False):
    """Scores, aggregate work and independent evidence errors for one fixed history."""
    output, checks, work, trace = _run(x, losses, witness=edits)
    errors = {}
    for (a, k), events in checks.items():
        expected = verify("plain" if k == "stop" else "all", events)
        require(expected["reads"] == (work["stops"][a]["reads"] if k == "stop" else 256),
                "counter changed")
        errors[a + "/" + k] = expected
    work.update(edits=0, prefixes=0)
    if edits:
        for pivot in EDIT:
            other = x.copy()
            other[16128+pivot:] = (other[16128+pivot:] + 19) % 248070
            altered = {a: v.copy() for a, v in losses.items()}
            for n, row in enumerate(altered.values()):
                row[pivot:] = 1.5 + n
            scores, _, _, changed = _run(other, altered, witness=True, through=pivot)
            require(trace[:pivot+1] == changed, "prefix forecasts changed")
            for a in BASES:
                for k in PATHS:
                    require(np.array_equal(scores[a][k][:pivot], output[a][k][:pivot]),
                            "earlier conditional score changed")
            work["edits"] += 1
            work["prefixes"] += pivot + 1
    return output, work, errors
