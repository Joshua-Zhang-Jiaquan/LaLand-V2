"""Replay 23 anonymous opening experts, matched interventions and independent audits."""

from math import exp, fsum

import numpy as np

from calibrated_cache import State
from ordinary_backoff.score import lists
from short_report_262 import require

from .index import merge, scan, shift
from .mix import Trust
from .product import product
from .report import LEVELS

WIDTH, PAGES, START = 12288, 23, 286464
# Reuse specialists only when postings, evidence and initialization all coincide.
# The last three specialists are exchange, rotation, and global. Offset zero
# always designates the recent-only reader. No address selector sees these maps.
_BASE = tuple(range(24))
_ROUTES = {
    "posterior": _BASE,
    "removed": (0, 0, *_BASE[2:]),
    "exchange": (0, 24, *_BASE[2:]),
    "rotate": (0, 25, *_BASE[2:]),
    "pooled": _BASE,
    "fixed": _BASE,
}
_AUX = dict(recent=0, alone=1, **{"global": 26})


def packet(openings, bank, context, local):
    """Lookups have access to fixed pages and the last 16 accepted IDs only."""
    rows = tuple(index.lookup(context) for index in bank)
    require(len(rows) == PAGES+1 and all(row == scan(ids, context)
            for row, ids in zip(rows, openings, strict=True)), "wrong opening postings")
    rotate = bank[0].rotate(rows[0])
    # Position is used for validating order. There is no distance feature.
    local = shift(local, PAGES * WIDTH)
    earlier = tuple(shift(v, j*WIDTH) for j, v in enumerate(rows[:PAGES]))
    combinations = tuple(merge((v, local)) for v in (*earlier, rows[-1], rotate))
    union = merge((*earlier, local))
    return (local, *combinations, union), rows[:PAGES]


def _weights(values, ids):
    return tuple(values[j] for j in ids)


def _cost(pages):
    return np.array([sum(bool(a) for a, _ in pages),
                     sum(len(a) for a, _ in pages),
                     sum(len(r) for _, small in pages for r in small)], dtype=np.int64)


def _inputs(ids, native, recent):
    require(type(ids) is np.ndarray and ids.shape == (4096,) and ids.dtype == np.dtype("<u4")
            and ids.max() < 248070 and all(type(v) is np.ndarray and v.shape == (256,)
            and v.dtype == np.float64 and np.isfinite(v).all() and v.min() >= 0.
            for v in (native, recent)), "wrong recent view")


def episode(openings, bank, ids, native, recent):
    """Return aggregate measurements only. The first opening is the evaluation intervention."""
    _inputs(ids, native, recent)
    require(len(openings) == len(bank) == PAGES+1, "missing control or opening")
    experts = (State(),)*27
    upper = {k: Trust.start(mode=k if k in ("pooled", "fixed") else "posterior")
             for k in _ROUTES}
    raw = np.empty((256, len(experts)))
    scores = {k: np.empty(256) for k in upper}
    # lists checks every local query against independent prefix scans.
    local = tuple(zip(*lists(ids), strict=True))
    work = np.zeros(3, dtype=np.int64)
    aligned, cropped, top, sizes = [], [], [], []
    for i in range(256):
        cut = 3840+i
        rows, pages = packet(openings, bank, ids[cut-16:cut], local[i])
        work += _cost(pages)
        components = tuple(s.predict(row, group, START+i)
                           for s, (row, group) in zip(experts, rows, strict=True))
        predictions = {k: t.predict(_weights(components, _ROUTES[k]))
                       for k, t in upper.items()}
        # Verify actual predictions are invariant to joint ordering at each prefix.
        p = upper["posterior"]
        reverse = Trust(p.mode, i, (p.logs[0], *p.logs[:0:-1]))
        require(reverse.predict((components[0], *components[23:0:-1]))
                == predictions["posterior"], "order dependence")
        # Only descriptive diagnostics use the aligned address.
        aligned.append(exp(p.logs[1]))
        cropped.append(exp(p.logs[0]))
        top.append(int(p.logs[1] > max(p.logs[2:])))
        sizes.append(len(predictions["posterior"].atoms))

        # Until this line neither the target nor its native probability is supplied.
        y, nll = int(ids[cut]), float(native[i])
        for k, pred in predictions.items():
            scores[k][i] = pred.loss(y, nll)
        losses, experts = zip(*(f.observe(y, nll) for f in components), strict=True)
        raw[i] = losses
        upper = {k: t.observe(_weights(losses, _ROUTES[k])) for k, t in upper.items()}
    require(np.array_equal(raw[:, 0], recent) and all(s.step == 256 for s in experts)
            and all(t.step == 256 for t in upper.values()), "changed recent reader or step")
    checks = [product(raw[:, _ROUTES[k]], scores[k], t.mode) for k, t in upper.items()]
    checks = np.max(checks, axis=0)
    scores.update({k: raw[:, j] for k, j in _AUX.items()}, native=native)
    require(set(scores) == set(LEVELS), "arm mismatch")
    gain = recent - scores["posterior"]
    # Last accepted word is excluded from all address diagnostics.
    return dict(means=np.array([scores[k].mean() for k in LEVELS]), checks=checks,
                opening_bytes=sum(b.nbytes for b in bank[:PAGES]), work=work,
                atoms=sum(sizes), peak_atoms=max(sizes), top=sum(top), aligned=fsum(aligned),
                recent=fsum(cropped), first=fsum(gain[:64]), rest=fsum(gain[64:]),
                excess=float(np.max(np.cumsum(-gain))),
                address_excess=float(np.max(np.cumsum(scores["posterior"]-scores["alone"]))))


def aggregate(records):
    """Charge primary work only. Oracle and intervention costs are outside this account."""
    n = 256*len(records)
    require(n == 61440, "incomplete episodes")
    pages = PAGES*n
    exact, long_rows, short_rows = np.sum([r["work"] for r in records], axis=0).tolist()
    maximum = lambda k: max(r[k] for r in records)
    total = lambda k: sum(r[k] for r in records)
    avg = lambda k: fsum(r[k] for r in records)/n
    prefix, local, envelope = np.max([r["checks"] for r in records], axis=0).tolist()
    return dict(active=exact, pages=pages, exact_postings=long_rows, short_postings=short_rows,
                atoms=total("atoms"), peak_atoms=maximum("peak_atoms"),
                maximum_index_bytes=maximum("opening_bytes"), total_index_bytes=total("opening_bytes"),
                mean_aligned=avg("aligned"), mean_recent=avg("recent"),
                strict_top=total("top"), gain_first64=4.*avg("first"),
                gain_remaining=4.*avg("rest")/3., prefix_error=prefix, step_error=local,
                envelope_error=envelope, excess_recent=max(0., maximum("excess")),
                excess_alone=max(0., maximum("address_excess")))
