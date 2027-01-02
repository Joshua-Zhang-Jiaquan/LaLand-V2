"""Resample intact reciprocal pairs within domain, keeping every comparison coupled."""
from math import log
import numpy as np

from . import CONTRASTS, LEVELS, SLICE, SOURCES, TOL, check, decisions

DIMS = (4, 30)
EPS = 1e-12
DRAWS = 10_000


def weights():
    rng = np.random.Generator(np.random.PCG64(42))
    w = []
    for _ in SOURCES:
        sampled = rng.integers(30, size=(DRAWS, 30))
        frequencies = np.bincount((sampled + np.arange(DRAWS)[:, None]*30).ravel(), minlength=DRAWS*30)
        w.append(frequencies.reshape(DRAWS, 30))
    matrix = np.concatenate(w, axis=1)
    check(matrix.shape == (DRAWS, 120) and np.all(matrix.sum(axis=1) == 120), "bad weights")
    return matrix.astype(np.float64)/120


def summarize(x, estimates):
    by_source = x.reshape(*DIMS, 2)
    p = by_source.mean(axis=2).ravel()
    mean = float(p.mean())
    sorted_pairs = np.sort(p)
    n = min(3, int(np.sum(p > EPS)))
    return dict(mean=mean, by_domain=dict(zip(SOURCES, by_source.mean(axis=(1,2)).tolist())),
                ci95=np.quantile(estimates, (.025,.975)).tolist(), positive=int((p>EPS).sum()),
                negative=int((p < -EPS).sum()), ties=int((np.abs(p)<=EPS).sum()),
                trimmed=n, after_trim=float(sorted_pairs[:len(p)-n].mean()))


def compare(grid, draws, *, complete):
    matrix = np.stack([grid[b]-grid[c] for b,c in CONTRASTS.values() if b in grid], axis=1)
    paired = matrix.reshape(120,2,-1).mean(axis=1)
    boot = draws @ paired
    estimates = {name:summarize(row,bs) for name,row,bs in
                 zip(list(CONTRASTS)[:matrix.shape[1]],matrix.T,boot.T,strict=True)}
    if not complete:
        return estimates
    radius = float(np.quantile(np.abs(boot-paired.mean(axis=0)).max(axis=1),.95))
    for c in estimates.values():
        c["band95"] = [c["mean"]-radius, c["mean"]+radius]
    return dict(radius=radius, estimates=estimates, decision=decisions(estimates))


def analyze(panel, longer, checks, counts):
    # rows grouped by domain, ascending source ID with the 16 common sources removed
    check(panel.shape == (240,len(LEVELS),256) and longer.shape == (240,)
          and panel.dtype == longer.dtype == np.float64
          and np.isfinite(panel).all() and np.isfinite(longer).all()
          and panel.min() >= -TOL and longer.min() > 0, "invalid score arrays")
    check(checks.shape == (240,4) and np.isfinite(checks).all()
          and checks.min() >= 0 and checks[:,0].max() < TOL
          and checks[:,1:].max() <= log(2)+TOL, "likelihood audit")
    check(counts.shape == (240,3,3) and counts.dtype.kind in "iu"
          and np.all(counts[...,2] <= counts[...,1]) and counts.min() >= 0
          and (counts[...,0]+counts[...,1]).max() <= 256, "coverage")
    levels = dict(zip(LEVELS, panel.mean(axis=2).T, strict=True),native16=longer)
    w = weights()
    result = compare(levels, w, complete=True)
    result["levels"] = {k:dict(mean=float(v.mean()), by_domain=dict(
        zip(SOURCES,v.reshape(4,60).mean(axis=1).tolist()))) for k,v in levels.items()}
    result["slots"] = {k:compare(dict(zip(LEVELS,panel[...,s].mean(axis=2).T,strict=True)),
                                 w,complete=False) for k,s in SLICE.items() if k != "all"}
    result["prefix"] = dict(zip(("error","online","tracker","adaptive"),
                                checks.max(axis=0).tolist()))
    result["support"] = {k:dict(zip(("exact","short","covered"),u.tolist()))
                         for k,u in zip(("local","intact","exchange"),counts.sum(axis=0),strict=True)}
    return result


def term_counts(items):
    return np.array([[[m[n] for n in ("four","short","hits")] for m in row] for row in items],
                    dtype=np.int64)
