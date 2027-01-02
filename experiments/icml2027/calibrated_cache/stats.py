"""Fixed-scale simultaneous bands over 120 whole reciprocal pairs."""
import numpy as np

from ordinary_backoff import SOURCES, check
from ordinary_backoff.stats import weights

from .schema import (AUDITS, CONTRASTS, DIAG, GAINS, ORDER, VIEWS, WORK, cost, decision)


def level(x):
    return dict(mean=float(x.mean()), by_domain=dict(zip(
        SOURCES, x.reshape(4,60).mean(1).tolist(), strict=True)))


def contrasts(matrix):
    check(matrix.shape == (240,4) and matrix.dtype == np.float64 and np.isfinite(matrix).all(),
          "unpaired comparison")
    paired = matrix.reshape(120,2,4).mean(1)
    boot = weights() @ paired
    errors = np.abs(boot-paired.mean(0))
    radius = float(np.quantile(errors.max(1),.95))
    scale = boot.std(0,ddof=1)
    constant = (np.ptp(paired.reshape(4,30,4),axis=1)==0).all(0)
    scale[constant | (scale<=1e-15)] = 0.
    normalized = np.divide(errors,scale,out=np.zeros_like(errors),where=scale>0)
    critical = float(np.quantile(normalized.max(1),.95))
    effects = {}
    for j,name in enumerate(CONTRASTS):
        x = paired[:,j]
        mu,sd = float(x.mean()),float(scale[j])
        bounds = lambda r: [mu-r,mu+r]
        effects[name] = dict(level(matrix[:,j]), scale=sd,
                             positive=int((x>1e-12).sum()), negative=int((x< -1e-12).sum()),
                             ties=int((np.abs(x)<=1e-12).sum()),
                             ci95=np.quantile(boot[:,j],(.025,.975)).tolist(),
                             band95=bounds(critical*sd), sensitivity95=bounds(radius))
    return dict(critical=critical, radius=radius, contrasts=effects, decision=decision(effects))


def summarize(records):
    check(len(records)==240, "incomplete roster")
    means = np.stack([x["levels"] for x in records])
    check(means.shape==(240,len(ORDER)) and means.dtype==np.float64 and np.isfinite(means).all(),
          "bad score array")
    columns = dict(zip(ORDER, means.T, strict=True))
    matrix = np.stack([columns[a]-columns[b] for a,b in CONTRASTS.values()],axis=1)
    bounds = np.array([x["checks"] for x in records])
    check(bounds.shape==(240,3,len(AUDITS)) and np.isfinite(bounds).all(), "bad audit")
    views = {}
    for j,name in enumerate(VIEWS):
        raw = {k:sum(x["work"][j][k] for x in records) for k in WORK}
        contributions = {k:level(np.array([x["gains"][j][k] for x in records])) for k in GAINS}
        views[name] = dict(counts=raw, cost=cost(name,raw), contributions=contributions,
                           audit=dict(zip(AUDITS,bounds[:,j].max(0).tolist(),strict=True)))
    diagnostic = {k:sum(x["diagnostic"][k] for x in records) for k in DIAG}
    return dict(levels={k:level(v) for k,v in columns.items()}, views=views,
                diagnostic=diagnostic, **contrasts(matrix))
