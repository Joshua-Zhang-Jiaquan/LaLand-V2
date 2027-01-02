"""All resampling is over original pairs, within each of four domains."""
import numpy as np

from ordinary_backoff import SOURCES, check
from ordinary_backoff.stats import weights
from . import DRAWS, PAIRS, READERS, VIEWS, decide


def level(v):
    return dict(mean=float(v.mean()),by_domain=dict(
        zip(SOURCES,v.reshape(4,60).mean(1).tolist(),strict=True)))


def compare(v,w):
    check(v.shape==(240,3) and v.dtype==np.float64 and np.isfinite(v).all() and v.min()>=0,
          "expected 240 by 3 nonnegative losses")
    x = v.reshape(120,2,3).mean(1)
    boot = w @ x
    check(boot.shape==(DRAWS,3) and np.isfinite(boot).all(), "incomplete resampling")
    effects = {}
    for name,(a,b,d) in PAIRS.items():
        delta, diff, den = x[:,a]-x[:,b], boot[:,a]-boot[:,b], boot[:,d]
        mean = float(x[:,d].mean())
        point = 100*float(delta.mean())/mean if mean>0 else None
        band, varied = None, False
        if mean>0 and den.min()>0:
            ratios = 100*diff/den
            check(np.isfinite(ratios).all(), "invalid relative effect")
            band = np.quantile(ratios,(.025,.975)).tolist()
            # A proportional contrast can be exactly constant even on heterogeneous rows.
            residual = (delta - (point/100)*x[:,d]).reshape(4,30)
            varied = bool(np.ptp(residual,axis=1).max() > 1e-12*max(1.,mean)
                          and np.ptp(ratios) > 1e-12)
        effects[name] = dict(level(v[:,a]-v[:,b]),
            ci95=np.quantile(diff,(.025,.975)).tolist(),percent=point,percent_ci95=band,
            positive=int((delta>1e-12).sum()),negative=int((delta< -1e-12).sum()),
            ties=int((np.abs(delta)<=1e-12).sum()),varied=varied)
    return dict(levels={k:level(v[:,i]) for i,k in enumerate(READERS)}, effects=effects)


def panel(scores,support):
    check(isinstance(scores,np.ndarray) and scores.shape==(240,3,3,256)
          and scores.dtype==np.float64 and np.isfinite(scores).all() and scores.min()>=0,
          "expected rows by view by reader by target")
    check(isinstance(support,np.ndarray) and support.dtype==np.bool_
          and support.shape==(240,256), "incomplete vote accounting")
    w = weights()
    results = {k:compare(scores[:,j,:,:].mean(axis=-1),w) for j,k in enumerate(VIEWS)}
    wide = scores[:,2,:,:]
    parts = {}
    for name,mask in (("vote",support),("other",~support)):
        n = int(mask.sum())
        per = {key:float(wide[:,i,:][mask].sum()/mask.size) for i,key in enumerate(READERS)}
        parts[name] = dict(n=n,by_domain=dict(zip(SOURCES,
            mask.reshape(4,60,256).sum((1,2)).tolist(),strict=True)),
            levels=per, gain=per["O"]-per["B"])
    return dict(cells=results, votes=parts, decision=decide(results))
