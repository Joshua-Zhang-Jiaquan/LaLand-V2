"""Observe only existing terms from an unmodified, authenticated calibration replay."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

from calibrated_cache import run as prior
from calibrated_cache.schema import ORDER
from confirmation_training.binding import bind
from ordinary_backoff import SOURCES, check, wire
from ordinary_backoff.stats import weights
from . import contrasts, meta, parent
from .table import validate


def summarize(records):
    x = np.array([r["levels"] for r in records])
    check(x.shape==(240,len(ORDER)) and x.dtype==np.float64 and np.isfinite(x).all(),
          "expected 240 matched rows")
    effects = contrasts(dict(zip(ORDER,x.T,strict=True)))
    paired = np.stack(list(effects.values()),1).reshape(120,2,12).mean(axis=1)
    mu = paired.mean(0)
    draws = weights() @ paired
    errors = np.abs(draws-mu)
    sd = draws.std(0,ddof=1)
    constant = (np.ptp(paired.reshape(4,30,12),axis=1)==0).all(0)
    sd[constant | (sd<=1e-15)] = 0.
    z = np.divide(errors,sd,out=np.zeros_like(errors),where=sd>0)
    critical = float(np.quantile(z.max(axis=1),.95))
    radius = float(np.quantile(errors.max(axis=1),.95))
    out = {}
    for i,name in enumerate(effects):
        d = paired[:,i]
        by = dict(zip(SOURCES,d.reshape(4,30).mean(1).tolist(),strict=True))
        bounds = lambda r: [float(mu[i]-r), float(mu[i]+r)]
        out[name] = dict(mean=float(mu[i]),scale=float(sd[i]),by_domain=by,
                         band95=bounds(critical*sd[i]) if sd[i] else None,
                         unscaled95=bounds(radius),
                         positive=int((d>1e-12).sum()),negative=int((d< -1e-12).sum()),
                         ties=int((np.abs(d)<=1e-12).sum()))
    return dict(critical=critical,radius=radius,effects=out)


def collect(**kwargs):
    original = parent()
    rows = []

    def save(records):
        check(not rows,"duplicate observer")
        result = prior.summarize(records)
        rows.extend(records)
        return result

    recovered = bind(prior.collect,summarize=save)(**kwargs)
    check(wire(original)==wire(recovered),"changed parent")
    return validate(dict(**meta(),**summarize(rows)))


if __name__=="__main__":
    p = ArgumentParser(allow_abbrev=False)
    for k in ("root","pilot","endpoint","private","shared","primary","base"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--receipt",required=True)
    sys.stdout.buffer.write(wire(collect(**vars(p.parse_args()))))
