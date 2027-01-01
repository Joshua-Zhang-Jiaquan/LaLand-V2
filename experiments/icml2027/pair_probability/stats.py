"""Frozen 96-token scores and paired signs. Only panel aggregates are retained."""

from hashlib import sha256
from math import exp, fsum, isclose
from struct import pack

from equality_probe.design import LABELS
from pair_access.stats import _score, summarize

from . import SLOTS, Work, need

EPS = 1e-12


def contrast(baseline, alternative):
    gains = [a-b for a, b in zip(baseline, alternative, strict=True)]
    need(gains, "empty comparison")
    return dict(mean=fsum(gains)/len(gains),
                positive=sum(x > EPS for x in gains), negative=sum(x < -EPS for x in gains),
                tied=sum(abs(x) <= EPS for x in gains))


def panel(heads, groups, *, four):
    """Groups contain ordered questions, each with four selected page pairs."""
    need(heads.keys() == SLOTS.keys() and all(h.mode == m for m, h in heads.items()),
         "head registration")
    scores, losses, fingerprints = {}, {}, {}
    for mode, head in heads.items():
        work = Work()
        logits = [[[head(pages, work) for pages in question] for question in group]
                  for group in groups]
        result = summarize(logits, binding=four)
        digest = sha256()
        totals = []
        near = 0
        for layout in logits:
            nll = []
            for question in layout:
                for z, target in zip(question, LABELS, strict=True):
                    digest.update(pack("<96d", *z))
                    near += abs(z[LABELS[0]] - z[LABELS[1]]) <= EPS
                    nll.append(_score(z, target)[-1])
            totals.append(fsum(nll)/len(nll))
        need(work.rows == result["rows"]
             and isclose(fsum(totals)/len(totals), result["nll"], abs_tol=1e-12),
             "unequal weights")
        scores[mode] = dict(result, geometric_probability=exp(-result["nll"]),
                            near_ties=near, work=work.report(mode))
        losses[mode] = totals
        fingerprints[mode] = digest.digest()
    comparisons = {f"{a}_minus_{b}": contrast(losses[a], losses[b]) for a, b in
                   (("add", "aligned"), ("add", "cross"), ("shifted", "aligned"))}
    return dict(scores=scores, contrasts=comparisons), fingerprints
