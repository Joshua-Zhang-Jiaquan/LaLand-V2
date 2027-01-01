"""Same full-vocabulary scoring as pair_probability, plus paired comparisons."""

from hashlib import sha256
from math import exp, fsum, isclose
from struct import pack

from equality_probe.design import LABELS
from pair_access import need
from pair_access.stats import _score, summarize
from pair_probability import SLOTS, Work as PriorWork
from pair_probability.stats import EPS, contrast

from . import MODES, Work


def _measure(head, groups, four):
    mode = head.mode
    work = Work() if mode in MODES else PriorWork()
    logits = [[[head(pair, work) for pair in question] for question in group] for group in groups]
    result = summarize(logits, binding=four)
    digest = sha256()
    near = 0
    losses = []
    for group in logits:
        terms = []
        for question in group:
            for z, label in zip(question, LABELS, strict=True):
                digest.update(pack("<96d", *z))
                near += abs(z[LABELS[0]] - z[LABELS[1]]) <= EPS
                terms.append(_score(z, label)[-1])
        losses.append(fsum(terms)/len(terms))
    need(work.rows == result["rows"]
         and isclose(fsum(losses)/len(losses), result["nll"], abs_tol=1e-12), "layout weight")
    result.update(near_ties=near, geometric_probability=exp(-result["nll"]),
                  work=work.report() if mode in MODES else work.report(mode))
    return result, losses, digest.digest()


def score(heads, panel, *, four, prior=None):
    scores, losses, digests = {}, {}, {}
    for mode, head in heads.items():
        scores[mode], losses[mode], digests[mode] = _measure(head, panel.groups, four)
    need(all(s["rows"] == panel.metadata["rows"] for s in scores.values()), "score count")
    if prior is not None:
        need(all(prior[k] == panel.metadata[k] for k in ("rows", "both_pages", "inventory"))
             and all(prior["scores"][m] == scores[m] for m in SLOTS), "parent score drift")
    gains = {m: contrast(x, losses["centered"]) for m, x in losses.items() if m != "centered"}
    return dict(panel.metadata, scores=scores, gains=gains), {m: digests[m] for m in MODES}


def screen(panels):
    checks = {}
    for key in ("split", "unseen", "distractors"):
        block = panels[key]
        scores, gains = block["scores"], block["gains"]
        strict = 2*scores["centered"]["strict"] > block["rows"]
        checks[key] = dict(strict_majority=strict,
                           recovery=strict and all(gains[m]["mean"] > 0 for m in ("add", "null")),
                           both_tables=all(gains[m]["mean"] > 0 for m in ("aligned", "cross")),
                           roles=gains["pooled"]["mean"] > 0)
    return dict(challenges=checks, recovered=all(x["recovery"] for x in checks.values()))
