"""Paired macro rates and simultaneous bands at one fixed development stage."""
from collections import Counter
from math import log

import numpy as np

from confirmation_training.binding import bind
from shared_overlay import paired
from shared_overlay_verify import weights

from . import DOMAINS, PAIRS, READERS, RULES, TOL, require, decision
from .score import activity, postings, score, work

# Use the historical ratio, omission and draw code on one reader at a time.
_estimate = bind(paired._estimates, READERS=("one",), RULES=RULES)


def estimates(meta, losses):
    require(type(meta) is list and len(meta) == 16 and tuple(paired.BYTES) == DOMAINS
            and all(m["domain"] in DOMAINS and type(m["nbytes"]) is int and m["nbytes"] > 0
                    for m in meta), "invalid shared texts")
    groups = {d: [i for i, m in enumerate(meta) if m["domain"] == d] for d in DOMAINS}
    sizes = np.array([m["nbytes"] for m in meta])
    require(all(len(g)==4 and sizes[g].sum()==paired.BYTES[d] for d,g in groups.items()),
            "changed domain or byte count")
    coeff = weights(groups, sizes)
    result = {}
    for name in READERS:
        x = losses[name]
        require(x.shape == (16,5,256) and x.dtype == np.float64 and np.isfinite(x).all()
                and x.min() >= 0, "invalid terms")
        rates = _estimate(np.array(list(groups.values())), sizes, x.mean(axis=2))["one"]
        # Independent document multiplicities, recomputing sampled byte denominators.
        direct = (x[:,2]-x[:,4]).sum(1) @ coeff
        require(np.max(np.abs((rates["keyed"]-rates["adaptive"])[-10000:]-direct)) < TOL,
                "inconsistent sampled primary gain")
        result[name] = rates
    return result


def summarize(meta, losses, errors, counts, old):
    costs = work(counts)
    for arm in READERS[:-1]:
        anchor = old["readers"][arm]["audit"]["coverage"]
        for key, field in (("four_votes","candidates"), ("four_kept","ties_kept"),
                           ("four_active","active"), ("four_correct","correct"), ("misses","inactive")):
            require(costs[key] == anchor[field], "changed four-ID support")
    rates = estimates(meta, losses)
    readers, maximum = {}, np.zeros(10000)
    for name in READERS:
        r = rates[name]
        anchor = old["qwen"] if name == "Qwen" else old["readers"][name]["native"]
        levels = paired._table(r)
        require(all(levels[k] == anchor[k] for k in ("base", "posterior")),
                "native or online rates changed")
        effects = {k: r[a]-r[b] for k,(a,b) in PAIRS.items()}
        gain = effects["gain"]
        maximum = np.maximum(maximum, np.abs(gain[-10000:] - gain[20]))
        x = losses[name]
        delta = x[:,2] - x[:,4]
        prefix = np.cumsum(-delta, axis=1)
        worst = float(max(0., prefix.max()))
        require(worst <= log(2)+TOL and 0 <= errors[name] < TOL, "unverified prefix")
        audit = dict(prefixes=int(prefix.size), worst_prefix=worst, max_error=errors[name],
                     wins=int((delta > 1e-12).sum()), losses=int((delta < -1e-12).sum()))
        readers[name] = dict(levels=levels, audit=audit, **paired._table(effects))
    radius = float(np.quantile(maximum, .95))
    for item in readers.values():
        gain = item["gain"]
        gain["band95"] = [gain["mean"]-radius, gain["mean"]+radius]
    gaps = {k: rates["F2"][k]-rates["Qwen"][k] for k in RULES}
    report = paired._table(gaps)
    require(all(report[k] == old["readers"]["F2"]["gap"][k] for k in ("base","posterior")),
            "F2 gap changed")
    return dict(readers=readers, work=costs, radius=radius, decision=decision(readers),
                gaps=report, narrowing=paired._describe(gaps["keyed"]-gaps["adaptive"]))


def evaluate(meta, tokens, native, old):
    require(tokens.shape == (16,4096) and set(native) == set(READERS)
            and all(x.shape == (16,256) and x.dtype == np.float64 for x in native.values()),
            "incomplete panel")
    losses = {name: np.empty((16,5,256)) for name in READERS}
    errors = dict.fromkeys(READERS, 0.)
    counts = Counter()
    for i, ids in enumerate(tokens):
        y = tuple(ids[-256:].tolist())
        exact, short = postings(ids)
        counts.update(activity(y, exact, short))
        for name in READERS:
            losses[name][i], err = score(native[name][i], y, exact, short)
            errors[name] = max(err, errors[name])
    return summarize(meta, losses, errors, counts, old)
