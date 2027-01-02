"""Observe exactly the lists returned to the original ordinary policy."""

from collections import Counter
from math import fsum, log

import numpy as np

from confirmation_training.binding import bind
from copy_path import Distribution, State as Tracker
from ordinary_backoff import TOL, check, score
from suffix_cache.engine import winners

from . import State
from .reference import products

from .schema import DIAG, GAINS, ORDER, WORK


def redistribute(forecast):
    """Fresh mass is already uniform. Keep total injection and the old fallback."""
    p = forecast.predictive
    if not forecast.parts:
        return p
    freq = Counter(y for _,y,_ in forecast.parts)
    total = fsum(v for _,v in p.atoms)
    return Distribution(p.base, tuple((y,total*k/len(forecast.parts)) for y,k in sorted(freq.items())))


def episode(ids, arr, rows, groups, *, diagnostic):
    """Reuse the native, online, keyed, fixed and adaptive scores in parent order."""
    observed = ids[-256:].tolist()
    refs = products(observed, arr[0].tolist(), rows, groups, arr[1].tolist() if diagnostic else None)
    state, track = State(), Tracker()
    cal, fixed, flat = np.empty((3,256))
    flat[:] = arr[4]
    support = np.zeros(256, dtype=bool)
    counts = Counter(dict.fromkeys(WORK,0))
    diagnostics = Counter(dict.fromkeys(DIAG,0))
    err, exact, short, pair = 0.,0.,0.,0.
    rounding = [0.,0.]
    for i,(row,group) in enumerate(zip(rows,groups,strict=True)):
        position = len(ids)-256+i
        f = state.predict(row,group,position)
        if diagnostic:
            prior = track.predict(row,position)
            blind = redistribute(prior)
        y, native = observed[i], float(arr[0,i])
        fixed[i] = f.constant(y,native)
        cal[i], state = f.observe(y,native)
        expected, const, regret, original, redistributed, covered = refs[i]
        if f.gate is not None:
            rounding[f.gate] += cal[i]-expected
        regret = [r+d for r,d in zip(regret,rounding,strict=True)]
        err = max(err, abs(expected-cal[i]), abs(const-fixed[i]), abs(sum(rounding)))
        exact, short = max(exact,regret[0]), max(short,regret[1])
        pair = max(pair,sum(regret))
        support[i] = y in dict(f.atoms)
        check(support[i] == covered, "different support")
        counts["atoms"] += len(f.atoms)
        if row:
            win = winners(row)
            counts.update(exact=1, returned=len(row), kept=len(win),
                          four_covered=int(any(t == y for _,t,_ in win)))
        else:
            counts.update(short=int(any(group)), covered=int(covered))
            for j,part in enumerate(group,1):
                counts[f"active_{j}"] += int(bool(part))
                counts[f"returned_{j}"] += len(part)
                counts[f"covered_{j}"] += int(any(t == y for _,t in part))
        if not support[i]:
            check(cal[i] >= native-TOL and arr[4,i] >= native-TOL, "unsupported gain")
        if diagnostic:
            online = float(arr[1,i])
            if row:
                flat[i] = blind.loss(y,online)
                err = max(err, abs(flat[i]-redistributed))
                old = dict(prior.predictive.atoms)
                variation = fsum(abs(old[t]-v) for t,v in blind.atoms)/2
                diagnostics["inherited"] += int(any(p-1 in dict(track.active) for p,_,_ in prior.parts))
                diagnostics["distribution_changes"] += int(variation > 1e-12)
                diagnostics["loss_changes"] += int(abs(flat[i]-arr[4,i]) > 1e-12)
            keyed,track = prior.observe(y,online)
            err = max(err,abs(keyed-arr[2,i]),abs(original-keyed))
            check(support[i] or abs(flat[i]-arr[4,i]) <= TOL, "unexpected diagnostic change")
    over = max(0.,float(np.max(np.cumsum(cal-arr[0]))))
    check(state.step == 256 and np.isfinite((cal,fixed,flat)).all() and err <= TOL
          and max(exact,short) <= log(4)+TOL and max(pair,over) <= log(16)+TOL,
          "independent likelihood or cumulative bound failed")
    check(counts["four_covered"]+counts["covered"] == int(support.sum()), "vote accounting")
    gains = [(arr[j]-cal)[mask].sum()/256 for j in (0,4) for mask in (support,~support)]
    return dict(calibrated=cal, constant=fixed, redistributed=flat, work=dict(counts),
                gains=dict(zip(GAINS,gains,strict=True)), checks=(err,exact,short,pair,over),
                diagnostic=dict(diagnostics))


def observer(records):
    """Private bindings leave the original lookup, updates, scores and receipts intact."""
    def one(doc,other,native):
        items = []
        def tapped(ids,base):
            packets = []
            def lookup(stream):
                rows,groups = score.lists(stream)
                packets.append((rows,groups))
                return rows,groups
            a,drift,counts = bind(score.policy,lists=lookup)(ids,base)
            check(len(packets) == 1 and np.array_equal(ids[-256:],doc[-256:])
                  and np.array_equal(native, a[0]), "changed recipient")
            result = episode(ids,a,*packets[0],diagnostic=len(items)==1)
            w = result["work"]
            check(counts == dict(four=w["exact"],short=w["short"],hits=w["covered"]),
                  "different parent counts")
            items.append(result)
            return a,drift,counts
        terms,drift,counts = bind(score.one,policy=tapped)(doc,other,native)
        levels = np.vstack([terms, *[d["calibrated"] for d in items],
                           *[d["constant"] for d in items], items[1]["redistributed"]])
        check(levels.shape == (len(ORDER),256) and np.isfinite(levels).all(), "wrong levels")
        records.append(dict(levels=levels.mean(1), work=[d["work"] for d in items],
                            gains=[d["gains"] for d in items],
                            checks=[d["checks"] for d in items], diagnostic=items[1]["diagnostic"]))
        return terms,drift,counts
    return one
