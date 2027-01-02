"""Independent unnormalized products for the two gates and original carry."""

from decimal import Decimal, MAX_EMAX, MIN_EMIN, localcontext


def _vote(group, y):
    # Compute only the observed ID, directly from integer counts.
    value = None
    for part in group:
        if part:
            ids = [code for _,code in part]
            count, types = ids.count(y), len(set(ids))
            value = (Decimal(count)/len(ids) if value is None else
                     (count+types*value)/(len(ids)+types))
    return value


def _advance(state, winning, y, online):
    """Keep unnormalized likelihood of the original nonuniform copy path."""
    a, b, credit = state
    offered = {p:(a/len(winning)+29*credit.get(p-1,0))/32 for p,_ in winning}
    selected = {p:offered[p] for p,code in winning if code == y}
    base = (-Decimal.from_float(online)).exp()
    total = sum(offered.values())
    fallback = (a-total)*base
    updated = fallback+sum(selected.values()), b*base, selected
    uniform = (fallback+b*base+total*len(selected)/len(winning) if winning else (a+b)*base)
    return updated, -((updated[0]+updated[1])/(a+b)).ln(), -(uniform/(a+b)).ln()


def products(y, native, rows, groups, online=None):
    """Check one suffix in high precision without reusing predicted weights."""
    with localcontext() as ctx:
        ctx.prec, ctx.Emin, ctx.Emax = 64, MIN_EMIN, MAX_EMAX
        result = []
        masses = [[Decimal(1)]*4 for _ in range(2)]
        address = Decimal(1), Decimal(1), {}
        regrets = [0., 0.]
        for i,(token,nll,row,group) in enumerate(zip(y,native,rows,groups,strict=True)):
            best = max((k for _,_,k in row), default=0)
            chosen = [(p,code) for p,code,k in row if k == best]
            r = _vote([chosen] if row else group,token)
            calibrated = fixed = nll
            if r is not None:
                g = int(not row)
                b = (-Decimal.from_float(nll)).exp()
                experts = (b, (31*b+r)/32, (b+r)/2, (b+15*r)/16)
                before = sum(masses[g])
                masses[g] = [a*v for a,v in zip(masses[g],experts,strict=True)]
                current = sum(masses[g])
                calibrated = float(-(current/before).ln())
                fixed = float(-experts[2-g].ln())
                regrets[g] = float((4*max(masses[g])/current).ln())
            original = redistributed = None
            if online is not None:
                address, old, flat = _advance(address, chosen, token, online[i])
                original, redistributed = float(old), float(flat)
            result.append((calibrated, fixed, tuple(regrets), original, redistributed, bool(r)))
        return result
