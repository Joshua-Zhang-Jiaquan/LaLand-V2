"""Direct product-of-likelihoods check, independent of the log-weight update."""
from decimal import Decimal, MAX_EMAX, MIN_EMIN, localcontext


def losses(base, observed, groups):
    adaptive, fixed = [], []
    with localcontext() as ctx:
        ctx.prec, ctx.Emin, ctx.Emax = 60, MIN_EMIN, MAX_EMAX
        weights = [Decimal(n) for n in (3, 1, 1, 1)]
        for nll, y, rows in zip(base, observed, groups, strict=True):
            b = (-Decimal.from_float(float(nll))).exp()
            q = [b]
            for row in rows:
                if row:
                    vote = Decimal(sum(x == y for p, x in row))/len(row)
                    q.append((31*b + vote)/32)
                else:
                    q.append(b)
            current = sum(weights)
            weights = [a*v for a, v in zip(weights, q, strict=True)]
            adaptive.append(float(-(sum(weights)/current).ln()))
            fixed.append(float(-((sum(q)+2*b)/6).ln()))
    return adaptive, fixed
