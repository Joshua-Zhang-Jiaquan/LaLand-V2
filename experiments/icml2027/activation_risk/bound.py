"""Bernoulli event limits and worst-case cost of a fixed protected ID mixture."""

from decimal import Decimal as D, ROUND_CEILING, localcontext

N = 256
FAMILY = 3
REFERENCE = D("0.001")
UNIT = D("1e-12")


def count(n, minimum, maximum):
    if type(n) is not int or not minimum <= n <= maximum:
        raise ValueError("invalid count or family size")
    return n


def document_cap():
    with localcontext() as ctx:
        ctx.prec = 50
        return -(1 - (1 + D("1e-12")) / 2).ln() / 8


def upper(k, n, family):
    """Conservative root for exp(-n KL(k/n||q)) = .05/family, q >= k/n."""
    count(n, 1, 10**6)
    count(k, 0, n)
    count(family, 1, 10**6)
    with localcontext() as ctx:
        ctx.prec = 50
        if k == n:
            return D(1)
        target = D(20 * family).ln()
        if k == 0:
            return 1 - (-target / n).exp()
        x = D(k) / n
        lo, hi = x, D(1)
        for _ in range(108):
            q = (lo + hi) / 2
            deviance = k * (x / q).ln() + (n - k) * ((1 - x) / (1 - q)).ln()
            if deviance < target:
                lo = q
            else:
                hi = q
        return hi


def minimum_balanced(family):
    """Balanced sample size for a zero-event ceiling below the reference."""
    count(family, 1, 10**6)
    with localcontext() as ctx:
        ctx.prec = 50
        n = -D(20 * family).ln() / (1 - REFERENCE / document_cap()).ln()
        return 4 * int((n / 4).to_integral_value(rounding=ROUND_CEILING))


def ceiling(x):
    with localcontext() as ctx:
        ctx.prec = 50
        return float(x.quantize(UNIT, rounding=ROUND_CEILING))


def sensitivity(k4, k16):
    """Conservative union count from published marginal document counts."""
    k = min(N, count(k4, 0, N) + count(k16, 0, N))
    result = dict(documents=N, affected_4k=k4, affected_16k=k16, union_count_upper=k)
    with localcontext() as ctx:
        ctx.prec = 50
        for label, size in (("individual", 1), ("simultaneous", FAMILY)):
            p = upper(k, N, size)
            result[label] = dict(
                rules=size,
                event_rate_upper=ceiling(p),
                added_nats_per_token_upper=ceiling(p * document_cap()),
                zero_event_balanced_documents=minimum_balanced(size),
            )
    return result
