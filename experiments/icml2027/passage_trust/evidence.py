"""Independent prefix check with products of likelihood ratios in decimal arithmetic."""

from decimal import Decimal, localcontext
from math import isfinite

from short_report_262 import require


def verify(policy, records):
    """Check each prior decision, rate, conditional loss and prefix regret.

    Each record carries the pre-read decision, whether a histogram existed,
    the native coefficient, sparse increment and histogram mass of the
    eventual outcome, native NLL, baseline NLL, posterior rate and new NLL.
    """
    require(policy in ("guard", "plain", "prefix", "prior", "all")
            and len(records) == 256, "invalid evidence stream")
    with localcontext() as ctx:
        ctx.prec = 48
        one, zero = Decimal(1), Decimal(0)
        rates = (zero, one / 128, one / 32, one / 8)
        likelihood = [Decimal(3 if policy == "prior" else 1), one, one, one]
        total = initial = sum(likelihood)
        maximum = peak = spent = zero
        limit = (Decimal(4) if policy == "all" else Decimal(2)).ln()
        tol = Decimal("1e-9")
        reads = 0
        for i, entry in enumerate(records):
            allow, nonempty, *observed = entry
            require(type(allow) is type(nonempty) is bool and len(observed) == 7 and
                    all(type(x) is float and isfinite(x) and x >= 0. for x in observed),
                    "invalid evidence")
            a, s, h, nll, p_nll, mean, q_nll = map(Decimal.from_float, observed)
            require(0 < a <= 1 and s <= 1 and h <= 1 and mean <= rates[-1]
                    and (nonempty or h == 0) and (allow or not nonempty), "bad mass or lookup")
            # This uses worst-case joint likelihood relative to P, independent
            # of the normalized posterior and the current query.
            worst = sum(w * (one - rate) for w, rate in zip(likelihood, rates))
            decision = (worst * 2 >= initial if policy in ("guard", "plain")
                        else i < 41 if policy == "prefix" else True)
            require(allow == decision, "different read decision")
            reads += int(decision)
            expected = (sum(w * r for w, r in zip(likelihood, rates)) / total
                        if nonempty else zero)
            require(abs(mean - expected) <= tol, "different mix coefficient")
            p = a * (-nll).exp() + s
            require(p > zero and abs(p.ln() + p_nll) <= tol, "base probability changed")
            if nonempty:
                extra = h if policy == "plain" else s + a * h
                likelihood = [w * (one - r + r * extra / p)
                              for w, r in zip(likelihood, rates)]
            current = sum(likelihood)
            local = p_nll - (current / total).ln()
            spent += q_nll - p_nll
            maximum = max(maximum, abs(local - q_nll), abs(spent + (current / initial).ln()))
            peak = max(peak, spent)
            require(peak <= limit + tol and maximum <= tol, "invalid loss or regret")
            total = current
        return dict(maximum=float(maximum), peak=float(peak), reads=reads)
