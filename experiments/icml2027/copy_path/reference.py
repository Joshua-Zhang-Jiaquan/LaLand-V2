"""Independent sequence-mass audit of the four-posting copy comparison.

The caller supplies authenticated newest-four postings after cropping. Only the
largest possible absolute cursor is known here. The actual crop, ID at each
source, prefix matches and posting completeness require the caller's history.
"""

from decimal import Context, Decimal, DecimalException, MAX_EMAX, MIN_EMIN, localcontext
from math import isfinite
from numbers import Real


def _winners(row, step):
    if type(row) is not tuple or len(row) > 4:
        raise ValueError("expected up to four postings")
    limit = 524288 - 256 + step
    selected = {}
    best = 0
    for item in row:
        if (
            type(item) is not tuple
            or len(item) != 3
            or any(type(k) is not int for k in item)
        ):
            raise ValueError("expected an integer posting triple")
        position, token, length = item
        if not (4 <= length <= min(16, position) and position < limit and token >= 0):
            raise ValueError("bad match, repeated position or noncausal posting order")
        limit = position
        if length > best:
            selected.clear()
            best = length
        if length == best:
            selected[position] = token
    return selected


def losses(sequence, base, rows, mode):
    """Return 256 conditional NLLs for the equal mixture over complete sequences.

    A and B are the likelihoods of the accepted prefix under each child. A
    retained position stores the joint mass A*z[p]. Each new contribution
    therefore has units of likelihood, with no division by A or log-odds update.
    """
    if mode not in ("keyed", "scalar", "fixed"):
        raise ValueError("unknown copy policy")
    if (
        type(sequence) is not tuple
        or len(sequence) != 256
        or len(base) != 256
        or len(rows) != 256
    ):
        raise ValueError("expected a complete 256-token suffix")
    out = []
    with localcontext(Context(prec=64, Emin=MIN_EMIN, Emax=MAX_EMAX)):
        a = b = Decimal(1)
        retained = {}
        eps = Decimal("1e-55")
        for i in range(256):
            winners = _winners(rows[i], i)
            # The fresh branch contributes A/32. The carry branch contributes
            # (15/16 - 1/32) times the matched part of the previous copy mass.
            offers = {}
            if winners:
                pool = a + (29 * sum(retained.values()) if mode == "scalar" else 0)
                fresh = pool / (32 * len(winners))
                for p in winners:
                    offers[p] = fresh
                    if mode == "keyed" and p - 1 in retained:
                        offers[p] += 29 * retained[p - 1] / 32
            residual = a - sum(offers.values())
            if not a / 16 - eps * a <= residual <= a:
                raise ArithmeticError("invalid fallback mass")

            # Expose this target and its local likelihood only after allocating offers.
            y, nll = sequence[i], base[i]
            if type(y) is not int or y < 0:
                raise ValueError("invalid target ID")
            if (
                isinstance(nll, bool)
                or not isinstance(nll, Real)
                or not isfinite(nll)
                or nll < 0
            ):
                raise ValueError("invalid local loss")
            before = a + b  # The common factor 1/2 cancels in the conditional.
            retained = {p: offers[p] for p, token in winners.items() if token == y}
            try:
                prob = (-Decimal.from_float(float(nll))).exp()
                b *= prob
                a = residual * prob + sum(retained.values())
                after = a + b
                if min(a, b) <= 0 or after > before * (1 + eps):
                    raise ValueError("unrepresentable or inconsistent prefix mass")
                value = -(after / before).ln() if winners else float(nll)
            except DecimalException as exc:
                raise ValueError("outside the reference precision range") from exc
            out.append(max(0.0, float(value)))
    return out
