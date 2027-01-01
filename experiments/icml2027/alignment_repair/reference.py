"""Independent event scan and sequence-product oracle for the two repair rules."""

from decimal import Decimal, MAX_EMAX, MIN_EMIN, localcontext


def reference(observed, base, rows, opening):
    """Given authenticated postings, return adaptive and uniform conditional NLLs."""
    if not (len(rows) == len(observed) == len(base) == 256 and len(opening) == 258048):
        raise ValueError("incomplete reference input")
    adaptive, uniform = list(base), list(base)
    with localcontext() as ctx:
        ctx.prec, ctx.Emin, ctx.Emax = 60, MIN_EMIN, MAX_EMAX
        for i, row in enumerate(rows):
            if not row:
                continue
            best = max(m for _, _, m in row)
            winners = [(p, v) for p, v, m in row if m == best]
            if any(v == observed[i] for _, v in winners):
                continue
            starts = [p + d for p, _ in winners if p <= 258042 for d in (0, 1, 2)]
            if not starts:
                continue
            joint = [Decimal(1)] * len(starts)
            for j in range(i + 1, min(len(rows), i + 5)):
                if rows[j]:
                    break
                b = (-Decimal.from_float(float(base[j]))).exp()
                terms = [(31*b + int(opening[s+j-i-1] == observed[j]))/32 for s in starts]
                previous = sum(joint)
                joint = [x*y for x, y in zip(joint, terms, strict=True)]
                adaptive[j] = float(-(sum(joint) / previous).ln())
                uniform[j] = float(-(sum(terms) / len(terms)).ln())
    return adaptive, uniform
