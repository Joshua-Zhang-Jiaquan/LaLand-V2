"""Independent occupancy probabilities by counting disjoint sets of hit buckets."""

from collections import Counter
from decimal import Context, Decimal, localcontext
from math import comb, factorial, perm, prod


def _profiles(remaining, width, pages):
    """Unordered sizes of the nonempty target sets on the pages hit."""
    yield ()
    if pages:
        for size in range(1, min(remaining, width) + 1):
            for rest in _profiles(remaining - size, size, pages - 1):
                yield (size, *rest)


def _assignments(pages, targets, other, draws):
    """Count assignments of all pages with hits, grouped by their number."""
    # For a specified set of size j, every selected bucket must occur at
    # least once on its page. All other draws can use any nontarget bucket.
    words = {
        j: sum((-1) ** (j - i) * comb(j, i) * (other + i) ** draws for i in range(j + 1))
        for j in range(1, min(draws, targets) + 1)
    }
    counts = [0] * (min(pages, targets) + 1)
    for sizes in _profiles(targets, draws, pages):
        # Order the distinct pages and bucket labels. Discard permutations
        # inside a set and reorderings of equal-sized page/set pairs.
        places = perm(pages, len(sizes)) * perm(targets, sum(sizes))
        symmetry = prod(factorial(j) for j in sizes) * prod(
            factorial(m) for m in Counter(sizes).values()
        )
        counts[len(sizes)] += (places // symmetry) * prod(words[j] for j in sizes)
    return counts


def probabilities(
    pages: int, targets: int, buckets: int = 1048576, draws: int = 15
) -> tuple[float, float, float]:
    """Return zero hits, at most one page per target and at most one draw per target.

    Pages count only unrelated history. The partition sum is intended for small
    target sets. Its number of terms is independent of the prefix length once
    the number of unrelated pages reaches the number of targets.
    """
    if (
        any(type(x) is not int for x in (pages, targets, buckets, draws))
        or pages < 0
        or buckets < 1
        or not 0 <= targets <= buckets
        or draws < 1
    ):
        raise ValueError("invalid occupancy dimensions")
    if not pages or not targets:
        return 1.0, 1.0, 1.0
    other = buckets - targets
    total = pages * draws
    counts = _assignments(pages, targets, other, draws)
    with localcontext(Context(prec=60)):
        miss = Decimal(other) / buckets

        def mass(count, positions):
            # Count the specified positions exactly, leaving independent
            # nontarget draws elsewhere. The empty complement has mass one.
            rest = miss ** (total - positions) if positions < total else Decimal(1)
            return rest * count / buckets**positions

        zero = miss**total
        bounded = sum(mass(count, n * draws) for n, count in enumerate(counts))
        # Assign k distinct targets to k distinct draw positions. This stricter
        # event excludes repeated hits even within a single page.
        event = sum(
            mass(comb(targets, k) * perm(total, k), k) for k in range(min(targets, total) + 1)
        )
        return float(zero), float(bounded), float(event)
