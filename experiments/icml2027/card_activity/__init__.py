"""Equal-update variation across complete, aligned eight-card polls."""

from fractions import Fraction
from statistics import fmean

from efficiency_v4.cost import CARDS, check
from width_checks import _number


def _pack(x):
    return [x.numerator, x.denominator]


def _unpack(pair):
    check(
        type(pair) is list and len(pair) == 2
        and all(type(i) is int for i in pair) and pair[1] > 0,
        "expected an exact rational",
    )
    value = Fraction(*pair)
    check(_pack(value) == pair, "noncanonical rational")
    return value


def _moments(updates, channel):
    """Compute E[X], E[X²], E[E[X|poll]²] and E[E[X|card]²] exactly."""
    by_card = [Fraction()] * CARDS
    reading = poll = Fraction()
    n = len(updates)
    for group in updates:
        check(group, "unsampled update")
        weight = Fraction(1, n * len(group))
        for row in group:
            check(len(row) == CARDS, "incomplete poll")
            values = []
            for i, card in enumerate(row):
                check(
                    len(card) == 2 and all(_number(x) for x in card)
                    and 0 <= card[0] <= 100 and 0 < card[1] < 2000,
                    "invalid busy or power reading",
                )
                v = Fraction(str(card[channel]))
                by_card[i] += weight * v
                values.append(v)
            reading += weight * sum(x * x for x in values) / CARDS
            poll += weight * (sum(values) / CARDS) ** 2
    x = sum(by_card) / CARDS
    card = sum(v * v for v in by_card) / CARDS
    return dict(mean=_pack(x), reading_square=_pack(reading),
                poll_mean_square=_pack(poll), card_mean_square=_pack(card))


def moments(updates):
    """Input axes are update, accepted poll, monitor index and (busy percent, watts)."""
    check(len(updates) > 0, "empty profile")
    busy, power = (_moments(updates, channel) for channel in (0, 1))
    low = [sum(all(b < 50 for b, _ in row) for row in group) for group in updates]
    fraction = sum(Fraction(k, len(g)) for k, g in zip(low, updates, strict=True)) / len(low)
    return dict(busy=busy, power=power, all_below_50=_pack(fraction), low_polls=sum(low))


def decompose(raw, means, limit):
    """Translate the orthogonal decomposition into population variances and shares."""
    check(
        set(raw) == {"mean", "reading_square", "poll_mean_square", "card_mean_square"}
        and len(means) == CARDS,
        "incomplete moments",
    )
    mean = _unpack(raw["mean"])
    total = _unpack(raw["reading_square"]) - mean**2
    time = _unpack(raw["poll_mean_square"]) - mean**2
    card = _unpack(raw["card_mean_square"]) - mean**2
    residual = total - card - time
    check(
        0 <= mean <= limit and 0 <= total <= mean * (limit - mean)
        and min(card, time, residual) >= 0,
        "inconsistent weighted moments",
    )
    # These two moments are recoverable from published card means up to rounding.
    avg = fmean(means)
    check(
        abs(float(mean) - avg) <= 1e-10
        and abs(float(card) - fmean((v - avg) ** 2 for v in means)) <= 1e-8,
        "card means disagree with published data",
    )
    parts = dict(persistent_card=card, common_time=time, residual=residual)
    return dict(
        mean=float(mean),
        min_card_mean=min(means),
        max_card_mean=max(means),
        card_mean_range=max(means) - min(means),
        total_variance=float(total),
        variance={k: float(v) for k, v in parts.items()},
        share={k: float(v / total) if total else None for k, v in parts.items()},
    )
