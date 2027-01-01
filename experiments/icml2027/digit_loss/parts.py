"""Decompose the first-token loss and first mismatch of one four-prompt family."""

from math import exp, fsum, isclose, isfinite, log1p
from sys import float_info

_VOCAB = 248070
_TOL = 1e-5


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _token(x):
    return type(x) is int and 0 <= x < _VOCAB


def _validate(row, digits):
    _check(
        type(row) is dict
        and set(row) == {"generated", "digits", "pages"}
        and all(type(x) is list for x in row.values()),
        "expected one mode record",
    )
    output, logs, pages = row["generated"], row["digits"], row["pages"]
    _check(len(output) == 3 and all(map(_token, output)), "invalid greedy sequence")
    _check(
        len(logs) == 10
        and all(type(x) in (float, int) and -float_info.max <= x <= 0 for x in logs),
        "invalid digit log probabilities",
    )
    _check(
        len(pages) == 2
        and all(type(p) is int for p in pages)
        and (
            pages == [-1, -1]
            or (
                0 <= min(pages) <= max(pages) < (524288 - 32) // 16 - 1
                and pages[0] != pages[1]
            )
        ),
        "invalid page pair",
    )
    mass = fsum(map(exp, logs))
    best = max(logs)
    if output[0] in digits:
        _check(
            logs[digits.index(output[0])] == best
            and mass + (_VOCAB - 10) * exp(best) >= 1 - _TOL,
            "impossible digit winner",
        )
    else:
        mass += exp(best)
    _check(mass <= 1 + _TOL, "excess probability mass")


def _split(logs):
    """Return maximum and residual separately to retain ties even near −1e300."""
    best = max(logs)
    k = logs.index(best)
    return best, log1p(fsum(exp(x - best) for i, x in enumerate(logs) if i != k))


def _hit(logs, target):
    return 1.0 / logs.count(target) if target == max(logs) else 0.0


def measure(labels, predictions, digits):
    """Return aggregate counts, top-one credits out of four and mean NLLs in nats.

    The three NLLs cover digit membership, family membership given a digit and
    truth given a family digit. Preserve the original normalization tolerance.
    A rounded mass just above one can give a slightly negative digit_nll. The
    caller verifies prompt-specific page bounds, mode and cross-mode identity.
    """
    _check(
        type(digits) is tuple
        and len(digits) == 10
        and all(map(_token, digits))
        and len(set(digits)) == 10,
        "expected ten distinct digit IDs",
    )
    _check(
        type(labels) in (tuple, list)
        and len(labels) == 4
        and all(
            type(y) is tuple
            and len(y) == 3
            and all(_token(t) and t in digits for t in y)
            for y in labels
        )
        and len({y[0] for y in labels}) == 4,
        "invalid family labels",
    )
    _check(
        type(predictions) in (tuple, list) and len(predictions) == 4,
        "incomplete family",
    )
    for row in predictions:
        _validate(row, digits)
    _check(len({r["pages"] == [-1, -1] for r in predictions}) == 1, "mixed page modes")

    counts = {
        f"{kind}_{i}": 0
        for i in (1, 2, 3)
        for kind in ("wrong", "non_digit", "wrong_digit")
    }
    counts["exact"] = 0
    choices = tuple(digits.index(y[0]) for y in labels)
    scores = []
    for y, row in zip(labels, predictions, strict=True):
        for i, (token, truth) in enumerate(zip(row["generated"], y, strict=True), 1):
            if token != truth:
                counts[f"wrong_{i}"] += 1
                kind = "wrong_digit" if token in digits else "non_digit"
                counts[f"{kind}_{i}"] += 1
                break
        else:
            counts["exact"] += 1

        logs = tuple(map(float, row["digits"]))
        correct = logs[digits.index(y[0])]
        four = tuple(logs[i] for i in choices)
        rest = tuple(v for i, v in enumerate(logs) if i not in choices)
        d, d_tail = _split(logs)
        f, f_tail = _split(four)
        r, r_tail = _split(rest)
        # -log P(four | digit) = softplus(log mass(rest) - log mass(four)).
        odds = (r - f) + (r_tail - f_tail)
        terms = (
            -d - d_tail,
            max(odds, 0.0) + log1p(exp(-abs(odds))),
            (f - correct) + f_tail,
        )
        _check(
            all(map(isfinite, terms))
            and isclose(fsum(terms), -correct, rel_tol=1e-12, abs_tol=1e-12),
            "inconsistent NLL split",
        )
        scores.append((_hit(logs, correct), _hit(four, correct), -correct, *terms))

    keys = (
        "digit_choice",
        "choice",
        "first_nll",
        "digit_nll",
        "family_nll",
        "correct_nll",
    )
    for i, (key, values) in enumerate(
        zip(keys, zip(*scores, strict=True), strict=True)
    ):
        counts[key] = fsum(values) if i < 2 else fsum(v / 4 for v in values)
    return counts
