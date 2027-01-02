"""Offline crossed-history loss check using direct prefix scans and integer products."""

from math import exp, isfinite, log

import numpy as np

__all__ = ["losses"]

_VOCAB = 248070
_WIDTH = 16384
_TARGETS = 256
_NUMERATORS = (0, 1, 16, 30)  # Four copy fractions in units of 1/32.


def _recent(prefix, width):
    """Find up to four complete key/observed-successor pairs, newest first."""
    stop = len(prefix) - width
    if stop <= 0:
        return ()
    # Each available start admits a successor strictly within the prefix.
    # Search each width from scratch, allowing overlapping keys.
    hits = prefix[:stop] == prefix[-width]
    for j in range(1, width):
        hits &= prefix[j : j + stop] == prefix[j - width]
    starts = np.flatnonzero(hits)[-4:][::-1]
    return tuple((p, int(prefix[p])) for p in (starts + width).tolist())


def _scan(prefix):
    """All positions are relative to the fixed left boundary of the crop."""
    exact = []
    for p, word in _recent(prefix, 4):
        length = 4
        while length < min(16, p) and prefix[p - length - 1] == prefix[-length - 1]:
            length += 1
        exact.append((p, word, length))
    if exact:
        return tuple(exact), ((), (), ())
    return (), tuple(_recent(prefix, width) for width in (1, 2, 3))


def _vote(row, groups, accepted):
    """Return the numerator and denominator of the copy vote for the observed ID."""
    if row:
        longest = max(length for _, _, length in row)
        ties = [word for _, word, length in row if length == longest]
        return ties.count(accepted), len(ties)

    num = den = 0
    for group in groups:
        if group:
            words = [word for _, word in group]
            count = words.count(accepted)
            if den == 0:
                num, den = count, len(words)
            else:
                types = len(set(words))
                # Pool n empirical votes with one earlier vote per distinct type.
                num, den = count * den + types * num, (len(words) + types) * den
    return num, den


def _step(weights, nll, num, den):
    """Mix the four experts for this target, then preserve their path likelihoods."""
    if not den:
        return nll
    if num:
        # Represent the FP64 native probability exactly as a ratio. Each
        # expert has the same denominator, which cancels in later updates.
        a, b = exp(-nll).as_integer_ratio()
        native, copy, scale = a * den, num * b, 32 * den * b
        offset = 0.0
    else:
        # Every expert pays the native NLL on a miss. Cancel that factor
        # before taking products, even when exp(-nll) would underflow.
        native, copy, scale = 1, 0, 32
        offset = nll
    before = sum(weights)
    updated = [
        w * ((32 - k) * native + k * copy) for w, k in zip(weights, _NUMERATORS, strict=True)
    ]
    loss = offset - log(sum(updated) / (scale * before))
    weights[:] = updated
    return loss


def losses(ids, native, history):
    """Return 256 calibrated target NLLs for one fixed 4K or 16K lookup history.

    ids is the complete 16K uint32 document. native supplies only this
    neural view's 256 pointer-inclusive float64 target losses in nats.
    The caller pairs each native trace with the same accepted suffix.
    """
    if type(history) is not int or history not in (4096, _WIDTH):
        raise ValueError("history must be 4096 or 16384 including the scored suffix")
    if not isinstance(ids, np.ndarray) or ids.shape != (_WIDTH,) or ids.dtype != np.uint32:
        raise ValueError("expected one 16384-ID uint32 document")
    native = np.asarray(native)
    if native.shape != (_TARGETS,) or native.dtype != np.float64:
        raise ValueError("expected 256 float64 native NLLs")
    if ids[:-_TARGETS].max() >= _VOCAB:
        raise ValueError("invalid prompt ID")

    view = ids[-history:]
    exact, short = [1] * 4, [1] * 4
    result = np.empty(_TARGETS, dtype=np.float64)
    for i, pos in enumerate(range(history - _TARGETS, history)):
        row, groups = _scan(view[:pos])
        # Only now consume the accepted ID and its own native score.
        y, nll = int(view[pos]), float(native[i])
        if y >= _VOCAB or not isfinite(nll) or nll < 0:
            raise ValueError("invalid accepted ID or native NLL")
        result[i] = _step(exact if row else short, nll, *_vote(row, groups, y))
    return result
