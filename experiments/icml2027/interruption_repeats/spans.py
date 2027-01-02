"""Retrospective exact-run labels for a completed target and one opening.

A label can depend on later target IDs. Compute it only after predictions
and selection are fixed. These labels must never enter prediction, routing,
model fitting, or held-out selection.
"""

from bisect import bisect_right

import numpy as np

__all__ = ("classify",)
_LEVELS = (0, 1, 2, 5, 17, 32)


def _validate(ids, size):
    if (type(ids) is not np.ndarray or ids.dtype != np.dtype("<u4")
            or ids.shape != (size,) or int(ids.max()) >= 248_070):
        raise ValueError("expected a complete uint32 token vector in the vocabulary")


def _runs(opening, target):
    """Extend each matching diagonal and propagate the best ending run backwards."""
    labels = np.zeros(len(target), np.uint8)
    # A full run can span all 256 target IDs. Column zero stays zero at
    # every step so the last opening token cannot wrap onto the first.
    prev = np.zeros(len(opening) + 1, np.uint16)
    curr = np.zeros_like(prev)
    for end, word in enumerate(target, 1):
        curr[1:] = (prev[:-1] + 1) * (opening == word)
        length = int(curr.max())
        if length:
            # Shorter runs ending here are nested in this one. Every covered
            # position lies in some subwindow of the chosen threshold length.
            level = _LEVELS[bisect_right(_LEVELS, length) - 1]
            span = labels[end-length:end]
            np.maximum(span, level, out=span)
        prev, curr = curr, prev
    return labels


def _windows(opening, target):
    """Independent exact byte windows, stepping only at token boundaries."""
    source, query = opening.tobytes(), target.tobytes()
    labels = np.zeros(len(target), np.uint8)
    for length in _LEVELS[1:]:
        width = 4 * length
        seen = {source[i:i+width] for i in range(0, len(source)-width+1, 4)}
        for start in range(len(target)-length+1):
            i = 4 * start
            if query[i:i+width] in seen:
                labels[start:start+length] = length
    return labels


def classify(opening, target):
    """Return the largest matching threshold covering each of 256 target IDs.

    Each run is consecutive and wholly inside its respective vector. Return
    actual uint8 thresholds 0, 1, 2, 5, 17 or 32, including interior positions.
    """
    _validate(opening, 12_288)
    _validate(target, 256)
    result = _runs(opening, target)
    if not np.array_equal(result, _windows(opening, target)):
        raise RuntimeError("shared-run classification disagreement")
    return result
