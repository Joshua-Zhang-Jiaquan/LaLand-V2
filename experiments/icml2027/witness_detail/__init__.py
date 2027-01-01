"""Optional offline attribution for authenticated generated-device FP32 witnesses."""

from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np

from ._stream import RESULT, check, frames, pins, reader

__all__ = ["compare"]

_CHUNK = 1 << 18
_CATEGORIES = ("local", "preclip", "clipped", "weights", "moments")


def _norms(xx, yy, dd):
    return dict(
        reference_l2=math.sqrt(xx),
        current_l2=math.sqrt(yy),
        error_l2=math.sqrt(dd),
        relative_l2=math.sqrt(dd / xx) if xx else (None if dd else 0.0),
    )


def _failure(before, after, fraction, i):
    return {"absolute": abs(float(after[i]) - float(before[i])), "fraction": float(fraction[i])}


def _tensor(left, right, size):
    """Keep original elementwise arithmetic and work one bounded transfer at a time."""
    different = violations = 0
    absolute = fraction = xx = yy = dd = 0.0
    first = worst = first_error = worst_error = None
    for offset in range(0, size, _CHUNK):
        nbytes = 4 * min(_CHUNK, size - offset)
        before = np.frombuffer(left.take(nbytes), dtype="<f4")
        after = np.frombuffer(right.take(nbytes), dtype="<f4")
        check(np.isfinite(before).all() and np.isfinite(after).all(), "nonfinite witness")
        different += int(np.count_nonzero(before.view("<u4") != after.view("<u4")))
        delta = np.subtract(after, before, dtype=np.float64)
        np.abs(delta, out=delta)
        limit = np.empty_like(delta)
        # Use the same scratch for all squared sums before filling the additive bound.
        xx += float(np.square(before, out=limit, dtype=np.float64).sum())
        yy += float(np.square(after, out=limit, dtype=np.float64).sum())
        dd += float(np.square(delta, out=limit).sum())
        np.abs(before, out=limit, dtype=np.float64)
        limit *= 0.002
        limit += 1e-5
        absolute = max(absolute, float(delta.max()))
        failed = delta > limit
        count = int(np.count_nonzero(failed))
        violations += count
        delta /= limit
        peak = float(delta.max())
        if count:
            if first is None:
                i = int(failed.argmax())
                first, first_error = offset + i, _failure(before, after, delta, i)
            if worst is None or peak > fraction:
                # Break equal peaks by the first failing element in native order.
                delta[~failed] = 0.0
                i = int(delta.argmax())
                worst, worst_error = offset + i, _failure(before, after, delta, i)
        fraction = max(fraction, peak)
    return dict(
        elements=size,
        different_elements=different,
        violations=violations,
        first_failure=first,
        worst_failure=worst,
        first_error=first_error,
        worst_error=worst_error,
        exact=different == 0,
        passed=violations == 0,
        max_abs=absolute,
        max_fraction=fraction,
        **_norms(xx, yy, dd),
    ), (xx, yy, dd)


def _tag(name):
    if name is None:
        return None
    kind, sep, key = name.partition("/")
    if not sep:
        kind, key = "gradient", name
    token = sha256(b"witness-detail/name/v1\0" + key.encode("utf-8")).hexdigest()
    return dict(kind=kind, tensor_id=token)


@dataclass(frozen=True, repr=False)
class Report:
    """Private attributes contain labels, offsets and/or digests. Only public() redacts them."""

    comparison: dict
    details: dict
    summary: dict

    def public(self):
        return dict(
            self.summary,
            first_failure=_tag(self.summary["first_failure"]),
            worst_failure=_tag(self.summary["worst_failure"]),
        )


def compare(reference, current, *, category, expected, observed):
    """Replay files, binary readers or iterables of contiguous byte buffers.

    Pass the independently retained reference digest or inventory as expected.
    The observed inventory can also be the full native compare result. Authentication
    and shape failures raise. Valid numerical failures return a private Report.
    """
    check(type(category) is str and category in _CATEGORIES, "invalid witness category")
    pin = pins(expected, observed)
    observed = observed.copy()
    details, sums = {}, []
    with reader(reference) as left, reader(current) as right:
        for name, size in frames(left, right, observed, category):
            details[name], squared = _tensor(left, right, size)
            sums.append(squared)
        left.finish(pin)
        right.finish(observed["sha256"])

    values = details.values()
    failed = [name for name, item in details.items() if not item["passed"]]
    comparison = dict(
        reference=pin,
        sha256=observed["sha256"],
        tensors=len(details),
        elements=sum(d["elements"] for d in values),
        passed=not failed,
        exact=all(d["exact"] for d in values),
        max_abs=max(d["max_abs"] for d in values),
        max_fraction=max(d["max_fraction"] for d in values),
    )
    check(comparison["exact"] == (pin == comparison["sha256"]), "inconsistent byte equality")
    if observed.keys() == RESULT:
        check(
            all(type(observed[k]) is type(v) and observed[k] == v for k, v in comparison.items()),
            "original comparison mismatch",
        )
    summary = dict(
        category=category,
        **{k: v for k, v in comparison.items() if k not in ("sha256", "reference")},
        different_tensors=sum(not d["exact"] for d in values),
        different_elements=sum(d["different_elements"] for d in values),
        failed_tensors=len(failed),
        violations=sum(d["violations"] for d in values),
        first_failure=failed[0] if failed else None,
        worst_failure=max(failed, key=lambda k: details[k]["max_fraction"], default=None),
        **_norms(*(math.fsum(col) for col in zip(*sums, strict=True))),
    )
    return Report(comparison, details, summary)
