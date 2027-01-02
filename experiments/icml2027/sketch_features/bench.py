"""Generated-only parity and timing smoke test. A/B then B/A on one request."""

import json

import numpy as np

from confirmation_training.binding import bind
import sketch_clock as clock
from sketch_clock import rows
from sketch_clock.tests.generated import fixture
from . import propose, warm


def bound():
    warm()
    return bind(clock.measure, forecast=bind(rows.forecast, _propose=propose))


def _same(a, b):
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(value, b[k]) for k, value in a.items())
    return a == b


def check(a, b):
    """Every recorded non-clock field must agree with the original serial run."""
    for key in a.__dataclass_fields__:
        if key not in ("clocks", "zero_ticks") and not _same(getattr(a, key), getattr(b, key)):
            raise AssertionError("different serial outputs in " + key)


def _times(run):
    calls = run.calls["first_features"] + run.calls["second_features"]
    totals = run.totals
    return dict(feature_calls=calls, **{
        kind: dict(feature_ns=c["first_features"] + c["second_features"],
                   total_ns=totals[kind]) for kind, c in run.clocks.items()})


def main():
    fast = bound()
    args = fixture()[:-1]
    readers = {"baseline": clock.measure, "packed": fast}
    # Warm both full paths (including the index) before either timed pair.
    check(clock.measure(*args, "R"), fast(*args, "R"))
    pairs = []
    for order in (tuple(readers), tuple(reversed(readers))):
        runs = {name: readers[name](*args, "R") for name in order}
        check(runs["baseline"], runs["packed"])
        audit = clock.verify(runs["packed"], *args)
        pairs.append(dict(order=order, audit=audit, **{k: _times(v) for k, v in runs.items()}))
        del runs
    summary = {}
    for name in readers:
        count = sum(p[name]["feature_calls"] for p in pairs)
        total = sum(p[name]["thread"]["total_ns"] for p in pairs)
        features = sum(p[name]["thread"]["feature_ns"] for p in pairs)
        summary[name] = dict(thread_us_per_feature_call=features / count / 1e3,
                             thread_ms_per_request=total / len(pairs) / 1e6)
    print(json.dumps(dict(generated=True, mode="R", pairs=pairs, summary=summary),
                     allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
