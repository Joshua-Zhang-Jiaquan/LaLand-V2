"""Offline verification of the complete generated-device-v1 CUDA report.

The caller authenticates the original report. This check links the recorded
witnesses. It cannot recover elementwise errors from hashes, establish physical
device identity, or prove a restore independently of the worker's observations.
"""

from copy import deepcopy
import math
import re

from state_measure import _peaks
from .telemetry import _memory, summarize

__all__ = ["validate"]

_NAMES = ("n1", "n2", "nr", "c1", "c2", "cr")
_PAIRS = (("nr", "n2"), ("c1", "n1"), ("c2", "n2"), ("cr", "n2"), ("cr", "c2"))
_STEPS = [10883, 10884, 10884] * 2
_DATA = {
    10883: "47725158446f985f2481a2ca91d0c854615da2d0a557fbe9d62495db1287a035",
    10884: "4338cad279f277835c089fc6f9f768ee08ea51d4bb999e7952a47132b9c27484",
}
_LR = {10883: 9.373964153953678e-05, 10884: 9.366386008777139e-05}
_FIXED = dict(
    version="generated-device-v1",
    synthetic=True,
    approved=False,
    credit_hours=0,
    backend="nccl",
    world=8,
    width=131072,
    arm="D2",
    seed=42,
    teacher_seed=42,
    teacher_source="fresh",
    optimizer_counts=[1, 2, 2] * 2,
    steps=_STEPS,
    settings="a0d24632380089a8d2c4523ba7c4628bafcc63795397b4c8cb91bdf4aa166f19",
)
_SCORES = "denoise answers router state_loss background objective grad".split()
_LIMITS = "passed exact max_abs max_fraction".split()
_GRAD = (237, 200_527_043)
_WEIGHTS = (237 + 3 + 1, 200_693_443 + 640 * 160)  # include frozen tensors and target basis
_MOMENTS = (3 * 237, 2 * 200_527_043 + 237)  # two moments plus scalar step counters


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _fields(d, keys):
    _check(type(d) is dict and d.keys() == set(keys), "unexpected report fields")


def _same(x, y):
    if type(x) is not type(y):
        return False
    if type(x) is dict:
        return x.keys() == y.keys() and all(_same(x[k], y[k]) for k in y)
    if type(x) is list:
        return len(x) == len(y) and all(_same(a, b) for a, b in zip(x, y, strict=True))
    return x == y


def _matches(d, expected):
    _check(all(_same(d[k], v) for k, v in expected.items()), "changed report values")


def _pin(x):
    _check(type(x) is str and re.fullmatch("[a-f0-9]{64}", x), "missing or invalid fingerprint")
    return x


def _array(rows, n):
    _check(type(rows) is list and len(rows) == n, "incomplete roster")
    return rows


def _inventory(d, counts):
    _fields(d, ("sha256", "tensors", "elements"))
    _matches(d, dict(tensors=counts[0], elements=counts[1]))
    return _pin(d["sha256"])


def _state(d, count):
    _fields(
        d,
        "count groups trainable weights moments".split()
        + (["preclip", "clipped"] if count else []),
    )
    _matches(d, dict(count=count, trainable=237))
    _pin(d["groups"])
    _inventory(d["weights"], _WEIGHTS)
    if count:
        _inventory(d["moments"], _MOMENTS)
        for key in ("preclip", "clipped"):
            _inventory(d[key], _GRAD)
    else:
        _check(d["moments"] is None, "fresh optimizer has moments")


def _record(d, step):
    _fields(d, ("identity", "metrics", "local", "state"))
    count = step - 10882
    _state(d["state"], count)
    local = [_inventory(item, _GRAD) for item in _array(d["local"], 8)]
    _check(len(set(local)) == 8, "duplicate unsynchronized gradients")
    identity = d["identity"]
    _fields(identity, ("step", "data", "inputs", "groups", "count"))
    _matches(identity, dict(step=step, count=count, data=_DATA[step], groups=d["state"]["groups"]))
    inputs = set()
    for rank, pair in enumerate(_array(identity["inputs"], 8)):
        for slot, row in enumerate(_array(pair, 2)):
            index = rank + slot * 8
            _fields(row, ("index", "seed", "sync", "inputs"))
            _matches(row, dict(index=index, seed=42 + step * 64 + index, sync=bool(slot)))
            inputs.add(_pin(row["inputs"]))
    _check(len(inputs) == 16, "duplicated row or teacher inputs")
    metrics = d["metrics"]
    geometry = dict(width=131072, batch=16, answer_count=256, packed=None, lr=_LR[step])
    _fields(metrics, [*geometry, *_SCORES])
    _matches(metrics, geometry)
    _check(
        all(
            type(metrics[k]) is float and math.isfinite(metrics[k]) and metrics[k] >= 0
            for k in _SCORES
        )
        and metrics["grad"] > 0
        and metrics["state_loss"] > 0
        and metrics["router"] == 0
        and math.isclose(
            metrics["objective"],
            0.95 * metrics["denoise"] + 0.05 * metrics["answers"] + 0.01 * metrics["state_loss"],
            rel_tol=1e-12,
        ),
        "invalid generated objective",
    )
    return inputs


def _merge(bounds):
    return dict(
        exact=all(d["exact"] for d in bounds),
        passed=all(d["passed"] for d in bounds),
        max_abs=max(d["max_abs"] for d in bounds),
        max_fraction=max(d["max_fraction"] for d in bounds),
    )


def _comparison(d, current, previous):
    _fields(d, [*_LIMITS, "scalars", "tensors"])
    _check(_same(current["identity"], previous["identity"]), "changed paired identity")
    x, y = current["metrics"], previous["metrics"]
    pairs = [(x[k], y[k]) for k in _SCORES]
    scalars = dict(
        exact=x == y,
        passed=all(math.isclose(a, b, rel_tol=0.002, abs_tol=1e-5) for a, b in pairs),
        max_abs=max(abs(a - b) for a, b in pairs),
        max_fraction=max(abs(a - b) / max(1e-5, 0.002 * max(abs(a), abs(b))) for a, b in pairs),
    )
    _check(_same(d["scalars"], scalars), "inconsistent scalar differences")
    t = d["tensors"]
    _fields(t, _LIMITS)
    absolute, fraction = t["max_abs"], t["max_fraction"]
    exact = all(current[k] == previous[k] for k in ("local", "state"))
    largest = float.fromhex("0x1.fffffep127")
    # A different signed zero can give zero numerical error with unequal hashes.
    _check(
        all(type(v) is float and math.isfinite(v) and v >= 0 for v in (absolute, fraction))
        and (absolute == 0 or 2**-149 <= absolute <= 2 * largest)
        and absolute / (1e-5 + 0.002 * largest) <= fraction <= absolute / 1e-5
        and (not exact or absolute == 0)
        and t["exact"] is exact
        and t["passed"] is (fraction <= 1),
        "inconsistent FP32 witness bounds",
    )
    merged = _merge([scalars, t])
    _matches(d, merged)
    _check(merged["exact"] is (current == previous), "inconsistent paired identity")


def _replays(updates, comparisons):
    _fields(comparisons, (f"{a}_vs_{b}" for a, b in _PAIRS))
    for a, b in _PAIRS:
        _comparison(comparisons[f"{a}_vs_{b}"], updates[a], updates[b])
    # These three distances are measured on exactly the same coordinates.
    triple = [comparisons[k]["tensors"] for k in ("c2_vs_n2", "cr_vs_n2", "cr_vs_c2")]
    small, middle, big = sorted(t["max_abs"] for t in triple)
    _check(big <= math.nextafter(small + middle, math.inf), "impossible restart distances")
    if triple[0]["exact"]:
        _check(triple[1] == triple[2], "identical reference gave different bounds")
    if triple[2]["exact"]:
        _check(triple[0] == triple[1], "identical replay gave different bounds")
    if triple[1]["exact"]:
        _check(triple[0]["max_abs"] == triple[2]["max_abs"], "inconsistent reverse error")


def _observations(report):
    allocation = report["allocation"]
    _fields(allocation, ("model", "count", "capacity", "allocator"))
    _matches(allocation, dict(count=8, allocator=0.947))
    _check(
        type(allocation["model"]) is str
        and allocation["model"].startswith("NVIDIA H100")
        and type(allocation["capacity"]) is int,
        "not an H100 allocation",
    )
    events, readings = {}, []
    for name, event in zip(_NAMES, _array(report["instrumented"], 6), strict=True):
        _fields(event, ("name", "rows", "peaks"))
        _check(event["name"] == name, "wrong execution order")
        rows = event["rows"]
        peaks = summarize(rows, event["peaks"]["seconds"])
        _check(
            _same(peaks, event["peaks"])
            and peaks["passed"]
            and all(r["total"] == allocation["capacity"] for r in rows),
            "impossible completed memory record",
        )
        readings.extend(_memory(r) for r in rows)
        events[name] = peaks
    workers = _array(report["workers"], 8)
    for worker in workers:
        _fields(worker, ("start_ns", "end_ns", "duration_ns"))
        a, b, d = (worker[k] for k in ("start_ns", "end_ns", "duration_ns"))
        _check(
            all(type(v) is int and 0 < v < 2**63 for v in (a, b, d))
            and b > a
            and abs(b - a - d) < 2 * 10**9,
            "invalid worker clock",
        )
    # Each MAX reduction completes before the next barrier. Allow 1 ns per event
    # as in Clock.mark and the original two-second wall/monotonic agreement.
    elapsed = math.fsum(p["seconds"] for p in events.values()) * 1e9
    durations = [w["duration_ns"] for w in workers]
    overlap = min(w["end_ns"] for w in workers) - max(w["start_ns"] for w in workers)
    _check(
        elapsed <= min(durations) + 6 and overlap > 0 and elapsed <= overlap + 2e9 + 6,
        "worker lifetimes cannot cover the six updates",
    )
    return events, _peaks(readings), max(durations) / 1e9


def _validate(report):
    _fields(
        report,
        [
            *_FIXED,
            "torch",
            "passed",
            "exact",
            "initial",
            "updates",
            "comparisons",
            "instrumented",
            "workers",
            "allocation",
        ],
    )
    _matches(report, _FIXED)
    _check(
        type(report["torch"]) is str
        and re.fullmatch(r"[0-9]+\.[0-9]+[a-zA-Z0-9_.+-]*", report["torch"]),
        "invalid runtime version",
    )
    start = report["initial"]
    _fields(start, ("initial", "teacher"))
    _pin(start["teacher"])
    initial = start["initial"]
    _state(initial, 0)
    updates = report["updates"]
    _fields(updates, _NAMES)
    inputs = [_record(updates[k], step) for k, step in zip(_NAMES, _STEPS, strict=True)]
    _check(inputs[0].isdisjoint(inputs[1]), "reused rows between steps")
    first, second = updates["n1"]["state"], updates["n2"]["state"]
    _check(
        len({d["groups"] for d in (initial, first, second)}) == 3,
        "unchanged group binding across distinct learning rates",
    )
    for mode in ("n", "c"):
        for suffix in ("2", "r"):
            one = updates[mode + "1"]["state"]
            two = updates[mode + suffix]["state"]
            _check(
                len({d["weights"]["sha256"] for d in (initial, one, two)}) == 3
                and one["moments"] != two["moments"],
                "unchanged update or AdamW counters",
            )
    comparisons = report["comparisons"]
    _replays(updates, comparisons)
    bounds = _merge(comparisons.values())
    _matches(report, {k: bounds[k] for k in ("exact", "passed")})
    events, memory, worker_seconds = _observations(report)
    return dict(
        version="generated-device-summary-v1",
        synthetic=True,
        approved=False,
        arm="D2",
        width=131072,
        world=8,
        batch=16,
        seed=42,
        teacher_seed=42,
        teacher_source="fresh",
        **bounds,
        tensors=_merge([d["tensors"] for d in comparisons.values()]),
        scalars=_merge([d["scalars"] for d in comparisons.values()]),
        comparisons=deepcopy(comparisons),
        updates={
            k: dict(
                step=step,
                count=step - 10882,
                data=_DATA[step],
                metrics=deepcopy(updates[k]["metrics"]),
                peaks=events[k],
            )
            for k, step in zip(_NAMES, _STEPS, strict=True)
        },
        memory=memory,
        max_worker_seconds=worker_seconds,
    )


def validate(report):
    """Check the raw CUDA report. Preserve valid negative results in the public aggregate."""
    try:
        return _validate(report)
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed generated diagnostic") from exc
