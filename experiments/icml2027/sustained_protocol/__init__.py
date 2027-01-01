"""Offline feasibility analysis of one disposable, candidate-only CUDA trace.

Only runs with a verified two-step numerical reference may supply a rate.
The values describe generated updates and do not qualify the student.
"""

from hashlib import sha256
import json
from math import cos, fsum, isclose, isfinite, pi
from pathlib import Path

from generated_device import verify_result as reference
from state_measure import _memory, _peaks
from sustained_rate import summarize, phases

_ROWS = "6b24287f022221e66301ad0cf9dae956a50eab6fa850718d6ff7fed972001a72"
_START = 10882
_WIDTH, _WORLD, _BATCH = 131072, 8, 16
_BASE = {
    k: v for k, v in reference._FIXED.items()
    if k not in ("version", "optimizer_counts", "steps")
}
_FIXED = dict(_BASE, version="sustained-step-v1", mode="state_device")
_fields = reference._fields
_check = reference._check
_same = reference._same
_matches = reference._matches


def commits():
    raw = Path(__file__).with_name("rows.json").read_bytes()
    _check(sha256(raw).hexdigest() == _ROWS, "changed row inventory")
    values = reference._array(json.loads(raw), 120)
    _check(len(set(values)) == 120, "reused generated inputs")
    for step, pin in reference._DATA.items():
        _check(values[step - _START - 1] == pin, "reference rows disagree")
    return values


def _lr(count):
    tokens = 6778774528 + count * _WIDTH * _BATCH
    t = (tokens - 2**25) / (10**10 - 2**25)
    return 0.0003 * (0.55 + 0.45 * cos(pi * t))


def _metrics(metrics, count):
    geometry = dict(width=_WIDTH, batch=_BATCH, answer_count=256, packed=None)
    _fields(metrics, [*geometry, "lr", *reference._SCORES])
    _matches(metrics, geometry)
    _check(
        all(type(metrics[k]) is float and isfinite(metrics[k]) and metrics[k] >= 0
            for k in (*reference._SCORES, "lr"))
        and isclose(metrics["lr"], _lr(count), rel_tol=1e-14)
        and metrics["grad"] > 0 and metrics["state_loss"] > 0 and metrics["router"] == 0
        and isclose(metrics["objective"], 0.95 * metrics["denoise"]
                    + 0.05 * metrics["answers"] + 0.01 * metrics["state_loss"],
                    rel_tol=1e-12),
        "invalid generated loss, learning rate or gradient",
    )


def _state(state, count):
    _fields(state, ("count", "trainable", "groups", "clipped", "moments", "weights"))
    _matches(state, dict(count=count, trainable=237))
    reference._pin(state["groups"])
    for key, inventory in (
        ("weights", reference._WEIGHTS), ("moments", reference._MOMENTS),
        ("clipped", reference._GRAD),
    ):
        reference._inventory(state[key], inventory)


def _timing(update, capacity, previous):
    readings, seconds = [], []
    for i, rank in enumerate(reference._array(update["workers"], _WORLD)):
        _fields(rank, ("rank", "seconds", "capacity", "memory"))
        _matches(rank, dict(rank=i, capacity=capacity))
        t = rank["seconds"]
        _check(type(t) is float and isfinite(t) and t > 0, "invalid worker time")
        seconds.append(t)
        readings.append(_memory(rank, capacity))
    t, mark = max(seconds), update["elapsed_ns"]
    rate = update["throughput"]
    _check(
        _same(t, update["seconds"])
        and type(mark) is int and previous < mark < 2**63
        and mark - previous + 1 >= t * 1e9
        and type(rate) is float and isclose(rate, _WIDTH * _BATCH / t, rel_tol=1e-14),
        "inconsistent slowest rank, update rate or worker mark",
    )
    return readings


def _lifetimes(report, final_mark, elapsed):
    starts, ends, lifetimes = [], [], []
    for t in reference._array(report["workers"], _WORLD):
        _fields(t, ("start_ns", "end_ns", "duration_ns"))
        start, end, duration = (t[k] for k in ("start_ns", "end_ns", "duration_ns"))
        _check(
            all(type(x) is int and 0 < x < 2**63 for x in (start, end, duration))
            and end > start and abs(end - start - duration) < 2_000_000_000,
            "invalid clock record",
        )
        starts.append(start)
        ends.append(end)
        lifetimes.append(duration)
    overlap = min(ends) - max(starts)
    _check(
        lifetimes[0] >= final_mark and elapsed * 1e9 <= min(lifetimes) + 120
        and overlap > 0 and elapsed * 1e9 <= overlap + 2_000_000_120,
        "inconsistent worker lifetimes",
    )
    return max(lifetimes) / 1e9


def _replay_match(update, prior):
    return dict(
        state=_same(update["state"], {k: v for k, v in prior["state"].items() if k != "preclip"}),
        metrics=_same(update["metrics"], prior["metrics"]),
    )


def prefix_issues(arithmetic, observed, count):
    """Compare a rank's setup or completed update with a preverified arithmetic run."""
    _check(type(count) is int and count in (0, 1, 2), "invalid warmup prefix")
    if count == 0:
        return tuple(k for k in ("initial", "torch", "allocation", "settings")
                     if not _same(observed[k], arithmetic[k]))
    earlier = arithmetic["updates"]["c" + str(count)]
    same = _replay_match(observed, earlier)
    same.update(
        step=_same(observed["step"], _START + count),
        count=_same(observed["count"], count),
        data=_same(observed["data"], earlier["identity"]["data"]),
    )
    return tuple(k for k, agrees in same.items() if not agrees)


def prefix_check(arithmetic, observed, count, gather):
    # The raw records were validated in basis(). A healthy peer still stops
    # when any rank cannot match this reference. No per-case data are gathered.
    try:
        local = prefix_issues(arithmetic, observed, count)
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError):
        local = ("invalid",)
    votes = gather(local)
    if len(votes) != _WORLD or any(v != () for v in votes):
        issues = [(i, x) for i, x in enumerate(votes) if x != ()]
        raise RuntimeError(f"arithmetic mismatch at warmup {count}, ranks and fields {issues}")


def _compare(report, arithmetic):
    proof = reference.validate(arithmetic)
    _check(proof["passed"], "D2 arithmetic did not pass")
    _fields(report, [*_FIXED, "torch", "initial", "allocation", "updates", "workers"])
    _matches(report, _FIXED)
    _matches(report, {k: arithmetic[k] for k in ("initial", "torch", "allocation")})
    initial = report["initial"]["initial"]
    groups = {initial["groups"]}
    weights = {initial["weights"]["sha256"]}
    moment_pins, grad_pins = set(), set()
    exact = []
    seconds, marks, readings = [], [], []
    previous = 0
    updates = reference._array(report["updates"], 120)
    for i, (u, data) in enumerate(zip(updates, commits(), strict=True), start=1):
        _fields(u, "step count data metrics seconds throughput elapsed_ns workers state sections".split())
        _matches(u, dict(step=_START + i, count=i, data=data))
        _metrics(u["metrics"], i)
        readings.extend(_timing(u, report["allocation"]["capacity"], previous))
        previous = u["elapsed_ns"]
        seconds.append(u["seconds"])
        marks.append(previous / 1e9)
        state = u["state"]
        if i not in (1, 2, 120):
            _check(state is None, "unexpected update snapshot")
            continue
        _state(state, i)
        groups.add(state["groups"])
        weights.add(state["weights"]["sha256"])
        moment_pins.add(state["moments"]["sha256"])
        grad_pins.add(state["clipped"]["sha256"])
        if i in (1, 2):
            prior = arithmetic["updates"]["c" + str(i)]
            _check(state["groups"] == prior["state"]["groups"], "changed optimizer binding")
            exact.append(_replay_match(u, prior))
    _check(len(groups) == len(weights) == 4 and len(moment_pins) == len(grad_pins) == 3,
           "unchanged state, optimizer group or gradient")
    lifetime = _lifetimes(report, previous, fsum(seconds))
    memory = _peaks(readings)
    cap_ok = memory["max_reserved_fraction"] <= 0.947 and memory["peak_board_fraction"] < 0.968
    replay_ok = all(z["state"] and z["metrics"] for z in exact)
    return dict(
        version="sustained-summary-v1", mode="state_device", arm="D2", seed=42,
        synthetic=True, approved=False, credit_hours=0,
        width=_WIDTH, total_positions=len(updates) * _WIDTH * _BATCH,
        memory=memory, measured_memory=_peaks(readings[20 * _WORLD:]),
        cap_passed=cap_ok, first_two=exact,
        matches_arithmetic=replay_ok, usable_for_feasibility=cap_ok and replay_ok,
        max_worker_seconds=lifetime, rates=summarize(seconds, marks),
        warmup_sections=phases.summarize(updates),
    )


def validate(report, arithmetic):
    """Inputs are separately authenticated JSON objects, not worker class instances."""
    try:
        return _compare(report, arithmetic)
    except (KeyError, TypeError, IndexError, ArithmeticError) as exc:
        raise ValueError("malformed generated rate or reference") from exc
