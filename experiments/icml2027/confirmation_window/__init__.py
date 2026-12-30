"""Offline sensitivity of a single projected cost target shared by the six 200M runs."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
import math
from struct import pack, unpack

SEEDS = ("42", "43", "44")
ROLES = ("candidate", "control")
LAST_SHORT = 11650
COUNT = 128
LIMIT = 2400


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _number(x):
    _require(type(x) in (int, float), "Expected a number")
    try:
        x = float(x)
    except OverflowError as exc:
        raise ValueError("Clock value out of range") from exc
    _require(math.isfinite(x), "Expected a finite number")
    return x


def _validate(clocks):
    _require(type(clocks) is dict and set(clocks) == set(SEEDS), "Expected seeds 42 through 44")
    arms = {}
    for seed in SEEDS:
        pair = clocks[seed]
        _require(type(pair) is dict and set(pair) == set(ROLES), "Expected a complete pair")
        for role in ROLES:
            row = pair[role]
            _require(type(row) is dict and set(row) == {"decisions", "records"}, "Invalid arm")
            d, r = row["decisions"], row["records"]
            _require(type(d) is list and len(d) == COUNT + 1, "Expected 129 decision times")
            _require(type(r) is list and len(r) == COUNT, "Expected 128 conditional record times")
            d, r = tuple(map(_number, d)), tuple(map(_number, r))
            _require(d[0] > 0 and all(a < b for a, b in pairwise(d)), "Unordered decision times")
            # Each r is a different hypothetical first pin, including its own development.
            _require(all(t <= s for t, s in zip(d[1:], r, strict=True)), "Record before decision")
            arms[seed, role] = d, r
    high = max(max(r) for _, r in arms.values())
    low = min(d[0] for d, _ in arms.values())
    _require(math.isfinite(6 * high) and math.isfinite(high / low), "Unrepresentable clock range")
    return arms


def _slot(arm, target, bands):
    decisions, records = arm
    i = bisect_left(decisions, target)
    if i == 0:
        return dict(status="earlier_width")
    if i > COUNT:
        return dict(status="unreached")
    # Every final-stage update consumes the same 16 rows of length 524288.
    return dict(
        status="524k",
        step=LAST_SHORT + i,
        positions=10**10 - (COUNT - i) * 16 * 524288,
        band=min(len(bands) - 2, bisect_right(bands, i / COUNT) - 1),
        decision=decisions[i],
        hours=records[i - 1],
    )


def _within(peak, target, tolerance):
    # Preserve the exact ratio comparison in confirmation.contract._crossing and
    # the additional upper bound in transfer_readiness.evidence._matched.
    return peak / target - 1 <= tolerance and peak <= target * (1 + tolerance) + 1e-12


def _inspect(arms, target, bands, tolerance):
    pairs = {}
    times = []
    for seed in SEEDS:
        pair = {role: _slot(arms[seed, role], target, bands) for role in ROLES}
        a, b = (pair[role] for role in ROLES)
        pair.update(same_band=False, relative_to_lower=None, matched_hours=False)
        if a["status"] == b["status"] == "524k":
            x, y = a["hours"], b["hours"]
            times.extend((x, y))
            gap = abs(x - y) / min(x, y)
            pair.update(
                same_band=a["band"] == b["band"],
                relative_to_lower=gap,
                matched_hours=gap <= tolerance + 1e-12,
            )
        pairs[seed] = pair
    complete = len(times) == 6
    peak = max(times) if complete else None
    floor = math.fsum(times) if complete else None
    within = complete and _within(peak, target, tolerance)
    timing = within and all(p["same_band"] and p["matched_hours"] for p in pairs.values())
    ceiling = 6 * target <= LIMIT
    return dict(
        hours=target,
        pairs=pairs,
        all_exposed_524k=complete,
        peak_record=peak,
        max_relative_overshoot=peak / target - 1 if complete else None,
        within_target=within,
        timing_match=timing,
        within_target_ceiling=ceiling,
        crossing_hours_floor=floor,
        passes_necessary_checks=timing and ceiling and floor <= LIMIT,
    )


def _first(after, through, peak, tolerance):
    """Lowest binary64 target in (after, through] that passes the frozen ratio test."""
    # All values are finite and positive, so their unsigned bit patterns are ordered.
    # Division by (1 + tolerance) can round to an endpoint the real check rejects.
    lo, hi = unpack(">QQ", pack(">dd", after, through))
    while hi - lo > 1:
        mid = (lo + hi) // 2
        (value,) = unpack(">d", pack(">Q", mid))
        if _within(peak, value, tolerance):
            hi = mid
        else:
            lo = mid
    return unpack(">d", pack(">Q", hi))[0]


def _append(windows, start, end):
    if windows and math.nextafter(windows[-1][1], math.inf) == start:
        windows[-1][1] = end
    else:
        windows.append([start, end])


def project(clocks, *, bands, tolerance=0.02, target=None):
    """Find inclusive binary64 target intervals. All times are projected trainer H100-hours."""
    arms = _validate(clocks)
    tolerance = _number(tolerance)
    _require(0 <= tolerance <= 0.02, "Tolerance must be between 0 and 0.02")
    _require(type(bands) is list and len(bands) >= 2, "Exposure bands required")
    bands = list(map(_number, bands))
    _require(
        bands[0] == 0 and bands[-1] == 1 and all(x < y for x, y in pairwise(bands)),
        "Bands must increase from 0 to 1",
    )
    if target is not None:
        target = _number(target)
        _require(target > 0, "Expected a positive target")

    lower = max(d[0] for d, _ in arms.values())
    upper = min(d[-1] for d, _ in arms.values())
    # Each first-crossing step, its exposure stratum and conditional record are
    # fixed on (previous, endpoint]. The upper endpoint minimizes overshoot.
    cuts = {v for d, _ in arms.values() for v in d[1:] if lower < v <= upper}
    if lower < LIMIT / 6 < upper:
        cuts.add(LIMIT / 6)
    timing, windows = [], []
    previous = lower
    for end in sorted(cuts):
        check = _inspect(arms, end, bands, tolerance)
        if check["timing_match"]:
            start = _first(previous, end, check["peak_record"], tolerance)
            _append(timing, start, end)
            if check["passes_necessary_checks"]:
                _append(windows, start, end)
        previous = end

    return dict(
        protocol="confirmation-window-v1",
        projection_only=True,
        clock="trainer_h100_hours",
        bands=bands,
        tolerance=tolerance,
        final_stage_after=lower,
        final_stage_through=upper,
        timing_windows=timing,
        phase_limit=LIMIT,
        target_ceiling=LIMIT / 6,
        necessary_windows=windows,
        target=None if target is None else _inspect(arms, target, bands, tolerance),
    )
