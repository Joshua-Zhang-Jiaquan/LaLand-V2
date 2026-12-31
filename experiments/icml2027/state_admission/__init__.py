"""Optimistic phase-capacity bound over all legal student admission orders."""

from fractions import Fraction as F
from functools import lru_cache
from math import ceil, isfinite

from phase_cost.curve import PROBES
from stage_outlook import TRIALS
from state_cost import CARDS, FLOOR, EXPOSURE

WIDTHS = (131072, 262144)
STOPS = (11002, 11394, 11514, 11650)
SLACK = F(1, 10)


def check(ok):
    if not ok:
        raise ValueError("invalid prospective phase calculation")


def validate():
    check(CARDS == 8 and FLOOR == 500)
    check(tuple(k for k in TRIALS if TRIALS[k]["phase"] == "finalist") == STOPS)
    for width, minutes, i in zip(WIDTHS, (180, 300), (0, 2), strict=True):
        first, tail = (TRIALS[k] for k in STOPS[i : i + 2])
        check(PROBES[width] == minutes and first["probe"] and not tail["probe"])
        check(first["width"] == tail["width"] == width)
        check(
            first["updates"] == 120
            and 16 * width * (120 + tail["updates"]) == EXPOSURE[width] == 2**30
        )
    check(sum(EXPOSURE.values()) == 10**10)


def costs(ceiling):
    """Return optimistic charges and bookings in exact H100-hours."""
    check(type(ceiling) is int and ceiling > 0)
    validate()
    result = []
    for stop in STOPS:
        wave = TRIALS[stop]
        tokens = wave["updates"] * 16 * wave["width"]
        minutes = F(tokens, 60 * ceiling)
        booked = (
            PROBES[wave["width"]] if wave["probe"] else ceil(20 + F(21, 20) * minutes)
        )
        if booked > 2880 or minutes > booked:
            return None
        result.append((minutes * CARDS / 60, F(booked * CARDS, 60)))
    return tuple(result)


def optimum(workers, intervals):
    """Peak bound and one interleaving, using 0-based interval IDs."""
    check(type(workers) is int and workers in (2, 4))
    check(len(intervals) == len(STOPS))
    check(all(type(c) is F and type(r) is F and 0 < c <= r for c, r in intervals))
    paid = [F(0)]
    for cost, _ in intervals:
        paid.append(paid[-1] + cost)

    @lru_cache(None)
    def best(done):
        if done[0] == len(intervals):
            return F(0), ()
        prior = sum(paid[p] for p in done)
        options = []
        for k in sorted(set(done) - {len(intervals)}):
            updated = list(done)
            updated[updated.index(k)] += 1
            later, order = best(tuple(sorted(updated)))
            need = SLACK + prior + intervals[k][1]
            options.append((max(need, later), (k,) + order))
        return min(options)

    peak, order = best((0,) * workers)
    return peak, order, best.cache_info().currsize


def replay(workers, intervals, order):
    """Reconstruct one labeled schedule to audit the anonymous-state optimum."""
    check(len(order) == workers * len(STOPS))
    current = [0] * workers
    spent = F(0)
    trace = []
    for i in order:
        check(type(i) is int and 0 <= i < len(STOPS) and i in current)
        j = current.index(i)
        charge, hold = intervals[i]
        trace.append((j, STOPS[i], spent + hold + SLACK))
        current[j] += 1
        spent += charge
    check(current == [len(STOPS)] * workers)
    return max(t[2] for t in trace), trace


def bound(workers, ceiling):
    check(type(workers) is int and workers in (2, 4))
    table = costs(ceiling)
    if table is None:
        return None
    peak, order, count = optimum(workers, table)
    verified, trace = replay(workers, table, order)
    check(verified == peak)
    return dict(peak=peak, order=order, states=count, trace=trace)


def rate_floor(workers, room):
    """Find the least integer ceiling under which this relaxation can fit."""
    check(type(workers) is int and workers in (2, 4))
    check(type(room) in (int, float, F) and isfinite(room))
    room = room if type(room) is F else F(str(room))
    if room <= SLACK + F(PROBES[262144] * CARDS, 60):
        return None

    def fits(rate):
        t = bound(workers, rate)
        return t is not None and t["peak"] <= room

    lower, upper = 0, 1
    while not fits(upper):
        lower, upper = upper, upper * 2
    while upper - lower > 1:
        mid = (upper + lower) // 2
        if fits(mid):
            upper = mid
        else:
            lower = mid
    check(fits(upper) and (upper == 1 or not fits(upper - 1)))
    return upper
