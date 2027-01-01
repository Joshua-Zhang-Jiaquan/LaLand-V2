"""Offline bounds for a 10B-position student roster. Internal time is worker seconds."""

from fractions import Fraction as F
from functools import lru_cache
from math import ceil, floor
from types import MappingProxyType
from typing import NamedTuple

import graph_account
from diagnostic_account import STUDIES
from efficiency_v4.cost import CARDS, FLOOR, STAGES, check
from qr7_account import current
from stable_account import _load
from state_corridor import SEC, first, minutes
from state_mixed import BUDGET, LAST, N, SLACK, floor_rate, peak
from width_forecast import CASES

SCENARIOS = ("optimizer_only", "illustrative", "higher_overhead")
OPEN = {65536: 150, 131072: 180, 262144: 300, 524288: 510}
ROSTERS = {2: "P1/P2", 3: "P1/P2/D2", 4: "P1/P2/D1/D2"}


@lru_cache(None)
def opening():
    """Reconcile the four prior charges and the single public QR7 commitment."""
    base = current()
    paid, *_ = graph_account._opening()
    rooms = {k: F(v["room"], CARDS * 1000) for k, v in base["phases"].items()}
    for key in ("diagnose", "campaign"):
        rooms[key] = F(paid[key]["room"], CARDS * 1000)
    reserve = paid["campaign"]["qr7_hold"]
    check(
        CARDS == 8 and SEC == 450 and FLOOR == 500 and SLACK == 45
        and rooms["finalist"] == BUDGET and LAST == 60 * OPEN[262144] + SLACK
        and rooms["campaign"] == sum(rooms[k] for k in base["phases"])
        and reserve == base["campaign"]["qr7_hold"] == 5510400000
        and base["campaign"]["original_hold"] == 0
        and paid["qr7_cards"] == 32 and paid["credit_ms"] == 0,
        "review the public budget or timing conventions",
    )
    rooms["qr7"] = F(reserve, CARDS * 1000)
    rooms["graph"] = sum(m * 60 for _, m in STUDIES)
    check(
        rooms["graph"] <= rooms["diagnose"]
        and sum(rooms[k] for k in ("screen", "finalist", "reserve"))
        <= rooms["campaign"] - rooms["graph"],
        "campaign room cannot support the independent phase bounds",
    )
    return MappingProxyType(rooms)


def previous_rate():
    """100 synchronized steps from the earlier generated diagnostic."""
    opening()
    data = _load(graph_account.ROOT / "stable_device/timing.json", graph_account.TIMING)
    s = data["summary"]
    check(s["usable_for_feasibility"] is True, "ineligible earlier timing")
    return F(100 * 16 * 131072) / F(str(s["rates"]["synchronized"]["seconds"]))


class Wave(NamedTuple):
    width: int
    probe: bool
    p: int
    v: F
    t: F
    saves: int
    text: int
    full: tuple


@lru_cache(None)
def waves(case):
    """Count fixed stops, omitting incremental costs for the floating 24-hour pin."""
    check(case in SCENARIOS, "unknown cost scenario")
    a = CASES[case]
    e, startup, save, text, full = map(
        lambda x: F(str(x)), (a.extra, a.startup, a.checkpoint, a.text, a.full)
    )
    pins = {128, 2048, 4096, 6144}
    result = []
    for s in STAGES:
        start = s.start
        for stop in (s.start + 119, s.end):
            probe = start == s.start
            points = {stop, *range(128 * ceil(F(start, 128)), stop + 1, 128)}
            ordinary = len(points - pins - {stop})
            lengths = [s.width] * (len(points) - ordinary)
            if stop in (8834, 10882, 11650):
                lengths.append(16384 if stop == 8834 else 131072)
            saves = len(points | ({start, start + 1} if probe else set()))
            p = s.positions(stop) - s.positions(start - 1)
            repeats = 2 * (start > 1) + F(11, 5) * probe
            v = p * (1 + e) + (repeats * s.width * s.batch if a.replay else 0)
            t = 60 * (
                startup + saves * save + (text * ordinary * s.width + full * sum(lengths)) / 131072
            )
            result.append(Wave(s.width, probe, p, v, t, saves, ordinary, tuple(lengths)))
            start = stop + 1
    check(
        [x.p + y.p for x, y in zip(result[::2], result[1::2])]
        == [4631290880, 2147483648, N, N, N],
        "changed curriculum",
    )
    return tuple(result)


def _book(w, rate, relaxed=False):
    charge = w.v / rate + w.t
    if w.probe:
        hold = OPEN.get(w.width, max(15, ceil(charge / 60)))
    else:
        hold = max(minutes(w.p, rate, False), ceil(charge / 60))
        if not relaxed and hold > minutes(w.p, rate, True):
            return None
    if hold > 2880 or charge > hold * 60:
        return None
    return charge, hold * 60


def _chains(n, group, rate, d2=None, relaxed=False):
    rows = []
    for i in range(n):
        row = []
        for w in group:
            r = d2 if d2 is not None and i == 0 and w.width == 131072 else rate
            pair = _book(w, r, relaxed)
            if pair is None:
                return None
            row.append(pair)
        rows.append(row)
    return rows


def _minimum(n, group, room, lower, d2=None):
    """Invert the monotone lower envelope. Verify the actual upper window separately."""
    if lower is None:
        return None
    if d2 is not None and any(_book(w, d2) is None for w in group[:2]):
        return None

    def fits(q, relaxed):
        chains = _chains(n, group, q, d2, relaxed)
        return chains is not None and peak(chains) <= room

    lo, hi = lower - 1, max(1_000_000, 2 * lower)
    check(fits(hi, True), "unbracketed rate")
    while hi - lo > 1:
        q = (hi + lo) // 2
        if fits(q, True):
            hi = q
        else:
            lo = q
    check(hi == 1 or not fits(hi - 1, True), "incorrect lower bound")
    # At high fixed cost the preferred minute ceiling can fall just below
    # the predicted bill. A strictly faster rate never raises that ceiling.
    # Jump to the least rate fitting today's ceiling, then check the new one.
    while not fits(hi, False):
        failed = [w for w in group if _book(w, hi) is None]
        check(failed and all(not w.probe for w in failed), "unexpected failed witness")
        previous = hi
        for w in failed:
            left = 60 * minutes(w.p, hi, True) - w.t
            if left <= 0:
                return None
            hi = max(hi, ceil(w.v / left))
        check(hi > previous, "stalled duration search")
    return hi


def _validate(n, d2):
    check(type(n) is int and n in ROSTERS, "unknown roster")
    check(d2 is None or (n > 2 and type(d2) in (int, F) and d2 > 0), "bad D2 rate or roster")


def middle(n, case, d2=None):
    """Hold D2 at the supplied 131K rate only. All remaining rates are free."""
    _validate(n, d2)
    group = waves(case)[4:8]
    a, b, c, d = group
    rate_work = a.v + b.v
    free = n if d2 is None else n - 1
    room = opening()["finalist"] - n * (a.t + b.t)
    if d2 is not None:
        room -= rate_work / d2
    prior = floor_rate(free * rate_work, room - LAST)
    bills = floor_rate(free * rate_work + n * (c.v + d.v), room - n * (c.t + d.t))
    last = floor_rate(free * rate_work + (n - 1) * c.v, room - LAST - (n - 1) * c.t)
    minimum = max(last, bills) if last is not None and bills is not None else None
    booking = _minimum(n, group, opening()["finalist"], minimum, d2)
    return dict(first=prior, bills=bills, booking=booking)


def _credit(n, group, room):
    available = room - n * sum(w.t for w in group)
    check(available > 0, "no phase room")
    return available / min(w.v / w.p for w in group)


def bounds(n, case):
    """Optimistic phase credit limits and integer throughput bounds."""
    _validate(n, None)
    rooms = opening()
    row = waves(case)
    short, mid, probe, tail = row[:4], row[4:8], row[8], row[9]
    screen = _credit(n, short, rooms["screen"])
    finalist = _credit(n, mid, rooms["finalist"])
    need = FLOOR * SEC - screen - finalist
    check(0 < need < rooms["reserve"], "review credit requirement")
    screen_floor = ceil(n * sum(w.p for w in short) / screen)
    screen_fit = _minimum(n, short, rooms["screen"], screen_floor)
    check(screen_fit is not None, "screen preferred duration unresolved")

    def upper(q):
        booking = min(2880, minutes(tail.p, q, True)) * 60
        return n * (F(probe.p, q) + max(0, booking - tail.t) * tail.p / tail.v)

    relaxed = rooms["screen"] / (1 + F(str(CASES[case].extra)))
    fixed_limit = (
        rooms["screen"] - (FLOOR * SEC - finalist - upper(57000)) * min(w.v / w.p for w in short)
    ) / (60 * n)
    return dict(
        fixed_limit=fixed_limit,
        screen=screen / SEC,
        finalist=finalist / SEC,
        need=need / SEC,
        early=screen_floor,
        early_fit=screen_fit,
        opening=ceil(probe.v / (OPEN[probe.width] * 60 - probe.t)),
        cushion=ceil(probe.v / (OPEN[probe.width] * 60 * F(10, 11) - probe.t)),
        mean_max=floor(n * N / need),
        profile_max=first(lambda q: upper(q) < need) - 1,
        loose=(relaxed + finalist + upper(57000)) / SEC,
        cap=(screen + finalist + upper(57000)) / SEC,
        round_max=floor(F(n * 10**10, FLOOR * SEC)),
    )
