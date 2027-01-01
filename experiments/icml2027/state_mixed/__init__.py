"""Synchronized worker seconds for a conditional four-student finalist phase."""

from fractions import Fraction as F
from math import ceil

import state_admission as admission
import state_corridor as corridor
from diagnostic_summary import REQUIRED, WORK, require

SECONDS = 450  # Worker seconds per H100-hour on eight H100s.
BUDGET = 50692  # Exact finalist room in these units.
SLACK = 45
LAST = 300 * 60 + SLACK
N = 2**30
POSITIONS = (120 * WORK, 392 * WORK, 120 * WORK * 2, 136 * WORK * 2)
ZERO = tuple((F(p), 0) for p in POSITIONS)
# (Variable positions including replay, fixed seconds). The model is historical.
EXAMPLE = tuple(
    (F(21, 20) * p + (F(21, 5) if i % 2 == 0 else 2) * (WORK if i < 2 else 2 * WORK), t)
    for i, (p, t) in enumerate(zip(POSITIONS, (570, 870, 870, 1410), strict=True))
)


def intervals(model, first, second):
    """Per-student charges and fit holds in seconds, or None for an invalid window."""
    rows = []
    for i, (v, t) in enumerate(model):
        rate = first if i < 2 else second
        require(type(rate) in (int, F) and rate > 0)
        cost = v / rate + t
        if i in (0, 2):
            hold = 180 if i == 0 else 300
        else:
            minutes = F(POSITIONS[i], 60) / rate
            hold = max(ceil(20 + F(21, 20) * minutes), ceil(cost / 60))
            if hold > ceil(45 + F(29, 20) * minutes):
                return None
        if hold > 2880 or cost > hold * 60:
            return None
        rows.append((cost, hold * 60))
    return rows


def peak(chains):
    """Schedule backwards, minimizing peak cumulative charge plus outstanding hold."""
    pending = [list(row) for row in chains]
    spent = sum(c for row in pending for c, _ in row)
    need = 0
    while pending:
        # A last interval adds its hold minus its charge to the final bill.
        # Moving a minimal-surplus chain end last cannot raise anyone else's peak.
        row = min(pending, key=lambda r: r[-1][1] - r[-1][0])
        cost, hold = row.pop()
        require(0 < cost <= hold)
        spent -= cost
        need = max(need, spent + hold + SLACK)
        if not row:
            pending.remove(row)
    return need


def floor_rate(work, seconds):
    return ceil(work / seconds) if seconds > 0 else None


def limits(model, d2=None, peers=None):
    """Fix D2 and optionally all other 131K rates. Leave every 262K rate free."""
    require(d2 is not None or peers is None)
    for x in (d2, peers):
        require(x is None or (type(x) in (F, int) and x > 0))
    first = (d2, peers, peers, peers)
    a = model[0][0] + model[1][0]
    b = model[2][0] + model[3][0]
    o, opening = model[2]
    free = first.count(None)
    # Remove all 131K fixed costs and any specified 131K variable costs.
    room = BUDGET - 4 * (model[0][1] + model[1][1]) - sum(a / q for q in first if q)
    after = room - 4 * (model[2][1] + model[3][1])
    bills = floor_rate(free * a + 4 * b, after)
    last_open = floor_rate(free * a + 3 * o, room - LAST - 3 * opening)
    out = dict(first=floor_rate(free * a, room - LAST) if free else None, bills=bills,
               second=floor_rate(4 * b, after), booking=None)
    if bills is None or last_open is None:
        return out

    def fits(q):
        chains = [intervals(model, r or q, q) for r in first]
        return None not in chains and peak(chains) <= BUDGET

    # An infeasible fixed opening or continuation rules out this booking model.
    if any(intervals(model, r, 1000000) is None for r in first if r):
        return out
    low = max(last_open, bills) - 1
    high = 2 * max(500000, low + 1)
    # A verified witness brackets the search. Never report a failed guess as infeasible.
    require(fits(high))
    while high - low > 1:
        mid = (low + high) // 2
        if fits(mid):
            high = mid
        else:
            low = mid
    require(fits(high) and not fits(high - 1))
    out["booking"] = high
    return out


def uniform():
    """Check the independent solver against both published equal-rate calculations."""
    admission.validate()
    rooms = corridor.balances()
    room = rooms["finalist"]
    require(room * SECONDS == BUDGET and admission.SLACK * SECONDS == SLACK
            and sum(POSITIONS[:2]) == sum(POSITIONS[2:]) == N)
    name = "illustrative"
    for stop, p, (v, t) in zip(admission.STOPS, POSITIONS, EXAMPLE, strict=True):
        require(corridor.terms(name, stop) == (p, v, t))
    ideal, sample = limits(ZERO), limits(EXAMPLE)
    require(ideal["first"] == REQUIRED and ideal["bills"] == ceil(8 * N / room / SECONDS)
            and ideal["booking"] == admission.rate_floor(4, room))
    require(sample["bills"] == corridor.bounds(4, name, rooms)["billed_rate"]
            and sample["booking"] == corridor.threshold(4, name, room))
    return ideal, sample
