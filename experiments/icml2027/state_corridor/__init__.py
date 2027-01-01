"""Conditional timing and credit bounds for a fresh 10B round. All rates per worker."""

from fractions import Fraction as F
from functools import lru_cache
from math import ceil, floor

from qr7_account import current
from stable_account import _opening
from stage_outlook import PROBES, TRIALS
from state_admission import STOPS, check, optimum, validate
from state_cost import CARDS, EXPOSURE, FLOOR
from width_forecast import CASES, ROLES, cost

SEC = 3600 // CARDS  # Worker seconds in one H100-hour
EARLY = EXPOSURE[16384] + EXPOSURE[65536]
LAST = (11770, 11778)
CASES_USED = ("illustrative", "higher_overhead")


def balances():
    """Apply only the pinned failed numerical attempt after the QR7 snapshot."""
    base = current()
    bill, *_ = _opening()
    rooms = {k: v["room"] for k, v in base["phases"].items()}
    rooms["campaign"] = base["campaign"]["room"]
    for key in ("campaign", "diagnose"):
        rooms[key] -= bill["charge_ms"]
        check(rooms[key] == bill[key]["room"])
    check(sum(v for k, v in rooms.items() if k != "campaign") == rooms["campaign"])
    check(bill["credit_ms"] == 0 and bill["qr7_cards"] == 32)
    rooms["diagnostic_cost"] = bill["charge_ms"]
    rooms["qr7_hold"] = base["campaign"]["qr7_hold"]
    return {k: F(v, 3_600_000) for k, v in rooms.items()}


@lru_cache(None)
def terms(case, stop):
    """Exact positions, variable work and fixed seconds for one historical-style wave."""
    check(case in CASES_USED)
    w = TRIALS[stop]
    z = cost(w, CASES[case], dict.fromkeys(ROLES, 1))
    v = F(round(10 * z["variable"]), 10)
    check(abs(z["variable"] - float(v)) < 1e-5 and int(z["fixed"]) == z["fixed"])
    return z["positions_per_reader"], v, int(z["fixed"])


def minutes(positions, rate, preferred):
    """The stage_outlook continuation window with exact rounding."""
    m = F(positions, 60) / rate
    return ceil(45 + F(29, 20) * m if preferred else 20 + F(21, 20) * m)


def middle(case, r131, r262, *, preferred=False, relaxed=False):
    """Return charge and booking pairs, or None if an interval does not fit."""
    rows = []
    for stop, rate in zip(STOPS, (r131, r131, r262, r262), strict=True):
        w = TRIALS[stop]
        p, v, t = terms(case, stop)
        seconds = v / rate + t
        if w["probe"]:
            hold = PROBES[w["width"]]
        else:
            hold = max(minutes(p, rate, preferred), ceil(seconds / 60))
            # Relax the upper window only for a monotone search, then verify the witness.
            if not relaxed and hold > minutes(p, rate, True):
                return None
        if hold > 2880 or seconds > hold * 60:
            return None
        rows.append((seconds / SEC, F(hold * 60, SEC)))
    return tuple(rows)


def first(predicate):
    """First passing positive integer for a monotone predicate in this study."""
    lo, hi = 0, 2_000_000
    check(predicate(hi))
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid
    return hi


def threshold(n, case, room, *, preferred=False, ratio=F(1), anchor=None):
    """Least integer 131K rate, or least 262K rate for a fixed 131K anchor."""
    def fits(rate, relaxed=True):
        rates = (rate, rate * ratio) if anchor is None else (anchor, rate)
        rows = middle(case, *rates, preferred=preferred, relaxed=relaxed)
        return rows is not None and optimum(n, rows)[0] <= room

    best = first(fits)
    check(fits(best, False))
    return best


def last_upper(case, q):
    """524K credit cap per student with opening and 100-step profile both at q."""
    p, _, _ = terms(case, LAST[0])
    tail, v, t = terms(case, LAST[1])
    seconds = min(2880, minutes(tail, q, True)) * 60
    return (F(p, q) + max(0, seconds - t) * tail / v) / SEC


def bounds(n, case, rooms, redo=0):
    """Necessary limits under the stated overhead assumptions, ignoring idle time."""
    validate()
    check(n in (2, 4) and 0 <= redo < rooms["finalist"])
    check(tuple(TRIALS) == STOPS + LAST and PROBES[524288] == 510)
    check([(TRIALS[s]["width"], TRIALS[s]["updates"], TRIALS[s]["probe"])
           for s in LAST] == [(524288, 120, True), (524288, 8, False)])
    mid = [terms(case, k) for k in STOPS]
    budget = (rooms["finalist"] - redo) * SEC - n * sum(t for _, _, t in mid)
    check(budget > 0)
    screen = rooms["screen"] / (1 + F(str(CASES[case].extra)))
    finalist = budget / min(v / p for p, v, _ in mid) / SEC
    need = FLOOR - screen - finalist
    check(0 < need <= rooms["reserve"])
    _, v, t = terms(case, LAST[0])
    seconds = 60 * PROBES[524288]
    return dict(
        screen=screen, finalist=finalist, need=need,
        early_rate=ceil(n * EARLY / (SEC * screen)),
        billed_rate=ceil(n * sum(v for _, v, _ in mid) / budget),
        open_rate=ceil(v / (seconds - t)),
        open_cushion=ceil(v / (seconds / F(11, 10) - t)),
        mean_max=floor(n * EXPOSURE[524288] / (SEC * need)),
        profile_max=first(lambda q: n * last_upper(case, q) < need) - 1,
        cap_57=screen + finalist + n * last_upper(case, 57000),
    )
