"""Conditional middle-stage booking costs. No training credit or admission."""

from fractions import Fraction as F
from math import ceil

from diagnostic_account import require
from stable_device.entry import bind
import state_three as policy

from .evidence import inputs, STOPS


def scenarios(clocks):
    """Use observed absolute residuals instead of all assumed overhead components."""
    plain = policy.waves("optimizer_only")
    sample = policy.waves("illustrative")
    adjusted = list(plain)
    for i, stop in enumerate(STOPS, 4):
        pairs = clocks[stop]
        require(
            len(pairs) == 4 and all(paid >= spent > 0 for paid, spent in pairs),
            "four complete clock pairs required",
        )
        fixed = sum((paid - spent for paid, spent in pairs), F(0)) / 4
        adjusted[i] = plain[i]._replace(t=fixed)
    return {"Zero": plain, "Historical": tuple(adjusted), "Illustrative": sample}


def analyze(**options):
    """Read the public evidence. Return exact Fraction clocks and integer rate thresholds."""
    result = inputs(**options)
    models = scenarios(result["clocks"])
    room = result["hours"]["finalist"] * policy.SEC
    require(
        room == policy.BUDGET == 50692
        and policy.SLACK == 45 and policy.FLOOR == 500
        and policy.SEC == 450 and policy.LAST == 18045
        and (policy.OPEN[131072], policy.OPEN[262144]) == (180, 300),
        "changed budget or booking rules",
    )
    # Keep the exact state_three lower bounds, minute rounding and peak minimization.
    middle = bind(policy.middle, waves=models.__getitem__, opening=lambda: {"finalist": room})

    def fit(n, label, fixed=None):
        record = middle(n, label, fixed)
        q = record["booking"]
        if q is None:
            return dict(record, spare=None, overhead=None)
        chains = policy._chains(n, models[label][4:8], q, fixed)
        billed = sum(cost for chain in chains for cost, _ in chain)
        ordinary = F((2 * n - int(fixed is not None)) * policy.N, q)
        if fixed is not None:
            ordinary += policy.N / fixed
        peak = policy.peak(chains)
        require(ordinary <= billed <= peak <= room, "invalid billing or peak")
        return dict(record, spare=room - peak, overhead=billed - ordinary)

    uniform = {n: {k: fit(n, k) for k in models} for n in policy.ROSTERS}
    fixed = {
        name: {n: {k: fit(n, k, q) for k in models} for n in (3, 4)}
        for name, q in result["rates"].items()
    }
    # At the final 262K opening each previous profile either has been billed
    # or still holds at least its modeled cost.
    pressure = {}
    for name, q in result["rates"].items():
        pressure[name] = {}
        for label, group in models.items():
            a, b, c = group[4:7]
            remaining = room - policy.LAST - 4 * ((a.v + b.v) / q + a.t + b.t) - 3 * c.t
            pressure[name][label] = dict(
                seconds=remaining, rate=ceil(3 * c.v / remaining) if remaining > 0 else None
            )
    return dict(result, uniform=uniform, fixed=fixed, pressure=pressure)
