"""1B calendar sensitivity to extra time above the default outer checkpoint boundary."""

import json
import math

from . import timeline as t


BOUNDARY = 4096 * 16
PENALTIES = (0.0, 0.10, 0.25, 0.50)


def scenario(extra, *, reserve=0.20, free_packing=False):
    """Solve for the common 16K stream rate. Extra is a fraction of seconds per position."""
    t.require(type(extra) in (int, float) and extra in PENALTIES)
    t.require(type(reserve) in (int, float) and 0 <= reserve < 1 and type(free_packing) is bool)
    limit, arms = t.PHASE["1b"]
    packed, stream = t.historical("1b")
    segments = t.segments()
    t.require(
        (arms, t.CARDS, t.CALIBRATION_SLOTS) == (2, 8, 4)
        and sum(s.streamed for s in segments if s.width > BOUNDARY) == 3_221_225_472
    )

    # Each pair (a, b) represents a + b/S seconds on one eight-card node.
    # Four serial 16K calibration jobs use the same P and S as production.
    per_packed = 0.0 if free_packing else 1.0 / packed
    per_path = t.SYNTHETIC * (t.CALIBRATION_SLOTS // 2)
    calibration = (per_path * per_packed, per_path)

    def arm(repeat):
        fixed = variable = 0.0
        for s in segments:
            replay = s.replay if repeat else 0
            fixed += (s.packed + (replay if s.packed else 0)) * per_packed
            positions = s.streamed + (replay if not s.packed else 0)
            variable += positions * (1 + extra if s.width > BOUNDARY else 1)
        return fixed, variable

    # Reserve includes replay. Both clocks must fit, even at zero reserve.
    reserved = tuple(x / (1 - reserve) for x in arm(False))
    physical = arm(True)

    def minimum(seconds, waves):
        rates = []
        for fixed, variable in (reserved, physical):
            available = seconds - calibration[0] - waves * fixed
            if available <= 0:
                return None
            rates.append((calibration[1] + waves * variable) / available)
        return max(rates)

    budget = minimum(limit * 3600 / t.CARDS, arms)
    calendar = t.WINDOW["1b"] * 3600
    serial, concurrent = minimum(calendar, arms), minimum(calendar, 1)

    def joint(rate):
        return None if rate is None or budget is None else math.ceil(max(rate, budget))

    def hours(pair):
        return (pair[0] + pair[1] / stream) / 3600

    setup = hours(calibration)
    run = max(hours(reserved), hours(physical))
    return dict(
        extra_seconds_fraction=extra,
        reserve_fraction=reserve,
        free_packing=free_packing,
        at_historical_proxy=dict(
            calibration_h100_hours=setup * t.CARDS,
            pair_h100_hours=(setup + arms * run) * t.CARDS,
            wall_hours_one_node=setup + arms * run,
            wall_hours_two_nodes=setup + run,
        ),
        minimum_stream_positions_per_second=dict(
            budget=budget,
            calendar_one_node=serial,
            calendar_two_nodes=concurrent,
            required_one_node=joint(serial),
            required_two_nodes=joint(concurrent),
        ),
    )


def report():
    packed, stream = t.historical("1b")
    return dict(
        measured=False,
        eligible_for_launch=False,
        cards_per_node=t.CARDS,
        pair_budget_h100_hours=t.PHASE["1b"][0],
        window_hours=t.WINDOW["1b"],
        extra_time_above_width=BOUNDARY,
        packed_proxy_per_node=packed,
        stream_proxy_per_node=stream,
        scenarios=[
            scenario(extra, reserve=reserve, free_packing=free)
            for reserve in (0.20, 0.0)
            for free in (False, True)
            for extra in PENALTIES
        ],
    )


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2))
