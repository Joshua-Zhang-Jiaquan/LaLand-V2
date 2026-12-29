"""CPU review of paired generated receipts. No path here grants training approval."""

from confirmation_training.binding import bind
from data import check
from long_training import contract as c
from long_training.evidence import LIMIT
from projection_profile import evidence as shared
from stream_update import evidence as old

from .probe import CONTROLS, EXPECTED
from .student import MODES

VERSION = "s17-generated-lexical-replay-v1"
NANO = 10**9
permit = bind(shared.permit, VERSION=VERSION, MODES=MODES)
_base = bind(old.validate, VERSION=VERSION, MODES=MODES)

# Ordered as plan builds, forward calls, replay calls, cumulative rank bytes, plan gradient hooks.
ROUTES = {"native": [0, 16, 16, 0, 0], "saved": [4, 16, 16, 65536, 4]}


def probes(rows, devices):
    check(len(rows) == len(devices) == old.CARD_COUNT, "missing route probe")
    hashes = set()
    for rank, (v, dev) in enumerate(zip(rows, devices, strict=True)):
        check(
            set(v) == {"rank", "rows", "entries", "sha256", "controls", "peak", "reserved", "board"}
            and all(
                type(v[k]) is int for k in ("rank", "rows", "entries", "peak", "reserved", "board")
            )
            and (v["rank"], v["rows"], v["entries"]) == (rank, 480, 480 * 8192)
            and v["controls"] == CONTROLS
            and v["sha256"] == EXPECTED[rank]
            and (6 << 20) <= v["peak"] <= v["reserved"] <= v["board"]
            and v["reserved"] <= 0.947 * dev["total_bytes"]
            and v["board"] < LIMIT * dev["total_bytes"],
            "wrong shortlist inventory or allocation",
        )
        hashes.add(v["sha256"])
    check(len(hashes) == len(rows), "reused rank-local shortlist")


def counts(trace, baseline):
    """A single checkpoint sweep on 4 x 4096 positions, four streamed rows per rank."""
    check(len(trace) == old.CARD_COUNT, "missing rank")
    for rank in trace:
        check(len(rank) == (3 if baseline else old.STEPS + 1), "wrong physical update count")
        for row in rank:
            casts, forward, reentry, positions, route = row
            check(
                all(type(n) is int for n in row[:4])
                and casts == 4
                and 16 <= forward <= 256
                and reentry >= forward
                and 0 < positions <= (forward + reentry) * 256
                and (
                    route is None
                    if baseline
                    else type(route) is list
                    and all(type(v) is int for v in route)
                    and route in ROUTES.values()
                ),
                "invalid vocabulary or lexical work",
            )
        check(rank[1] == rank[2], "different replay work")


# Reuse the independently exercised prerequisite, scratch, clock and hardware gates. Only
# the permit identity, measured modes and the last field in each telemetry row change.
prefix = bind(shared.prefix, counts=counts)
_check = bind(
    shared.validate, _validate=_base, permit=permit, probes=probes, counts=counts, prefix=prefix
)


def validate(v, pins, addresses):
    _check(v, pins, addresses)
    check(
        pins["study"] == VERSION
        and pins["treatments"] == list(MODES)
        and c.is_hash(pins["routing"])
        and all(row[-1] == ROUTES[v["mode"]] for rank in v["edges"] for row in rank),
        "mislabeled route or source",
    )


def metrics(v):
    result = old.metrics(v)
    rows = v["rows"] + [v["replayed"]] + v["baseline"]["rows"]
    # Physical traces include the replay of step two, which is outside the timing window.
    traces = [row for rank in v["edges"] for row in rank[old.WARMUP + 1 :]]
    measured = [sum(column) for column in zip(*(row[-1] for row in traces), strict=True)]
    return dict(
        **result,
        physical_updates=old.STEPS + 4,
        measured_updates=old.STEPS - old.WARMUP,
        measured_route_work=dict(
            zip(
                ("builds", "forward", "replay", "cumulative_plan_bytes", "plan_backward"),
                measured,
                strict=True,
            )
        ),
        preflight_h100_hours=v["preflight_ns"] * old.CARD_COUNT / (3600 * NANO),
        max_allocated_gib=max(r["allocated_gib"] for r in v["rows"][old.WARMUP :]),
        all_updates_max_allocated_gib=max(r["allocated_gib"] for r in rows),
        all_updates_max_reserved_gib=max(r["reserved_gib"] for r in rows),
        all_updates_board_peak=max(r["peak_board_fraction"] for r in rows),
        scratch_bytes_written=v["snapshot"]["bytes"] + v["baseline"]["snapshot"]["bytes"],
        peak_snapshot_bytes=max(v["snapshot"]["bytes"], v["baseline"]["snapshot"]["bytes"]),
        probe_peak_bytes=max(r["peak"] for r in v["probe"]),
    )


_compare = bind(old.compare, MODES=MODES, validate=validate, metrics=metrics)


def review(receipts, pins, addresses, approvals):
    n = len(receipts)
    check(
        n in (2, 4) and len(approvals) == len(set(approvals)) == n, "need distinct approved slots"
    )
    for row, pin in zip(receipts, approvals, strict=True):
        permit(row["permit"], pin, pins["release"])
    results = []
    for a, b in zip(receipts[::2], receipts[1::2], strict=True):
        result = _compare([a, b], pins, addresses)
        for x, y in zip(a["edges"], b["edges"], strict=True):
            check(
                all(u[:4] == v[:4] for u, v in zip(x, y, strict=True)), "different vocabulary work"
            )
        for mode, name in zip(MODES, ("original", "reuse"), strict=True):
            result[mode] = result.pop(name)
        results.append(result)
    check(
        len({r["permit"]["output"] for r in receipts}) == n
        and len({step["snapshot"]["sha256"] for r in receipts for step in (r, r["baseline"])})
        == 2 * n
        and len({tuple(z["sha256"] for z in r["probe"]) for r in receipts}) == 1,
        "reused scratch or different shortlist bytes",
    )
    if n == 4:
        a, b, d, _ = receipts
        check(
            a["allocation"] != d["allocation"]
            and a["mode"] != d["mode"]
            and a["state"]["initial"] == d["state"]["initial"]
            and old.latest_end(b) <= d["start_ns"],
            "require independent reversed pair",
        )
    return dict(
        version=VERSION,
        trials=results,
        time_criterion_repeated=all(x["meets_time_criterion"] for x in results) if n == 4 else None,
        **shared.STATUS,
    )
