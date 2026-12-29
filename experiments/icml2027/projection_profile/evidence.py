"""Strictly separate receipts. Retain the original S17 replay, timing and hardware gates."""

from confirmation_training.binding import bind
from data import check
from long_training import contract as c
from long_training.evidence import LIMIT
from stream_update import evidence as old

from .projection import ACTIVE, MODES, TABLE_BYTES, WIDTH

VERSION = "s17-generated-projection-gradient-v1"
STATUS = dict(synthetic=True, hardware_qualified=False, training_dispatch=False, approved=False)
EXTRA = {"permit", "probe", "preflight_ns", "baseline", "edges"}
NANO = 10**9

# Both names require the lease count in the inherited validator. Neither is 'original'.
_validate = bind(old.validate, VERSION=VERSION, MODES=MODES)


def permit(row, pin, release):
    check(
        set(row)
        == {
            "version",
            "mode",
            "allocation",
            "release",
            "output",
            "not_before",
            "deadline",
            "preflight_seconds",
        }
        and row["version"] == VERSION
        and row["mode"] in MODES
        and c.digest(row) == pin
        and row["release"] == release
        and all(c.is_hash(row[k]) for k in ("allocation", "release", "output"))
        and all(type(row[k]) is int for k in ("not_before", "deadline", "preflight_seconds"))
        and 0 < row["not_before"] < row["deadline"]
        and 0 < row["preflight_seconds"] < row["deadline"] - row["not_before"] - old.MARGIN,
        "invalid external projection permit",
    )


def probes(data, devices):
    check(len(data) == len(devices) == old.CARD_COUNT, "missing CUDA probe ranks")
    for paths, device in zip(data, devices, strict=True):
        check(set(paths) == set(MODES), "missing derivative")
        for result in paths.values():
            keys = ("before", "peak", "reserved", "board")
            check(
                set(result) == {"gradient", *keys}
                and c.is_hash(result["gradient"])
                and all(type(result[k]) is int for k in keys)
                and result["before"] + TABLE_BYTES <= result["peak"]
                and result["before"] >= TABLE_BYTES + 4 * ACTIVE * WIDTH
                and result["peak"] <= result["reserved"] <= result["board"]
                and result["reserved"] <= 0.947 * device["total_bytes"]
                and result["board"] < LIMIT * device["total_bytes"],
                "invalid probe allocation",
            )
    check(
        len({r["gradient"] for pair in data for r in pair.values()}) == 1,
        "different generated CUDA gradient",
    )


def counts(trace, baseline):
    """Per rank, ordered 1, 2, replayed 2, then 3 through 120 on the measured arm."""
    check(len(trace) == old.CARD_COUNT, "missing rank counts")
    for rank in trace:
        check(len(rank) == (3 if baseline else old.STEPS + 1), "missing physical update")
        for row in rank:
            casts, calls, reentries, visits, backward = row
            check(
                all(type(k) is int for k in row[:4])
                and casts == 4
                and 16 <= calls <= 256
                and reentries >= calls
                and 0 < visits <= (calls + reentries) * 256
                and (backward is None if baseline else type(backward) is int and backward == calls),
                "invalid cast, replay or projection gradient count",
            )
        check(rank[1] == rank[2], "different edge replay")


def prefix(v, baseline):
    """A successful plain stream_cast self-replay is required before any timed row."""
    check(
        set(baseline) == {"rows", "state", "snapshot", "edges"}
        and len(baseline["rows"]) == 3
        and baseline["state"] == {k: s for k, s in v["state"].items() if k != "final"},
        "changed prerequisite model, gradient or optimizer",
    )
    for a, b in zip(baseline["rows"], (*v["rows"][:2], v["replayed"]), strict=True):
        old.validate_update(a, b["step"], b["input_sha256"])
        check(old.loss_digest(a) == old.loss_digest(b), "different prerequisite metrics")
    counts(baseline["edges"], True)
    for ref, trial in zip(baseline["edges"], v["edges"], strict=True):
        check([r[:4] for r in ref] == [r[:4] for r in trial[:3]], "changed checkpoint work")


def validate(v, pins, addresses):
    raw = {k: value for k, value in v.items() if k not in EXTRA}
    _validate(raw, pins, addresses)
    ticket = v["permit"]
    permit(ticket, c.digest(ticket), pins["release"])
    check(
        all(ticket[k] == v[k] for k in ("mode", "allocation", "deadline"))
        and v["start_ns"] >= ticket["not_before"] * NANO
        and v["start_ns"] + (ticket["preflight_seconds"] + old.MARGIN) * NANO
        < ticket["deadline"] * NANO,
        "wrong operation or window",
    )
    probes(v["probe"], v["devices"])
    counts(v["edges"], False)
    b = v["baseline"]
    prefix(v, b)
    sizes = [device["total_bytes"] / old.UNIT for device in v["devices"]]
    for row in b["rows"]:
        check(
            row["allocated_gib"] * old.UNIT >= pins["min_allocated_bytes"]
            and row["reserved_gib"] <= 0.947 * max(sizes) + 1e-6
            and min(sizes) - 1e-6
            <= row["board_gib"] / row["peak_board_fraction"]
            <= max(sizes) + 1e-6,
            "invalid baseline memory",
        )
    check(
        set(b["snapshot"]) == {"sha256", "bytes"}
        and type(b["snapshot"]["bytes"]) is int
        and pins["state_bytes"] <= b["snapshot"]["bytes"] <= pins["state_bytes"] + (32 << 20)
        and c.is_hash(b["snapshot"]["sha256"])
        and b["snapshot"]["sha256"] != v["snapshot"]["sha256"]
        and type(v["preflight_ns"]) is int
        and sum(row["seconds"] for row in b["rows"]) * NANO
        <= v["preflight_ns"]
        < ticket["preflight_seconds"] * NANO
        and v["duration_ns"] - v["preflight_ns"]
        >= (sum(r["seconds"] for r in v["rows"]) + v["replayed"]["seconds"]) * NANO,
        "unfunded prerequisite or repeated scratch checkpoint",
    )


def metrics(v):
    result = old.metrics(v)
    rows = v["rows"] + [v["replayed"]] + v["baseline"]["rows"]
    result.update(
        physical_updates=old.STEPS + 4,
        preflight_h100_hours=v["preflight_ns"] * old.CARD_COUNT / (3600 * NANO),
        max_allocated_gib=max(r["allocated_gib"] for r in v["rows"][old.WARMUP :]),
        all_updates_max_allocated_gib=max(r["allocated_gib"] for r in rows),
        all_updates_max_reserved_gib=max(r["reserved_gib"] for r in rows),
        all_updates_board_peak=max(r["peak_board_fraction"] for r in rows),
        scratch_bytes_written=v["snapshot"]["bytes"] + v["baseline"]["snapshot"]["bytes"],
        peak_snapshot_bytes=max(v["snapshot"]["bytes"], v["baseline"]["snapshot"]["bytes"]),
        isolated_peak_increase_bytes={
            k: [p[k]["peak"] - p[k]["before"] for p in v["probe"]] for k in MODES
        },
    )
    return result


_compare = bind(old.compare, MODES=MODES, validate=validate, metrics=metrics)


def review(receipts, pins, addresses, approvals):
    n = len(receipts)
    check(n in (2, 4) and len(approvals) == len(set(approvals)) == n, "expected signed-off paths")
    for v, pin in zip(receipts, approvals, strict=True):
        permit(v["permit"], pin, pins["release"])
    trials = []
    for a, b in zip(receipts[::2], receipts[1::2], strict=True):
        result = _compare([a, b], pins, addresses)
        check(a["edges"] == b["edges"], "different projection work")
        result["cast"] = result.pop("original")
        result["padded"] = result.pop("reuse")
        trials.append(result)
    check(
        len({v["permit"]["output"] for v in receipts}) == n
        and len({row["snapshot"]["sha256"] for v in receipts for row in (v, v["baseline"])})
        == 2 * n
        and len({v["probe"][0]["cast"]["gradient"] for v in receipts}) == 1,
        "reused scratch or different input gradient",
    )
    if n == 4:
        a, b, c_, _ = receipts
        check(
            a["allocation"] != c_["allocation"]
            and a["mode"] != c_["mode"]
            and a["state"]["initial"] == c_["state"]["initial"]
            and old.latest_end(b) <= c_["start_ns"],
            "need independent reversed allocations",
        )
    return dict(
        version=VERSION,
        trials=trials,
        time_criterion_repeated=all(t["meets_time_criterion"] for t in trials) if n == 4 else None,
        **STATUS,
    )
