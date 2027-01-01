"""Read-only commitment snapshot. Exact accounting uses integer H100-milliseconds."""

from datetime import datetime, timezone
from pathlib import Path

import stage_account as stage
from restart_audit import check, digest, read

HERE = Path(__file__).resolve().parent
ANCHOR = "ea10b95c18ab127192a5058940a442d8232c6862442dfc0d0ca99f4b782e822b"
HOUR = 3_600_000
TERMINAL = {"job_stopped", "job_succeeded", "job_failed", "job_abnormal"}


def utc(value):
    check(type(value) is str, "UTC timestamp required")
    t = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    check(t.strftime("%Y-%m-%dT%H:%M:%SZ") == value, "noncanonical UTC timestamp")
    return int(t.timestamp()) * 1000


def exact(hours):
    ms = hours * HOUR
    check(abs(ms - round(ms)) < 1e-4, "fractional H100-millisecond")
    return round(ms)


def _closures(data, terminal, pin):
    """Accept one cumulative, independently pinned terminal export in anonymous slot order."""
    if terminal is None:
        check(pin is None, "unused terminal pin")
        return {}, utc(data["sample_to_utc"])
    check(
        type(terminal) is dict
        and digest(terminal) == pin
        and set(terminal) == {"anchor", "observed_utc", "closed"}
        and terminal["anchor"] == ANCHOR,
        "wrong terminal export",
    )
    observed = utc(terminal["observed_utc"])
    rows = terminal["closed"]
    check(
        observed >= utc(data["sample_to_utc"])
        and type(rows) is list
        and len(rows) <= 4,
        "invalid count or cutoff",
    )
    closed, seen = {}, set()
    for row in rows:
        check(
            type(row) is dict
            and set(row)
            == {"slot", "status", "evidence", "start_ms", "finish_ms", "billed_ms"},
            "invalid terminal fields",
        )
        slot, start, end, billed = (
            row[k] for k in ("slot", "start_ms", "finish_ms", "billed_ms")
        )
        proof = row["evidence"]
        check(
            all(type(n) is int for n in (slot, start, end, billed))
            and 1 <= slot <= 4
            and slot not in closed
            and stage.identity(proof)
            and proof not in seen
            and type(row["status"]) is str
            and row["status"] in TERMINAL
            and utc(data["all_queued_utc"])
            < start
            < utc(data["all_running_utc"]) + 1000
            and utc(data["sample_to_utc"]) <= end < observed + 1000
            and 0 < end - start == billed <= data["minutes_each"] * 60000,
            "invalid or repeated terminal observation",
        )
        seen.add(proof)
        closed[slot] = row
    return closed, observed


def snapshot(terminal=None, *, pin=None):
    """Replay the pinned base plus four external bookings. No job or training controls."""
    data = read(HERE / "external.json", ANCHOR)
    items = read(HERE / "at_booking.json", data["stage_sha256"])
    _, prior, held = stage.calculate(items)
    policy, profile = data["authorization"], data["profile"]
    start, end = utc(policy["start_utc"]), utc(policy["end_utc"])
    cards = data["cards_each"]
    bookings = data["bookings"]
    original = sum(items[a][-1]["billed_ms"] is None for a in stage.ARMS) * 8
    check(
        original == policy["original_cards"] == 32
        and cards == 8
        and len(bookings) * cards == policy["additional_cards"] == 32
        and policy["workload"] == "QR7"
        and end - start == 48 * HOUR
        and data["phase"] == "transfer"
        and held["transfer"] == prior["transfer"] == 0
        and sum(stage.QUOTAS.values()) == 7500
        and stage.QUOTAS["transfer"] == 1600,
        "wrong capacity, budget or duplicate transfer entries",
    )
    before = exact(stage.FIRST["cost"]["before"]["diagnose"])
    check(
        profile["included_in_stage"] is True
        and profile["phase"] == "diagnose"
        and profile["cards"] == cards
        and profile["billed_seconds"] == 85
        and exact(prior["diagnose"]) == before + (1425 + 85) * cards * 1000
        and start <= utc(profile["created_utc"]) < utc(profile["finished_utc"]),
        "profile must already be charged exactly once",
    )
    previous = utc(profile["finished_utc"])
    for i, entry in enumerate(bookings):
        check(
            entry["cards_before"] == original + i * cards
            and previous < utc(entry["created_utc"]),
            "incorrect booking overlap",
        )
        previous = utc(entry["created_utc"])
    check(
        previous
        < utc(data["all_queued_utc"])
        < utc(data["all_running_utc"])
        < utc(data["sample_from_utc"])
        <= utc(data["sample_to_utc"])
        < end,
        "invalid booking chronology",
    )
    closed, observed = _closures(data, terminal, pin)
    remaining = len(bookings) - len(closed)
    phases = {}
    for phase, limit in stage.QUOTAS.items():
        transfer = phase == data["phase"]
        paid = exact(prior[phase])
        base = exact(held[phase])
        extra = cards * sum(x["billed_ms"] for x in closed.values()) if transfer else 0
        hold = remaining * cards * data["minutes_each"] * 60000 if transfer else 0
        room = limit * HOUR - paid - base - extra - hold
        check(room >= 0, "combined phase overrun")
        phases[phase] = dict(
            limit=limit * HOUR,
            original_paid=paid,
            original_hold=base,
            qr7_paid=extra,
            qr7_hold=hold,
            room=room,
        )
    total = {k: sum(row[k] for row in phases.values()) for k in phases["transfer"]}
    late = sum(row["finish_ms"] > end for row in closed.values())
    return dict(
        phases=phases,
        campaign=total,
        original_cards=original,
        open_qr7_cards=remaining * cards,
        closed=len(closed),
        late=late,
        unresolved_at_expiry=remaining if observed >= end else 0,
        latest_full_start_ms=end - data["minutes_each"] * 60000,
        cutoff_ms=observed,
    )


def verify_prefix(old, new):
    """Check that each latest reader still descends from the same reservation."""
    check(set(old) == set(new) == set(stage.ARMS), "wrong reader set")
    for arm, prefix in old.items():
        rows = new[arm]
        n = len(prefix) - 1
        check(
            n >= 0
            and len(rows) > n
            and rows[:n] == prefix[:n]
            and prefix[n]["billed_ms"] is None
            and all(
                rows[n][k] == prefix[n][k]
                for k in ("through", "review", "minutes", "parent")
            )
            and (rows[n]["billed_ms"] is not None or rows[n] == prefix[n]),
            "reader booking changed",
        )


def current(terminal=None, *, pin=None):
    """Use the latest public reader cutoffs and keep all unresolved transfer holds."""
    data = read(HERE / "external.json", ANCHOR)
    old = read(HERE / "at_booking.json", data["stage_sha256"])
    live = read(stage.ROOT / "stage_account/evidence.json")
    verify_prefix(old, live)
    initial = snapshot(terminal, pin=pin)
    _, paid, held = stage.calculate(live)
    check(paid["transfer"] == held["transfer"] == 0, "duplicate transfer charge")
    for phase, row in initial["phases"].items():
        row.update(original_paid=exact(paid[phase]), original_hold=exact(held[phase]))
        row["room"] = row["limit"] - sum(
            row[k] for k in ("original_paid", "original_hold", "qr7_paid", "qr7_hold")
        )
        check(row["room"] >= 0, "combined phase overrun")
    initial["campaign"] = {
        k: sum(row[k] for row in initial["phases"].values())
        for k in initial["campaign"]
    }
    initial["reader_cutoffs"] = [
        str(4 + len(live[a]) - (live[a][-1]["billed_ms"] is None))
        + ("+" if live[a][-1]["billed_ms"] is None else "")
        for a in stage.ARMS
    ]
    initial["reader_holds"] = 8 * sum(
        k.endswith("+") for k in initial["reader_cutoffs"]
    )
    return initial
