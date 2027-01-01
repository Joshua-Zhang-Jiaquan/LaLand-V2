"""Use the published closure cutoffs, even if newer boundary records exist."""

from math import fsum, isfinite

import qr7_account
import stage_account as ledger
from boundary_snapshot import report as boundaries
from width_activity import report as activity
from width_forecast import CARDS, FLOOR, ROLES, schedule
import width_trace

from . import TRIALS, window

# The initial two closures, third request identities and all four 100-update profiles.
INITIAL = "786d8ec75034da49006d405185a576c55eea7b9867ec0feea7b25733177558ab"
check = ledger.check


def snapshot(items, records, traces, comparisons):
    """Combine reviewed inputs. Neither an unpublished bill nor an open update gets credit."""
    rows, paid, held = ledger.calculate(items)
    check(
        tuple(ROLES) == tuple(ledger.ARMS)
        and (CARDS, FLOOR, sum(ledger.QUOTAS.values())) == (8, 500, 7500)
        and [w["stop"] for w in schedule()] == list(ledger.STOPS[1:])
        and all(w["phase"] == p for w, p in zip(schedule(), ledger.PHASES[1:], strict=True)),
        "changed campaign",
    )
    check(
        all(r["reported_gate"] is not False for r in records.values()), "held at development gate"
    )
    check(not any(t["drift_alarm"] for t in traces.values()), "allocation drift alarm")
    readers, initial, links = {}, {}, {}
    for arm in ROLES:
        step = rows[arm]["stop"]
        check(step >= 11002 and len(items[arm]) >= 3, "missing first two closures or 11394 request")
        first, second, third = items[arm][:3]
        request = {k: third[k] for k in ("through", "review", "minutes", "parent")}
        initial[arm] = ((first, second, request), traces[11002, arm])
        rate = None
        for item in items[arm][1:]:
            stop = item["through"]
            wave = TRIALS[stop]
            lower, upper = window(wave, rate)
            check(lower <= item["minutes"] <= upper, "published duration outside host bounds")
            if item["billed_ms"] is None:
                break
            record = records[arm, stop]
            check(
                record["reported_gate"] is (None if wave["probe"] else True),
                "missing stage decision or unexpected profile decision",
            )
            if wave["probe"]:
                trace = traces.get((stop, arm))
                comparison = comparisons.get((wave["width"], arm))
                check(trace or comparison, "no verified 100-update rate")
                profile = trace["profile"] if trace else comparison[0]["profile"]
                check(not comparison or profile == comparison[0]["profile"], "disputed profile")
                anchor = profile["training_throughput"]
            else:
                anchor = record["interval"]["positions_per_second"]
            check(type(anchor) in (float, int) and isfinite(anchor) and anchor > 0, "invalid rate")
            if wave["probe"]:
                check(
                    100 * 16 * wave["width"] / anchor <= record["interval"]["seconds"],
                    "measured profile exceeds full interval",
                )
            links[arm, stop] = record["checkpoint"]
            rate = anchor
        check(rows[arm]["checkpoint"] == links[arm, step], "unmatched closure")
        last = items[arm][-1]
        readers[arm] = dict(
            step=step,
            rate=rate,
            open_minutes=last["minutes"] if last["billed_ms"] is None else None,
        )
    check(ledger.digest(initial) == INITIAL, "changed initial rate or request")
    return dict(
        digest=ledger.digest([items, sorted(links.items()), rows, readers, paid, held]),
        readers=readers,
        charged=paid,
        held=held,
        eligible=fsum(r["eligible"] for r in rows.values()),
        excluded=fsum(r["excluded"] for r in rows.values()),
    )


def public(terminal=None, *, pin=None):
    """Use the same reader cut as the combined account and retain unresolved transfer holds."""
    path = ledger.ROOT / "stage_account/evidence.json"
    items = ledger.read(path)
    snap = snapshot(items, boundaries.report(), width_trace.report()[0], activity.report())
    account = qr7_account.current(terminal, pin=pin)
    check(
        ledger.digest(items) == ledger.digest(ledger.read(path))
        and account["reader_holds"]
        == CARDS * sum(r["open_minutes"] is not None for r in snap["readers"].values()),
        "changed reader reservations",
    )
    for phase, row in account["phases"].items():
        check(
            qr7_account.exact(snap["charged"][phase]) == row["original_paid"]
            and qr7_account.exact(snap["held"][phase]) == row["original_hold"]
            and (phase == "transfer" or row["qr7_hold"] == row["qr7_paid"] == 0),
            "different reader or QR7 account",
        )
    transfer = account["phases"]["transfer"]
    check(transfer["original_hold"] == transfer["original_paid"] == 0, "transfer already included")
    snap["charged"]["transfer"] = transfer["qr7_paid"] / qr7_account.HOUR
    snap["held"]["transfer"] = transfer["qr7_hold"] / qr7_account.HOUR
    snap["qr7"] = {
        k: account[k]
        for k in ("cutoff_ms", "closed", "open_qr7_cards", "late", "unresolved_at_expiry")
    }
    snap["digest"] = ledger.digest([snap["digest"], qr7_account.ANCHOR, pin, account])
    return snap
