"""Offline cost of one shared component allocation after the strict D2 pair."""

import diagnostic_account as bills
from diagnostic_account import pin, require
from diagnostic_summary import validate_timing
import stable_account as stable
from unit_device import entry
from unit_device.bundle import shortfall


def _timing(path, digest, numerical_receipt):
    envelope = stable._load(path, digest)
    failed = stable._load(stable.FAILURE, stable.FAILURE_SHA)
    require(
        type(envelope) is dict and envelope.keys() == {"receipt", "summary"}
        and pin(envelope["receipt"])
        and envelope["receipt"] not in (numerical_receipt, failed["receipt"]),
        "missing or repeated timing receipt",
    )
    s = envelope["summary"]
    require(type(s) is dict and type(s.get("credit_hours")) is int, "invalid timing export")
    validate_timing(s)
    shortfall(s)
    return s["rates"]["synchronized"]["ci95"][1]


def account(path, *, sha256, predecessor, predecessor_sha256, arithmetic, arithmetic_sha256,
            timing, timing_sha256):
    """Replay the paid chain and add only this terminal bill in H100-milliseconds."""
    paid = stable.account(predecessor, sha256=predecessor_sha256, arithmetic=arithmetic,
                          arithmetic_sha256=arithmetic_sha256)
    require(
        [row["study"] for row in paid["entries"]] == ["numerical", "throughput"]
        and all(row["success_in_limit"] for row in paid["entries"])
        and paid["passed_checks"] == 5 and paid["credit_ms"] == 0,
        "require both successful, in-limit strict bills and five arithmetic passes",
    )
    spec = entry.spec()
    require(
        spec["world"] == bills.WIDTH == 8 and spec["minutes"] == 30
        and spec["phase"] == "diagnose" and spec["credit_hours"] == 0,
        "unexpected component terms",
    )

    # Compare closure identities before dropping them from the public account.
    current = stable._load(path, sha256)
    require(
        type(current) is dict and current.keys() == {"entries", "stage_sha256"}
        and current["stage_sha256"] == paid["stage_sha256"]
        and type(current["entries"]) is list and len(current["entries"]) == 1,
        "expected one component bill on the same reader account",
    )
    previous = stable._load(predecessor, predecessor_sha256)["entries"]
    first = stable._load(stable.PREVIOUS, stable.BILL_SHA)["entries"]
    row, = current["entries"]
    require(
        type(row) is dict and row.keys() == bills.FIELDS
        and all(row["closed_sha256"] != r["closed_sha256"] for r in first + previous),
        "incomplete or reused terminal record",
    )

    def opening(stage):
        require(stage == paid["stage_sha256"], "different reader snapshot")
        # The three earlier bills are paid. Keep the existing transfer hold unchanged.
        return dict(
            cutoff_ms=previous[-1]["end_ms"], open_qr7_cards=paid["qr7_cards"],
            phases={"diagnose": dict(paid["diagnose"], original_paid=paid["diagnose"]["paid"])},
            campaign=dict(paid["campaign"], original_paid=paid["campaign"]["paid"]),
        )

    # Reuse the terminal verifier with a private opening balance and a one-row menu.
    replay = entry.bind(bills.account, STUDIES=(("components", spec["minutes"]),), _opening=opening)
    result = replay(path, sha256=sha256)
    for name in stable.POOLS:
        pool = result[name]
        require(pool["paid"] + pool["qr7_hold"] + pool["room"] == pool["limit"],
                "unbalanced terminal costs")
    upper = _timing(timing, timing_sha256, stable._load(arithmetic, arithmetic_sha256)["receipt"])
    result.update(
        failed_charge_ms=paid["prior_charge_ms"], prior_charge_ms=paid["charge_ms"],
        prior_entries=paid["entries"], prior_input_sha256=predecessor_sha256,
        passed_checks=paid["passed_checks"], arithmetic_sha256=arithmetic_sha256,
        timing_sha256=timing_sha256, synchronized_upper=upper, threshold=entry.THRESHOLD,
    )
    return result
