"""Offline terminal costs of generated decoder replay. No allocation authority."""

from pathlib import Path

import diagnostic_account as bills
from diagnostic_account import require
from graph_device import entry
import stable_account as stable
import unit_account
import unit_summary

ROOT = Path(__file__).resolve().parents[1]
UNIT = "e19fb43f8c49b741d1502fe7fb25a85834ac9d729dc48b471fec2ab04622715d"
COMPONENTS = "46e0b309ae42b939f6661fe7c81c55f486725fced4248f8343c297054acfd628"
STRICT = "c1fa865281281b87c343fb2a0ff1690a5a615c58d1121065da7de76efdc296da"
NUMERICAL = "0cc1b6f9628fb6c5c940a4cab0e9d68b28b1155e3df9112ef08f1d5331e8f668"
TIMING = "dd54fa977dadf42b482b023229ac7e6f7b38266b54a1e79a32b147ec64de4bf0"


def _opening():
    component = ROOT / "unit_account/charges.json"
    pair = ROOT / "stable_account/charges.json"
    numerical = ROOT / "stable_device/arithmetic.json"
    timing = ROOT / "stable_device/timing.json"
    paid = unit_account.account(
        component, sha256=UNIT, predecessor=pair, predecessor_sha256=STRICT,
        arithmetic=numerical, arithmetic_sha256=NUMERICAL, timing=timing, timing_sha256=TIMING,
    )
    study = unit_summary.verify(stable._load(ROOT / "unit_summary/result.json", COMPONENTS))
    first = stable._load(stable.PREVIOUS, stable.BILL_SHA)["entries"]
    old = first + stable._load(pair, STRICT)["entries"] + stable._load(component, UNIT)["entries"]
    require(
        [r["billed_ms"] for r in old] == [397000, 541000, 3290000, 72000]
        and old[-1]["closed_sha256"] == entry.UNIT["closure"]
        and paid["entries"][0]["success_in_limit"] and paid["credit_ms"] == 0
        and study["decoder"]["green"] is True,
        "missing or changed paid component prerequisite",
    )
    for rate, (_, minutes) in enumerate(bills.STUDIES):
        spec = entry.spec(bool(rate))
        require(
            spec["phase"] == "diagnose" and spec["world"] == bills.WIDTH == 8
            and spec["minutes"] == minutes and spec["credit_hours"] == 0,
            "changed decoder terms",
        )
    reference = stable._load(numerical, NUMERICAL)
    used = {row["closed_sha256"] for row in old}
    used.update((
        reference["receipt"], stable._load(timing, TIMING)["receipt"],
        stable._load(stable.FAILURE, stable.FAILURE_SHA)["receipt"], entry.UNIT["receipt"],
    ))
    return paid, old[-1]["end_ms"], reference, used


def _arithmetic(path, digest, reference, used):
    """Only data, steps, counters and metrics are public for each update."""
    projection = stable._load(path, digest)
    passed = stable._numerical(projection, reference)
    require(projection["receipt"] not in used, "reused numerical receipt")
    s = projection["summary"]
    exact = sum(p["exact"] for p in s["comparisons"].values())

    def observed(summary, key):
        row = summary["updates"][key]
        return entry.canonical({k: v for k, v in row.items() if k != "peaks"})

    repeated = all(
        observed(s, k) == observed(reference["summary"], "c" + k[1:])
        for k in s["updates"]
    )
    return passed, exact, repeated


def account(path, *, sha256, arithmetic=None, arithmetic_sha256=None):
    """Charge one or both graph attempts against the same settled opening balance."""
    require((arithmetic is None) == (arithmetic_sha256 is None), "supply both numerical inputs")
    paid, cutoff, reference, used = _opening()

    def opening(stage):
        require(stage == paid["stage_sha256"], "different reader evidence")
        return dict(
            cutoff_ms=cutoff, open_qr7_cards=paid["qr7_cards"],
            phases={"diagnose": dict(paid["diagnose"], original_paid=paid["diagnose"]["paid"])},
            campaign=dict(paid["campaign"], original_paid=paid["campaign"]["paid"]),
        )

    report = entry.bind(bills.account, _opening=opening)(path, sha256=sha256)
    receipts = {r["closed_sha256"] for r in stable._load(path, sha256)["entries"]}
    require(not receipts & used, "reused closure")
    passed = exact = repeated = None
    if arithmetic is not None:
        passed, exact, repeated = _arithmetic(
            arithmetic, arithmetic_sha256, reference, used | receipts,
        )
    if len(report["entries"]) == 2:
        require(passed == exact == 5 and repeated, "timing requires exact numerical replay")

    room = min(paid[k]["room"] for k in stable.POOLS)
    for row in report["entries"]:
        booked = bills.WIDTH * row["limit_ms"]
        row.update(booked_ms=booked, room_at_booking_ms=room - booked)
        room -= row["charge_ms"]
        row["room_after_ms"] = room
    for key in stable.POOLS:
        p = report[key]
        require(p["paid"] + p["qr7_hold"] + p["room"] == p["limit"], "ledger imbalance")
    require(room == min(report[k]["room"] for k in stable.POOLS), "repeated charge")
    report.update(
        prior_input_sha256=UNIT, components_sha256=COMPONENTS,
        arithmetic_sha256=arithmetic_sha256, passed_checks=passed,
        exact_checks=exact, prior_observations_match=repeated,
    )
    return report
