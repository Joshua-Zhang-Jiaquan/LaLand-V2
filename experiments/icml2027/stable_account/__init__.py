"""Post-failure D2 terminal costs in integer H100-milliseconds. No scheduler access."""

import json
from math import isclose, isfinite
from pathlib import Path

import diagnostic_account as prior
from diagnostic_account import pin, read, require, unique
from diagnostic_summary import validate_arithmetic

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "diagnostic_account/arithmetic.json"
FAILURE = ROOT / "diagnostic_summary/arithmetic.json"
BILL_SHA = "2ebe2c793160a747d872962e424d7bbf8bb74dc95392e63575456076c31c72c4"
FAILURE_SHA = "deee0bd20c7ba79d89645a6475643de1df8a2ab087aea899e4ea47f4f9f01047"
POOLS = ("diagnose", "campaign")


def _load(path, digest):
    return json.loads(read(Path(path), digest), object_pairs_hook=unique)


def _schema(value, example, field=None):
    """Require exactly the published nested fields, including the nullable busy sample."""
    if field == "mean_busy_fraction" and value is None:
        return
    require(type(value) is type(example), "unexpected summary type")
    if type(value) is dict:
        require(value.keys() == example.keys(), "unexpected summary fields")
        for key in value:
            _schema(value[key], example[key], key)
    elif type(value) is float:
        require(isfinite(value), "nonfinite observation")


def _numerical(envelope, failed):
    """Check a new case-free projection against the fixed data and comparison schema."""
    _schema(envelope, failed)
    require(pin(envelope["receipt"]) and envelope["receipt"] != failed["receipt"],
            "missing or reused numerical receipt")
    s = envelope["summary"]
    validate_arithmetic(s)
    fixed = ("lr", "width", "batch", "answer_count", "packed")
    for name, update in s["updates"].items():
        original = failed["summary"]["updates"][name]
        m = update["metrics"]
        require(update["data"] == original["data"]
                and all(m[k] == original["metrics"][k] for k in fixed),
                "changed generated inputs or recipe")
        require(all(m[k] >= 0 for k in m if k not in fixed)
                and m["grad"] > 0 and m["state_loss"] > 0 and m["router"] == 0
                and isclose(m["objective"], 0.95 * m["denoise"] + 0.05 * m["answers"]
                            + 0.01 * m["state_loss"], rel_tol=1e-12),
                "inconsistent update metrics")
        p = update["peaks"]
        require(p["board_ok"] and p["reserved_ok"], "failed numerical capacity check")
    for pair, result in s["comparisons"].items():
        a, b = (s["updates"][key]["metrics"] for key in pair.split("_vs_"))
        scores = [(a[k], b[k]) for k in a if k not in fixed]
        require(result["scalars"] == dict(
            exact=a == b,
            passed=all(isclose(x, y, rel_tol=0.002, abs_tol=1e-5) for x, y in scores),
            max_abs=max(abs(x - y) for x, y in scores),
            max_fraction=max(abs(x - y) / max(1e-5, 0.002 * max(x, y)) for x, y in scores),
        ), "inconsistent numerical comparison")
        # Preserve the FP32 feasibility bounds even though the private elementwise
        # witnesses cannot be recovered from the public maxima.
        t = result["tensors"]
        delta, ratio = t["max_abs"], t["max_fraction"]
        largest = float.fromhex("0x1.fffffep127")
        require((delta == 0 or 2**-149 <= delta <= 2 * largest)
                and delta / (1e-5 + 0.002 * largest) <= ratio <= delta / 1e-5,
                "impossible FP32 witness bounds")
    return sum(x["passed"] for x in s["comparisons"].values())


def _opening():
    """Include the completed but scientifically unsuccessful predecessor exactly once."""
    bill = prior.account(PREVIOUS, sha256=BILL_SHA)
    closure, = _load(PREVIOUS, BILL_SHA)["entries"]
    failed = _load(FAILURE, FAILURE_SHA)
    s = failed["summary"]
    validate_arithmetic(s)
    passed = sum(x["passed"] for x in s["comparisons"].values())
    require(bill["entries"][0]["success_in_limit"] and bill["credit_ms"] == 0
            and passed == 2 and not s["passed"], "unexpected diagnostic baseline")
    return bill, closure, failed, passed


def account(path, *, sha256, arithmetic=None, arithmetic_sha256=None):
    """Replay one cumulative export of new closures against the pinned failed study."""
    require((arithmetic is None) == (arithmetic_sha256 is None), "supply both numerical inputs")
    opening, closed, failed, old_passed = _opening()
    # Reuse the original anonymous export, time, status and capacity rules. Its
    # opening balance predates the failed study, so recompute room below.
    report = prior.account(path, sha256=sha256)
    rows = _load(path, sha256)["entries"]
    require(report["stage_sha256"] == opening["stage_sha256"]
            and rows[0]["created_ms"] >= closed["end_ms"]
            and all(row["closed_sha256"] != closed["closed_sha256"] for row in rows),
            "overlap with or reuse of the previous closure")
    passed = None
    if arithmetic is not None:
        passed = _numerical(_load(arithmetic, arithmetic_sha256), failed)
    if len(rows) == 2:
        require(passed == 5, "throughput requires five verified numerical passes")

    room = min(opening[k]["room"] for k in POOLS)
    for i, row in enumerate(report["entries"]):
        if i:
            require(report["entries"][0]["success_in_limit"], "numerical booking outside limits")
        row["budget_ok"] = prior.WIDTH * max(row["limit_ms"], row["billed_ms"]) <= room
        row["success_in_limit"] = row["success_in_limit"] and row["budget_ok"]
        room -= row["charge_ms"]
    for key in POOLS:
        old, now = opening[key], report[key]
        require(all(old[k] == now[k] for k in ("limit", "prior_paid", "qr7_hold")),
                "different reader or QR7 balance")
        now.update(prior_paid=old["paid"], paid=old["paid"] + report["charge_ms"],
                   room=old["room"] - report["charge_ms"])
        require(now["paid"] + now["qr7_hold"] + now["room"] == now["limit"],
                "unbalanced terminal costs")
    report.update(prior_charge_ms=opening["charge_ms"], prior_passed_checks=old_passed,
                  prior_input_sha256=BILL_SHA, prior_arithmetic_sha256=FAILURE_SHA,
                  arithmetic_sha256=arithmetic_sha256, passed_checks=passed)
    return report
