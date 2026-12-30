"""Compact, aggregate-only witness for one S17 direct generation replay.

The review files include the entire frozen generation result. Restore that
result when checking the reviewed digest, and publish just the new evidence.
An independent publisher pins the sidecar, including its execution receipt.
"""

import math
import re
from pathlib import Path

from route_results import report

_TOLERANCE = 1e-5
_BANK = dict(bank_preparations=1, prepared_blocks=1, key_pages=3, value_pages=3)
_WORK = dict(
    index_queries=1,
    gate_decisions=1,
    pointer_extra_lookups=1,
    gate_id_pages=2,
    gate_visible_pages=1,
    copy_id_pages=2,
    reveal_rounds=4,
    generated_slots=32,
)
_LOSSES = ("first_nll", "causal_nll")
_MAXIMA = tuple(f"max_{k}_error" for k in _LOSSES)
_MISMATCHES = tuple(
    f"{k}_mismatches"
    for k in (
        "lexical_pair",
        "protected_pair",
        "decision",
        "chosen_pair",
        "first",
        "exact",
        "bank",
        "work",
        *_LOSSES,
    )
)
_COUNTS = (
    "units",
    "queries",
    "accepted",
    "rejected",
    "first",
    "exact",
    "mismatched_queries",
    *_MISMATCHES,
    *_BANK,
    *_WORK,
)
_FIELDS = ("parent_sha256", "reviewed_sha256", "receipt", "execution")


def _keys(row, names):
    report.need(type(row) is dict and row.keys() == set(names), "wrong execution fields")


def _pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _panel(row, expected, units, n):
    _keys(row, (*_COUNTS, *_MAXIMA, "passed"))
    report.need(
        all(type(row[k]) is int and 0 <= row[k] <= units * (2**63 - 1) for k in _COUNTS)
        and row["units"] == expected["documents"] == units
        and row["queries"] == expected["queries"] == n
        and row["accepted"] + row["rejected"] == n
        and max(row["first"], row["exact"]) <= n
        and max(row[k] for k in _MISMATCHES)
        <= row["mismatched_queries"]
        <= min(n, sum(row[k] for k in _MISMATCHES))
        and row["passed"] is (row["mismatched_queries"] == 0),
        "invalid execution inventory or mismatch totals",
    )
    # A full decision includes more than the acceptance bit. Each binary
    # score mismatch flips exactly one of the counted bits.
    report.need(
        abs(row["accepted"] - expected["accepted"]) <= row["decision_mismatches"],
        "unexplained decision change",
    )
    for field in ("first", "exact"):
        observed, reference = row[field], expected["joint_" + field]
        changed = row[field + "_mismatches"]
        combined = observed + reference
        report.need(
            abs(observed - reference) <= changed <= min(combined, 2 * n - combined)
            and (combined - changed) % 2 == 0,
            "impossible paired outcome counts",
        )
    for field in _LOSSES:
        error = row[f"max_{field}_error"]
        report.need(
            type(error) is float
            and math.isfinite(error)
            and error >= 0
            and (error > _TOLERANCE) == bool(row[field + "_mismatches"]),
            "unmatched numerical discrepancy",
        )
    for group, costs in (("bank", _BANK), ("work", _WORK)):
        bad = row[group + "_mismatches"]
        # Correct queries contribute their prescribed work. Multiple incorrect
        # queries may offset each other. A single error changes a total.
        changed = any(row[k] != n * rate for k, rate in costs.items())
        report.need(
            all(row[k] >= (n - bad) * rate for k, rate in costs.items())
            and (bad > 1 or changed == bool(bad)),
            "unmatched execution work",
        )


def _execution(data, totals):
    _keys(data, ("linked", "single", "overall", "tolerance_nats", "passed"))
    report.need(
        type(data["tolerance_nats"]) is float and data["tolerance_nats"] == _TOLERANCE,
        "changed execution tolerance",
    )
    a, b, total = data["linked"], data["single"], data["overall"]
    _panel(a, totals["linked"], 32, 512)
    _panel(b, totals["single"], 40, 240)
    _keys(total, (*_COUNTS, *_MAXIMA, "passed"))
    passed = a["passed"] and b["passed"]
    report.need(
        all(type(total[k]) is int and total[k] == a[k] + b[k] for k in _COUNTS)
        and all(type(total[k]) is float and total[k] == max(a[k], b[k]) for k in _MAXIMA)
        and total["passed"] is passed
        and data["passed"] is passed,
        "overall execution summary disagrees with the two panels",
    )
    return passed


def _verify(sidecar, raw=None):
    _keys(sidecar, _FIELDS)
    report.need(
        sidecar["parent_sha256"] == report.PUBLISH[report.G]
        and _pin(sidecar["reviewed_sha256"])
        and _pin(sidecar["receipt"]),
        "wrong direct evidence identity",
    )
    parent = report.load(report.G)
    report.verify(report.G, parent)
    verdict = _execution(sidecar["execution"], parent["results"]["totals"])
    reviewed = report.encode(
        dict(parent, receipt=sidecar["receipt"], execution=sidecar["execution"])
    )
    report.need(
        report.sha(reviewed) == sidecar["reviewed_sha256"] and (raw is None or raw == reviewed),
        "review does not reproduce the frozen generation results",
    )
    return verdict


def verify(sidecar):
    """Return the independent execution verdict. Inconsistent evidence raises ValueError."""
    return _verify(sidecar)


def export(a, b, receipt):
    """Keep matching reviews, including well-formed negative execution evidence."""
    report.need(
        _pin(receipt)
        and all(isinstance(p, Path) and p == p.resolve() and p.is_file() for p in (a, b))
        and not a.samefile(b),
        "expected a receipt and two distinct review files",
    )
    raw = a.read_bytes()
    digest = report.sha(raw)
    second = report.read(b, digest)
    _keys(second, report.FIELDS)
    report.need(second["receipt"] == receipt, "different execution receipt")
    sidecar = dict(
        parent_sha256=report.PUBLISH[report.G],
        reviewed_sha256=digest,
        receipt=receipt,
        execution=second["execution"],
    )
    _verify(sidecar, raw)
    return sidecar
