"""Retain native discrepancies, require the analytic bound, and compare both estimates."""

import math
import numpy as np

from confirmation_training.binding import bind
from data import check
from guarded_neural import intervals as it, recheck
from .scoring import NATIVE_GUARD, ROUNDING


def checked_precision(row):
    value = row["precision"]
    check(
        set(value)
        == {"native_vs_dense", "wide_vs_dense", "failed_slots", "failed_blocks", "excess"},
        "different observation schema",
    )

    def numbers(x):
        return (
            type(x) is list
            and len(x) == 4
            and all(type(a) is float and a >= 0 and math.isfinite(a) for a in x)
        )

    a, b = value["native_vs_dense"], value["wide_vs_dense"]
    slots, blocks = value["failed_slots"], value["failed_blocks"]
    check(
        numbers(a)
        and numbers(b)
        and numbers(row["active"])
        and numbers(row["wide_active"])
        and 0 <= value["excess"] <= ROUNDING
        and max(b) <= ROUNDING
        and max(a) <= a[0] + value["excess"] + 1e-15,
        "unverified precision",
    )
    check(
        type(blocks) is int
        and 0 <= blocks <= 8
        and type(slots) is list
        and len(slots) == 4
        and all(
            type(x) is int and 0 <= x <= blocks * 4 and (x > 0) == (y > NATIVE_GUARD)
            for x, y in zip(slots, a, strict=True)
        )
        and sum(slots) >= blocks,
        "inconsistent native disagreement count",
    )
    for x, y, left, right in zip(row["active"], row["wide_active"], a, b, strict=True):
        check(abs(x - y) <= 32 * (left + right) + 1e-10, "incompatible reduction totals")
    return value


def aggregate(rows):
    values = [checked_precision(x) for x in rows]
    check(values, "empty precision summary")
    result = {
        "documents": len(values),
        "failed_blocks": sum(x["failed_blocks"] for x in values),
        "excess": max(x["excess"] for x in values),
    }
    for k in ("native_vs_dense", "wide_vs_dense", "failed_slots"):
        f = sum if k == "failed_slots" else max
        result[k] = {name: f(x[k][i] for x in values) for i, name in enumerate(it.ARMS)}
    return result


def view(records):
    """Project genuine FP64 checks into the frozen interval and top-token verifier."""
    rows = []
    for entry in records:
        new = dict(entry)
        for n in it.LENGTHS:
            docs = []
            for doc in entry[n]["results"]:
                item = dict(doc)
                error = checked_precision(doc)
                item["active"] = doc["wide_active"]
                item["max_dense_error"] = max(error["wide_vs_dense"])
                docs.append(item)
            new[n] = dict(entry[n], results=docs)
        rows.append(new)
    return rows


def native_inputs(records):
    # The two precisions have identical inactive sums, reversion counts and FP64 top tokens.
    # Validate those once through the frozen checker. Attach the actual native discrepancy
    # separately rather than labeling a corrected discrepancy as a native pass.
    _, idle, stats = it.captures(view(records))
    native = []
    for n in it.LENGTHS:
        rows = [doc for row in records for doc in row[n]["results"]]
        native.append([item["active"] for item in rows])
        stats[n]["max_dense_error"] = max(
            max(item["precision"]["native_vs_dense"]) for item in rows
        )
    value = np.asarray(native, dtype="float64")
    check(
        value.shape == (2, 256, 4) and (value > 0).all() and np.isfinite(value).all(), "native grid"
    )
    return value, idle, stats


def evaluate(rows):
    wide_rows = view(rows)
    wide = it.summarize(wide_rows)
    native = bind(it.summarize, captures=native_inputs)(rows)
    pairs = [(native, rows), (wide, wide_rows)]
    counts = [recheck.audit(data, result) for result, data in pairs]
    check(counts == [64, 64], "incomplete precision audit")
    evidence = {}
    for n in it.LENGTHS:
        docs = [r for item in rows for r in item[n]["results"]]
        evidence[n] = dict(overall=aggregate(docs), first_pair=aggregate(docs[:2]))
        totals = evidence[n]["overall"]
        check(
            max(totals["native_vs_dense"].values()) == native["lengths"][n]["max_dense_error"]
            and max(totals["wide_vs_dense"].values()) == wide["lengths"][n]["max_dense_error"],
            "different recorded maxima",
        )
    return dict(
        native=native,
        wide_active=wide,
        precision=evidence,
        intervals_verified=sum(counts),
        original_comparison_passed=all(
            v["overall"]["failed_blocks"] == 0 for v in evidence.values()
        ),
        primary_passed=all(v["primary_passed"] for v, _ in pairs),
        consider_generation=all(v["consider_generation"] for v, _ in pairs),
    )


def diagnostic(evidence):
    """Recheck the precise failure that led to this separate measurement."""
    for n, expected in (("4096", 0.00013896917602984615), ("16384", 0.00014475427494531345)):
        row = evidence[n]["first_pair"]
        check(
            row["documents"] == 2
            and row["failed_blocks"] == 15
            and all(abs(x - expected) < 1e-12 for x in row["native_vs_dense"].values())
            and max(row["wide_vs_dense"].values()) < 2e-14,
            "different initial failure",
        )
