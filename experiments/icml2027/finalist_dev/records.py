"""CPU-only adapters for authenticated byte strings. No path or data discovery."""

import hashlib
import json

from data import check
from . import clocks


def _json(line):
    def unique(items):
        check(len(dict(items)) == len(items), "duplicate record field")
        return dict(items)

    def reject(value):
        raise ValueError("nonfinite record")

    return json.loads(line, object_pairs_hook=unique, parse_constant=reject)


def _rows(raw, sha256):
    check(
        type(raw) is bytes and raw.endswith(b"\n") and hashlib.sha256(raw).hexdigest() == sha256,
        "uncommitted or altered log",
    )
    return [_json(line) for line in raw.splitlines()]


def timeline(training, costs, *, expected_training, expected_costs):
    """Verify immutable trainer files and return only clocks, event steps and commitments."""
    return clocks.compact(_rows(training, expected_training), _rows(costs, expected_costs))


def progress(training, *, expected_training, screen, target, tolerance=0.02):
    """Update the estimate from a complete observed prefix. Never used for selection."""
    import statistics

    rows = _rows(training, expected_training)
    lo, hi = clocks.bounds(target, tolerance)
    check(
        clocks.SCREEN <= len(rows) <= clocks.END
        and rows[clocks.SCREEN - 1]["hours"] == screen["hours"]
        and all(
            r["step"] == i and r["tokens"] == clocks.PER_STEP * i and clocks.positive(r["hours"])
            for i, r in enumerate(rows, 1)
        ),
        "inconsistent training prefix",
    )
    costs = [r["hours"] for r in rows]
    check(all(a < b for a, b in zip(costs, costs[1:])), "nonmonotone training prefix")
    intervals = [costs[i] - costs[i - 1] for i in range(1, len(rows)) if i % 128 and (i + 1) % 128]
    rate = statistics.median(intervals[-32:])
    current = costs[-1] + screen["teacher_hours"]
    return dict(
        split="development",
        estimate_only=True,
        step=len(rows),
        total_hours=current,
        target=lo,
        upper=hi,
        hours_per_ordinary_update=rate,
        estimated_updates_to_lower=(lo - current) / rate,
        estimated_updates_to_upper=(hi - current) / rate,
        next_regular_checkpoint=min((len(rows) // 128 + 1) * 128, clocks.END),
    )
