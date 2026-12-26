"""Reconstruct 4K pilot group sizes from a frozen ledger. No token data or GPU needed."""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from itertools import groupby
from pathlib import Path

WINDOWS, WORLD, CONTEXT = 128, 8, 4096
LAYOUTS = ((16, 7), (16, 8), (8, 7), (8, 8))


def largest(rows, micro, floor):
    """Mirror hl_train.run_steps, group_batch (unbounded at 4K), and collate."""
    groups = defaultdict(list)
    for win, length in rows:
        key = (win % WORLD, (win % WINDOWS) // (WORLD * micro),
               max(floor, (length - 1).bit_length()))
        groups[key].append(length)
    peak = max(groups, key=lambda key: len(groups[key]) * max(groups[key]))
    lengths = groups[peak]
    return dict(rank=peak[0], accumulation_index=peak[1], power=peak[2],
                pieces=len(lengths), width=max(lengths), real_positions=sum(lengths),
                padded_positions=len(lengths) * max(lengths))


def scan(db, first, last):
    rows = db.execute(
        "SELECT win,n FROM pieces WHERE split='train' AND win>=? AND win<? ORDER BY win,rowid",
        ((first - 1) * WINDOWS, last * WINDOWS),
    )
    peaks = {layout: [] for layout in LAYOUTS}
    expected = first
    for step, group in groupby(rows, key=lambda r: r[0] // WINDOWS + 1):
        batch = list(group)
        sizes = defaultdict(int)
        for win, n in batch:
            if not 0 < n <= CONTEXT:
                raise ValueError(f"Invalid length at step {step}")
            sizes[win] += n
        if step != expected or len(sizes) != WINDOWS or max(sizes.values()) > CONTEXT:
            raise ValueError(f"Invalid or missing windows at step {expected}")
        for layout, values in peaks.items():
            values.append(dict(step=step, **largest(batch, *layout)))
        expected += 1
    if expected != last + 1:
        raise ValueError(f"Missing step {expected}")
    for (micro, floor), values in peaks.items():
        yield dict(first=first, last=last, micro=micro, accumulation=16 // micro,
                   min_power=floor, maximum=max(values, key=lambda v: v["padded_positions"]),
                   steps_at_least_65536=sum(v["padded_positions"] >= 65536 for v in values),
                   sample=[v for v in values if 2031 <= v["step"] <= 2033])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    ledger = parser.parse_args().ledger.resolve()
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
        result = [entry for span in [(1251, 2000), (2001, 3815)] for entry in scan(db, *span)]
    print(json.dumps(result, indent=2))
