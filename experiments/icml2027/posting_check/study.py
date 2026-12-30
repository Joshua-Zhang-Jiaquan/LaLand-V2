"""Reconcile generated cases with the deployed index, the guard and a full oracle."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from bridge_probe.conditional import ConditionalIndex
from direct_match.guard import decide
from . import fixtures, guard, occupancy

HERE = Path(__file__).resolve().parent
DESIGN = "b8bb4a3b68df085eb7419dbad0a748ab62d26fb9f471f998ecc66529864d2c36"
FIELDS = ("original", "bounded", "pairs", "buckets", "posting_rows", "raw_pages", "overflow")
HIST = ("pairs", "buckets", "posting_rows", "raw_pages")


def require(value, msg):
    if not value:
        raise ValueError(msg)


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def source():
    previous = (
        "bridge_probe/__init__.py",
        "bridge_probe/conditional.py",
        "bridge_probe/index.py",
        "direct_match/__init__.py",
        "direct_match/guard.py",
    )
    hashes = {p: sha256((HERE.parent / p).read_bytes()).hexdigest() for p in previous}
    for suffix in (
        "__init__.py",
        "guard.py",
        "alternate.py",
        "fixtures.py",
        "occupancy.py",
        "study.py",
    ):
        hashes["posting_check/" + suffix] = sha256((HERE / suffix).read_bytes()).hexdigest()
    require(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN, "design changed")
    return dict(
        design=DESIGN,
        implementation=digest(hashes),
        generated=True,
        numpy=np.__version__,
        historical_data=False,
        model=False,
        hardware=False,
    )


def index_for(prefix, incremental):
    index = ConditionalIndex()
    if not incremental:
        index.extend(prefix)
    else:
        offset = 0
        for width in (16, 48, 208, 1792, 4096, 8192, len(prefix)):
            if offset < len(prefix):
                ids = prefix[offset : offset + width]
                index.extend(ids)
                offset += len(ids)
        require(offset == len(prefix), "missed prefix")
    require(index.size == len(prefix) // 16, "wrong page count")
    return index


def observe(case):
    name, x, src, start, length = case
    require(
        type(name) is str
        and name
        and type(x) is np.ndarray
        and x.dtype == np.int64
        and x.ndim == 1
        and 64 <= len(x) <= 16384
        and len(x) % 16 == 0
        and bool(np.all((0 <= x) & (x < 248070)))
        and type(src) is int
        and 0 <= src < len(x) // 16 - 1
        and type(length) is int
        and 5 <= length <= 12
        and type(start) is int
        and 0 <= start <= 12 - length,
        "wrong generated geometry",
    )
    pages = x.reshape(-1, 16)
    run = pages[src, start : start + length]
    query = pages[-1]
    require(
        any(np.array_equal(run, query[i : i + length]) for i in range(17 - length))
        and len(set(zip(run[:-1], run[1:], strict=True))) >= 4,
        "ineligible run",
    )
    expected = fixtures.oracle(case)
    require(
        set(expected) == set(FIELDS) | {"exact"}
        and all(type(expected[k]) is int for k in HIST)
        and all(type(expected[k]) is bool for k in ("exact", "original", "bounded", "overflow")),
        "invalid oracle fields",
    )
    for incremental in (False, True):
        index = index_for(x, incremental)
        # Isolate the eligible-match precondition with one irrelevant companion.
        # This replays just the original predicate with a supplied continuation.
        filler = next(i for i in range(33) if i not in query and i not in pages[src])
        pair = np.stack((pages[src], np.full(16, filler, dtype=np.int64)))
        end = start + length
        old = decide(query, pair, pages[src, end : end + 4], index.frequency)
        require(
            old.local
            and old.singleton == expected["original"]
            and old.probes == expected["buckets"],
            "different original singleton decision",
        )
        before = index.storage
        row = guard.assess(index, src, start, length)._asdict()
        require(
            set(row) == set(FIELDS)
            and all(type(row[k]) is type(expected[k]) and row[k] == expected[k] for k in FIELDS),
            "oracle discrepancy",
        )
        require(
            index.storage == before and np.array_equal(index.tokens[: index.size], pages),
            "persistent growth or mutation",
        )
        require(
            0 <= row["raw_pages"] <= row["posting_rows"] <= row["buckets"] <= row["pairs"] <= 11
            and (not row["overflow"] or row["posting_rows"] == 0)
            and row["original"] <= row["bounded"] <= expected["exact"]
            and (row["overflow"] or row["bounded"] == expected["exact"]),
            "violates page or safety bound",
        )
        del index
    return expected


def test_cases():
    names = set()
    summary = Counter()
    hist = {k: Counter() for k in HIST}
    observed = set()
    pin = sha256()
    for case in fixtures.cases():
        r = observe(case)
        require(case.name not in names, "reused case")
        names.add(case.name)
        pin.update(encode([case.name, case.source, case.start, case.length, len(case.prefix)]))
        pin.update(case.prefix.astype("<i8", copy=False).tobytes())
        observed.add((case.start, case.length))
        for field in HIST:
            hist[field][r[field]] += 1
        summary.update(
            {
                "cases": 1,
                "original": int(r["original"]),
                "bounded": int(r["bounded"]),
                "exact": int(r["exact"]),
                "rescued": int(r["bounded"] and not r["original"]),
                "overflow": int(r["overflow"]),
                "overflow_valid_omitted": int(r["overflow"] and r["exact"]),
                "repetitions": int(not r["exact"]),
                "wrong_acceptances": int(r["bounded"] and not r["exact"]),
                "shared_target_buckets": int(r["pairs"] > r["buckets"]),
                "reused_other_pages": int(r["posting_rows"] > r["raw_pages"]),
                "posting_bytes": 4 * r["posting_rows"],
                "raw_bytes": 64 * r["raw_pages"],
            }
        )
    require(
        observed == {(a, n) for n in range(5, 13) for a in range(13 - n)}
        and summary["cases"] == summary["exact"] + summary["repetitions"]
        and summary["bounded"] == summary["original"] + summary["rescued"]
        and summary["exact"] == summary["bounded"] + summary["overflow_valid_omitted"]
        and min(
            summary[k]
            for k in (
                "original",
                "rescued",
                "repetitions",
                "shared_target_buckets",
                "reused_other_pages",
                "overflow_valid_omitted",
            )
        )
        > 0,
        "missing generated controls",
    )
    return dict(
        totals=dict(summary),
        histogram={k: {str(v): n for v, n in bins.items()} for k, bins in hist.items()},
        input_sha256=pin.hexdigest(),
        offsets=len(observed),
        appends=["one_shot", "incremental"],
    )


def main():
    require(__debug__ and len(sys.argv) == 1, "no external inputs")
    record = source()
    result = dict(source=record, occupancy=occupancy.report(), generated=test_cases())
    require(record == source(), "source changed")
    sys.stdout.buffer.write(encode(result))


if __name__ == "__main__":
    main()
