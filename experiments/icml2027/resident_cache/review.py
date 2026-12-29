"""Recompute every K/V trace from interval lifetimes without importing a tensor library."""

from hashlib import sha256
import json
from pathlib import Path
import re

from cache_lifetime.account import account


SNAPSHOT = Path(__file__).with_name("evidence.json")
DIGEST = "d711f974f9297c2759b4e8b3ed2b28c0c59259b51635a78876b3af40c7b2edcf"


def _check(condition, why):
    if not condition:
        raise ValueError(why)


def _chunk_append(before, new):
    """Ranges with strict levels, as in the native paged history."""
    old = list(before)
    i, j = new
    while old:
        a, b = old[-1]
        _check(b == i, "noncontiguous cache")
        if (b - a).bit_length() > (j - i).bit_length():
            break
        i = a
        old.pop()
    return (*old, (i, j))


def _ledger(dense, n, cut, served, size):
    p = n - 256 if served else n
    history = prompt = entry = ()
    old = 0
    observed, single = [], []
    while old < n:
        i = min(p, old + cut) if old < p else old + 1
        if old >= p:
            if old == p:
                prompt = history
            if old % 32 == 0:
                entry = history
        if dense:
            new = ((0, i),)
            partials = set()
        else:
            start = old - old % 32
            pages = history[:-1] if start != old else history
            if i % 32:
                new = (*pages, (start, i))
            else:
                new = _chunk_append(pages, (start, i))
            partials = {(a, b) for a, b in history + new if b % 32}
        simultaneous = set(prompt + entry + history + new)
        observed.append([i, size * sum(b - a for a, b in simultaneous)])
        single.append([i, size * (n + sum(b - a for a, b in partials))])
        old, history = i, new
    return observed, single


def expected(family, batch, span, cut, served):
    dense = family == "dense"
    size = 128 * batch
    native, resident = _ledger(dense, span, cut, served, size)
    old = max(row[1] for row in native)
    new = max(row[1] for row in resident)
    native_positions = 2 * span - cut
    if served:
        native_positions = 4 * span - 289 if dense else span + 255
    _check(old == native_positions * size, "native peak formula")
    _check(new == (span + (61 if served and not dense else 0)) * size, "buffer peak formula")
    if cut == 4096:
        reference = account(span, family, "served" if served else "full")
        _check(reference.live * size == old and reference.calls == len(native), "native ledger")
    return dict(
        family=family,
        batch=batch,
        span=span,
        cut=cut,
        served=served,
        bytes_per_position=size,
        calls=len(native),
        native_peak=old,
        resident_peak=new,
        final_payload=span * size,
        counts=dict(allocations=4, written_bytes=span * size, allocated_bytes=span * size),
        timeline=sha256(json.dumps([native, resident], separators=(",", ":")).encode()).hexdigest(),
    )


def _strict_equal(a, b):
    # Avoid treating 1 and True, or 1.0 and 1, as interchangeable.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )


def review(report):
    _check(
        type(report) is dict
        and set(report) == {"synthetic", "approved", "torch", "device", "rows"},
        "fields",
    )
    _check(
        report["synthetic"] is True and report["approved"] is False and report["device"] == "cpu",
        "scope",
    )
    _check(type(report["torch"]) is str and report["torch"].strip(), "framework")
    keys = [
        (family, b, n, c, served)
        for n, c, b in ((2048, 1024, 1), (2048, 1024, 8), (16384, 4096, 1))
        for family in ("dense", "sparse", "hybrid")
        for served in (False, True)
    ]
    rows = report["rows"]
    _check(type(rows) is list and len(rows) == len(keys), "incomplete grid")
    for row, key in zip(rows, keys):
        _check(type(row) is dict, "bad row")
        digest = row.get("trajectory")
        _check(type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest), "trajectory digest")
        _check(_strict_equal(row, dict(expected(*key), trajectory=digest)), "receipt mismatch")
    return len(rows), sum(row["calls"] for row in rows)


def read(path=SNAPSHOT):
    raw = path.read_bytes()
    _check(sha256(raw).hexdigest() == DIGEST, "unrecognized receipt")
    return review(json.loads(raw))


if __name__ == "__main__":
    rows, calls = read()
    print(f"{rows} matched CPU comparisons and {calls} append points per implementation")
