"""Replay only an authenticated copy-path record with eager eight-byte postings."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from confirmation_training.binding import bind
from copy_path import analysis, run, table, require
from short_reader_262 import index
from suffix_cache import oracle

from . import Index, Library, binding
from .bench import check
from .panel_check import identity, metadata, validate


def _batch(seq, lib, counts):
    """Replay authenticated inputs with independent scans at every scored position."""
    n = len(seq)
    check(4096 <= n <= 524288)
    direct = index._rows(seq)
    check(len(direct) == 256)
    decisions = []
    with Index(n, library=lib) as cache:
        check(cache.storage_bytes == n * 8 + 24)
        prefix = n - 256
        for start in range(0, prefix, 4096):
            cache.extend(seq[start : min(start + 4096, prefix)].tolist())
        for j, expected in enumerate(direct):
            p = prefix + j
            check(cache.position == p)
            hits = cache.lookup()
            # The independent scan also ran inside the original index._rows.
            require(
                hits == expected == oracle._scan(seq[:p]), "packed posting mismatch"
            )
            decisions.append(hits)
            counts["postings"] += len(hits)
            counts["active"] += int(bool(hits))
            counts["queries"] += 1
            cache.append(int(seq[p]))
        check(cache.position == n and cache.storage_bytes == n * 8 + 24)
    counts["histories"] += 1
    counts["appends"] += n
    return decisions


def score_function(lib, counts):
    """Retain all existing functions except the per-prefix posting path."""

    def checked(seq):
        intact = counts["histories"] % 2 == 0
        before = counts["active"]
        rows = _batch(seq, lib, counts)
        if intact:
            counts["intact"] = counts.get("intact", 0) + counts["active"] - before
        return rows

    return bind(
        analysis.score,
        index=SimpleNamespace(_rows=checked, _posterior=index._posterior),
    )


def empty():
    return dict(appends=0, queries=0, histories=0, postings=0, active=0)


def replay(*, pilot, private, first, second, tracking, expected):
    source = identity()
    study = table.verify(tracking, expected)
    require(study["implementation"] == run.code(), "changed study")
    k = study["step"]
    args = (k, first, second, study["parent"], study["archive"], study["source"])
    old = run.checked(*args)
    local = run.archive(private, old)
    rows = run.panel(pilot, old)
    counts = dict(**empty(), intact=0)
    with TemporaryDirectory() as directory:
        score = score_function(Library(binding(directory)), counts)
        observations = [
            score(row, rows[i ^ 1], local[i], k) for i, row in enumerate(rows)
        ]
    actual = analysis.aggregate(observations, old)
    data = {**study, **actual}
    reconstructed = (
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    require(reconstructed == tracking.read_bytes(), "changed aggregate bytes")
    require(identity() == source, "implementation changed")
    result = dict(**metadata(study, expected), counts=counts)
    validate(result, study, expected)
    return result


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    for name in ("pilot", "private", "first", "second", "tracking"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--expected", required=True)
    print(
        json.dumps(
            replay(**vars(cli.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
