"""Optional private conflict diagnostic. Never run by the training evaluator.

Reuse the pilot generator, moving the later write and unrelated control far
from the query. In half of the cases the unrelated write is more recent.
Measure revision and preservation separately on the same source material.
"""

import math

import torch

from confirmation_training.binding import bind
from data import check
from evaluation import development as dev
from evaluation.long_context import digest, is_hash

from . import layout

VERSION = "cycle-four-conflicting-writes-v1"
FIRST = 20


def _ordinal(d, j):
    return 50000 + (7 * j + 3 * d) % 20


def _positions(ordinal):
    slot = ordinal - 50000
    check(type(slot) is int and 0 <= slot < 20, "conflict ordinal")
    primary = (4 + 2 * slot) * 128
    pair = ((70 + slot) * 128, (90 + slot) * 128)
    return (primary, *(pair[::-1] if slot % 2 else pair))


def _probe(doc, n, ordinal, seed):
    check(n == layout.WIDTH and len(doc) == n, "diagnostic width")
    x, y, old = dev.probe(doc, n, ordinal, seed)
    primary, update, unrelated = _positions(ordinal)
    # Copy the generated records before restoring the underlying document.
    # The primary record may otherwise overlap its own future replacement.
    payload = x[[0, 2, 3], old : old + 12].copy()
    revision = x[2:, -128:-116].copy()
    other = x[2:, -256:-244].copy()
    x[:, old : old + 12] = doc[old : old + 12]
    x[:, -128:-116] = doc[n - 160 : n - 148]
    x[:, -256:-244] = doc[n - 288 : n - 276]
    x[[0, 2, 3], primary : primary + 12] = payload
    x[2:, update : update + 12] = revision
    x[2:, unrelated : unrelated + 12] = other
    return x, y, primary


_trial = bind(dev.retrieval_row.__wrapped__, probe=_probe)


def _pin(trials):
    check(
        [(r["domain"], r["id"]) for r in trials]
        == [(d, j) for d in dev.DOMAINS[:2] for j in range(20)]
        and all(is_hash(r["source"]) for r in trials)
        and len({r["source"] for r in trials}) == 40,
        "conflict inventory",
    )
    return digest(dict(version=VERSION, panel=layout.PANEL, sources=[r["source"] for r in trials]))


def commitment(root):
    docs = layout._documents(root)
    trials = []
    for d, domain in enumerate(dev.DOMAINS[:2]):
        for j in range(20):
            ordinal = _ordinal(d, j)
            x, _, _ = _probe(docs[d, FIRST + j], layout.WIDTH, ordinal, 4200 + d * 100 + ordinal)
            trials.append(dict(domain=domain, id=j, source=dev._digest(x)))
    return _pin(trials)


@torch.no_grad()
def evaluate(m, root, rank, world):
    check(
        not m.training and type(rank) is type(world) is int and 0 <= rank < world <= 8,
        "diagnostic request",
    )
    docs = layout._documents(root)
    rows = []
    for d in range(2):
        for j in range(rank, 20, world):
            trial = _trial(m, docs[d, FIRST + j], layout.WIDTH, d, _ordinal(d, j))
            rows.append(dict(trial, id=j))
    return dict(version=VERSION, rank=rank, world=world, trials=rows)


def aggregate(parts, *, expected):
    """Return case-free counts only. Supply a separately approved commitment."""
    check(
        0 < len(parts) <= 8
        and sorted(p["rank"] for p in parts) == list(range(len(parts)))
        and all(
            p["world"] == len(parts)
            and p["version"] == VERSION
            and all(r["id"] % len(parts) == p["rank"] for r in p["trials"])
            for p in parts
        ),
        "invalid conflict shards",
    )
    rows = dev._ordered(parts, "trials", dev.DOMAINS[:2], 20)
    check(_pin(rows) == expected, "conflict cases changed")
    fields = ("exact", "removed", "latest", "stale", "unrelated")
    check(
        all(
            all(type(r[k]) is int and r[k] in (0, 1) for k in fields)
            and r["latest"] + r["stale"] <= 1
            and math.isfinite(r["nll"])
            and r["nll"] >= 0
            for r in rows
        ),
        "invalid conflict outcome",
    )
    languages = {}
    for domain in dev.DOMAINS[:2]:
        subset = [r for r in rows if r["domain"] == domain]
        counts = {k: sum(r[k] for r in subset) for k in fields}
        languages[domain] = dict(
            **counts,
            trials=len(subset),
            net=counts["exact"] - counts["removed"],
            revised_and_preserved=sum(r["latest"] * r["unrelated"] for r in subset),
            revised_given_initial=(
                sum(r["exact"] * r["latest"] for r in subset) / counts["exact"]
                if counts["exact"]
                else None
            ),
        )
    return dict(version=VERSION, languages=languages)
