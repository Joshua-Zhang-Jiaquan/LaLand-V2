"""Deterministic synthetic families. Only the visible prefix crosses the reader boundary."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
import json

import numpy as np

VERSION = "synthetic-layout-transfer-v1"
FAMILIES = 16
SEED = 20270107
PAGE = 16
BLOCK = 32
SPAN = 4096
WIDTH = SPAN - BLOCK
VOCAB = 248070
OFFSETS = tuple(range(5))
SHIFTS = tuple(range(9))
CONDITIONS = ("direct", "rival", "revision", "stale_first", "missing", "missing_rival", "indirect")
DESIGN = tuple(product(CONDITIONS, OFFSETS, SHIFTS))
MISSING = ("missing", "missing_rival")
REVISIONS = ("revision", "stale_first")
MANIFEST = Path(__file__).with_name("manifest.json")
PIN = "a8fdf05e06108bae193ae74a1df4ed57bb6de6ff813fbbcd19fe63c6efdb38e0"


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Label:
    condition: str
    offset: int
    shift: int
    answer: tuple
    required: tuple
    old: tuple
    removed_foil: tuple


def _page(record, pad, offset):
    """Move an intact record through four fixed fillers without changing page contents."""
    return np.r_[pad[:offset], record, pad[offset:]]


def _family(i):
    require(type(i) is int and 0 <= i < FAMILIES, "invalid family")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, i])))
    # The same ID distribution supplies background and all semantic roles.
    values = rng.choice(VOCAB, WIDTH + 44, replace=False).astype("<i4")
    doc = values[:WIDTH].reshape(-1, PAGE)
    key, answer, old, alias, foil, fake, filler = np.split(values[WIDTH:], [8, 12, 16, 24, 28, 36])
    # Spread reply pages over 16 strata. Alternate whether the companion is newer.
    stratum = (13 * i + 3) % FAMILIES
    edges = np.linspace(12, len(doc) - 16, FAMILIES + 1, dtype=int)
    reply = int(rng.integers(edges[stratum], edges[stratum + 1]))
    prior = int(rng.integers(2, reply - 2))
    companion = prior if i % 2 else int(rng.integers(reply + 3, len(doc) - 3))

    for j in rng.permutation(len(DESIGN)):
        condition, offset, shift = DESIGN[j]
        p = doc.copy()
        p[-1] = np.r_[filler[: 8 - shift], key, filler[8 - shift :]]
        required = (reply,)
        if condition in MISSING:
            record = np.r_[fake, foil]
            required = ()
        elif condition == "indirect":
            record = np.r_[alias, answer]
            p[companion] = np.r_[key, alias]
            required = (companion, reply)
        else:
            record = np.r_[key, answer]
        p[reply] = _page(record, doc[reply, :4], offset)
        if condition in ("direct", "missing"):
            p[companion, :3] = key[:3]
        elif condition in ("rival", "missing_rival"):
            # Stronger surface overlap but the key is incomplete. Same page at all shifts.
            p[companion] = np.r_[filler[:4], key[:7], fake[-1], filler[4:]]
        elif condition in REVISIONS:
            pad = doc[prior, :4].copy()
            if condition == "stale_first":
                pad[:2] = filler[:2]
            p[prior] = _page(np.r_[key, old], pad, offset)
        label = Label(
            condition,
            offset,
            shift,
            tuple(map(int, answer)),
            required,
            tuple(map(int, old)) if condition in REVISIONS else (),
            tuple(map(int, foil)) if condition in MISSING else (),
        )
        yield p.reshape(-1), label


def _fingerprint(cases):
    h = sha256()
    for x, label in cases:
        h.update(x.astype("<i4", copy=False).tobytes())
        h.update(json.dumps(vars(label), sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def manifest():
    return dict(
        version=VERSION,
        split="synthetic-development",
        seed=SEED,
        families=FAMILIES,
        span=SPAN,
        prefix=WIDTH,
        page=PAGE,
        answer_slots=4,
        source_offsets=list(OFFSETS),
        query_left_shifts=list(SHIFTS),
        conditions=list(CONDITIONS),
        per_family=len(DESIGN),
        trials=FAMILIES * len(DESIGN),
        bootstrap=dict(draws=10000, seed=2027, unit="family"),
        commitments=[_fingerprint(_family(i)) for i in range(FAMILIES)],
    )


def registered():
    raw = MANIFEST.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "unregistered family manifest")
    locked = json.loads(raw)
    require(locked == manifest(), "changed synthetic design or family")
    return locked


def families():
    locked = registered()
    for i, expected in enumerate(locked["commitments"]):
        cases = list(_family(i))
        require(
            len(cases) == len(DESIGN) and _fingerprint(cases) == expected,
            "changed synthetic family",
        )
        yield cases
