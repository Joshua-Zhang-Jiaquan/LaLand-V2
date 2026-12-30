"""Matched synthetic contexts in the frozen layout-transfer family order.

Each family digest streams one record at a time. Append the short, neutral and
crowded flat little-endian int32 bytes, then the original compact sorted-key
JSON label. All lengths and ordering are fixed by the registered design.
Only the bytes-backed arrays are inputs to retrieval.
"""

from hashlib import sha256
import json
import re

import numpy as np

from layout_transfer import panel as base
from layout_transfer.panel import require

PAGE = 16
WIDTH = 4064
VOCAB = 248070
INSERT = 768 * PAGE
DTYPE = np.dtype("<i4")
SEED = 20261230


def _audit(i, cases):
    """Check semantic roles and form a single vocabulary mask for the whole family."""
    occupied = np.zeros(VOCAB, dtype=bool)
    table = {}
    for x, y in cases:
        require(
            x.dtype == DTYPE
            and x.shape == (WIDTH,)
            and x.min() >= 0
            and x.max() < VOCAB
            and type(y) is base.Label
            and type(y.shift) is type(y.offset) is int
            and type(y.required) is tuple
            and all(type(j) is int and 0 <= j < WIDTH // PAGE - 1 for j in y.required),
            "invalid registered prefix or label",
        )
        for ids, width in (
            (y.answer, 4),
            (y.old, 4 if y.condition in base.REVISIONS else 0),
            (y.removed_foil, 4 if y.condition in base.MISSING else 0),
        ):
            require(
                type(ids) is tuple
                and len(ids) == width
                and all(type(v) is int and 0 <= v < VOCAB for v in ids),
                "invalid answer IDs",
            )
        occupied[x] = True
        occupied[list(y.answer + y.old + y.removed_foil)] = True
        table[y.condition, y.offset, y.shift] = x.reshape(-1, PAGE), y
    require(len(cases) == 315 and table.keys() == set(base.DESIGN), "incomplete layouts")

    direct, label = table["direct", 0, 0]
    indirect, link = table["indirect", 0, 0]
    missing, absent = table["missing", 0, 0]
    revision, update = table["revision", 0, 0]
    require(len(label.required) == 1 and len(link.required) == 2, "wrong support width")
    reply, anchor = label.required[0], link.required[0]
    require(anchor != reply and (anchor < reply) == bool(i % 2), "wrong anchor order")
    answer, old, foil = label.answer, update.old, absent.removed_foil
    locations = np.flatnonzero(revision == old[0])
    require(len(locations) == 1, "ambiguous stale value")
    prior, column = divmod(int(locations[0]), PAGE)
    require(column == 8 and prior < reply, "wrong revision order")

    filler, key = direct[-1, :8], direct[-1, 8:]
    alias, fake = indirect[anchor, 8:], missing[reply, :8]
    roles = np.concatenate((key, answer, old, alias, foil, fake, filler))
    require(len(np.unique(roles)) == 44, "overlapping roles")
    role = np.zeros(VOCAB, dtype=np.uint8)
    for j, values in enumerate((answer, old, foil), 1):
        role[list(values)] = j
    for (condition, offset, shift), (pages, y) in table.items():
        miss, stale = condition in base.MISSING, condition in base.REVISIONS
        linked = condition == "indirect"
        required = () if miss else ((anchor, reply) if linked else (reply,))
        counts = np.bincount(role[pages.ravel()], minlength=4)
        require(
            y.required == required
            and y.answer == answer
            and y.old == (old if stale else ())
            and y.removed_foil == (foil if miss else ())
            and counts[1:].tolist() == [0 if miss else 4, 4 if stale else 0, 4 if miss else 0],
            "wrong support, stale value or missing-evidence leakage",
        )
        record = pages[reply, offset : offset + 12]
        require(
            np.array_equal(pages[-1, 8 - shift : 16 - shift], key)
            and np.array_equal(record[:8], fake if miss else (alias if linked else key))
            and tuple(record[8:]) == (foil if miss else answer),
            "query or binding moved",
        )
        if linked:
            require(np.array_equal(pages[anchor], np.r_[key, alias]), "wrong alias")
        if stale:
            require(
                np.array_equal(pages[prior, offset : offset + 12], np.r_[key, old]),
                "wrong revision",
            )
    return occupied, key


def _insertions(i, occupied, key):
    rng = np.random.Generator(np.random.PCG64([SEED, i, 768]))
    neutral = rng.choice(np.flatnonzero(~occupied), INSERT, replace=False).astype(DTYPE)
    crowded = neutral.copy()
    pages = crowded.reshape(-1, PAGE)
    pages[[740, 757], :7] = key[:7]
    pages[[741, 758], :7] = key[1:]
    return neutral, crowded


def _verify(occupied, key, neutral, crowded):
    require(
        all(x.shape == (INSERT,) and x.dtype == DTYPE for x in (neutral, crowded))
        and neutral.min() >= 0
        and neutral.max() < VOCAB
        and len(np.unique(neutral)) == INSERT
        and not occupied[neutral].any(),
        "nonunique or contaminated fill",
    )
    # Each seven-ID run has at least nine disjoint filler IDs before the next.
    # Together the runs supply two copies of each adjacent pair without a full key.
    changed = np.flatnonzero(neutral != crowded)
    slots = PAGE * np.array([740, 741, 757, 758])[:, None] + np.arange(7)
    require(
        np.array_equal(changed, slots.ravel())
        and np.array_equal(crowded[changed], np.tile(np.r_[key[:7], key[1:]], 2)),
        "wrong partial-match intervention",
    )


def _build(i, pin, collect):
    cases = list(base._family(i))
    require(base._fingerprint(cases) == pin, "changed original family")
    occupied, key = _audit(i, cases)
    inserts = _insertions(i, occupied, key)
    _verify(occupied, key, *inserts)
    raw = tuple(fill.tobytes() for fill in inserts)
    h, rows = sha256(), []
    for x, label in cases:
        small = x.tobytes()
        head, tail = small[: -PAGE * DTYPE.itemsize], small[-PAGE * DTYPE.itemsize :]
        short = np.frombuffer(small, DTYPE)
        long = tuple(np.frombuffer(b"".join((head, fill, tail)), DTYPE) for fill in raw)
        for prefix, fill in zip(long, inserts, strict=True):
            require(
                prefix.shape == (WIDTH + INSERT,)
                and np.array_equal(prefix[: WIDTH - PAGE], short[:-PAGE])
                and np.array_equal(prefix[WIDTH - PAGE : -PAGE], fill)
                and np.array_equal(prefix[-PAGE:], short[-PAGE:]),
                "extension moved an original page or changed the intervention",
            )
        triple = (short, *long)
        for prefix in triple:
            h.update(prefix)
        h.update(json.dumps(vars(label), sort_keys=True, separators=(",", ":")).encode())
        if collect:
            rows.append((triple, label))
    return h.hexdigest(), rows


def _pins():
    locked = base.registered()
    require(
        base.VOCAB == VOCAB
        and locked["families"] == 16
        and locked["page"] == PAGE
        and locked["prefix"] == WIDTH
        and locked["per_family"] == 315,
        "wrong frozen family design",
    )
    return tuple(locked["commitments"])


def _digests(pins):
    return [_build(i, pin, False)[0] for i, pin in enumerate(pins)]


def commitments():
    """Rebuild all 16 digests from scratch, streaming the expanded rows."""
    return _digests(_pins())


def families(expected):
    """Preflight the complete panel, then verify each materialized family before release."""
    require(
        type(expected) in (list, tuple)
        and len(expected) == 16
        and all(type(x) is str and re.fullmatch("[0-9a-f]{64}", x) for x in expected)
        and len(set(expected)) == 16,
        "invalid extension commitments",
    )
    expected = tuple(expected)
    pins = _pins()
    require(tuple(_digests(pins)) == expected, "unregistered extension")
    for i, pin in enumerate(pins):
        digest, rows = _build(i, pin, True)
        require(digest == expected[i], "extension changed after preflight")
        yield rows
        del rows
