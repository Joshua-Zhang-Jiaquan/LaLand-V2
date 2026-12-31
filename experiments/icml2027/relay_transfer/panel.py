"""Deterministic two-chain prefixes. Keep scoring metadata outside the reader."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import permutations
from typing import Iterator, NamedTuple

import numpy as np

VERSION = "relay-transfer-16k-v1"
SEED = 42
FAMILIES = 32
SPAN, BLOCK, PAGE, VOCAB = 16384, 32, 16, 248070
WIDTH = SPAN - BLOCK
# Query suffix length, bridge length, anchor record offset.
STRATA = (
    (4, 4, 0),
    (4, 4, 1),
    (5, 5, 2),
    (7, 4, 1),
    (4, 8, 0),
    (8, 4, 0),
    (5, 10, 1),
    (10, 5, 0),
)
CROWD_FAMILIES = (1, 5, 10, 15, 17, 19, 26, 28)
NEGATIVES = ("gap", "broken", "ambiguous")
CROWD = ("crowd_early", "crowd_late")
CONDITIONS = ("main", *NEGATIVES, *CROWD)
PIN = "68138463f059252207132ca7df0d35b27b89a3d76cb4c7633ccd5ccc356ee3a7"


@dataclass(frozen=True)
class Label:
    """Scorer-only metadata. Empty answer and support denote a diagnostic negative."""

    family: int
    condition: str
    q: int
    x: int
    stratum: int
    k: int
    h: int
    a_offset: int
    b_offset: int
    anchor: int
    reply: int
    other_reply: int
    foil_page: int
    conflict_page: int
    required: tuple[int, ...]
    answer: tuple[int, ...]
    payload: tuple[int, ...]
    other: tuple[int, ...]
    foil: tuple[int, ...]
    conflict: tuple[int, ...]
    tail: tuple[int, ...]


class _Sites(NamedTuple):
    a: tuple
    b: tuple
    rival: tuple
    foil: tuple
    clash: tuple
    early: tuple
    late: tuple
    offset: int


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _rng(family, stream):
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([SEED, 16384, family, stream]))
    )


def _sites(family):
    """Permute roles over distinct blocks in two distance bands, independent of token IDs."""
    rng = _rng(family, 0)
    rep = family // len(STRATA)
    _, h, _ = STRATA[family % len(STRATA)]
    offset = (0, (12 - h) // 2, 12 - h, int(rng.integers(13 - h)))[rep]
    a, b, rival, foil, clash = [[None, None] for _ in range(5)]
    # Independently permute the three competitor order bits over families.
    order_bits = int(_rng(0, 2).permutation(FAMILIES)[family])
    for i in range(2):
        # Two worlds cross a local pairing with a distant pairing. The two
        # local records have opposite chronology, as do the two distant ones.
        origin = (96, 548)[i ^ (rep % 2)]
        slots = origin + 2 * rng.choice(56, size=5, replace=False) + rng.integers(2, size=5)
        j = i ^ (rep // 2)
        chronology = bool(i ^ (rep % 2) ^ ((family // 4) % 2))
        desired = (chronology, *(bool(i ^ ((order_bits >> t) & 1)) for t in range(3)))
        orders = [
            (u, v, r, z, w)
            for u, v, r, z, w in permutations(range(5))
            if (u < v, r < u, z < v, w < v) == desired
        ]
        order = orders[int(rng.integers(len(orders)))]
        a[i], b[j], rival[i], foil[j], clash[j] = map(int, np.sort(slots)[list(order)])
    early = rng.choice(56, size=4, replace=False) + 8
    late = rng.choice(160, size=4, replace=False) + 800
    return _Sites(*(tuple(map(int, s)) for s in (a, b, rival, foil, clash, early, late)), offset)


def _near(values):
    """A central transposition preserves the entire token multiset."""
    result = values.copy()
    i = (len(values) - 2) // 2
    result[i : i + 2] = values[i : i + 2][::-1]
    return result


def _family(family):
    k, h, offset = STRATA[family % len(STRATA)]
    loc = _sites(family)
    rng = _rng(family, 1)
    # A fresh random vocabulary permutation prevents fixed role-specific ID
    # bands. Background has repetitions, with no accidental named ID aliases.
    pool = rng.permutation(VOCAB)
    key, link, payload, foil, conflict, tail, rival_tail = np.split(
        pool[: 2 * (k + h) + 40],
        2 * np.array([k, k + h, k + h + 4, k + h + 8, k + h + 12, k + h + 16]),
    )
    key = key.reshape(2, k)
    link = link.reshape(2, h)
    payload, foil, conflict, tail, rival_tail = (
        row.reshape(2, 4) for row in (payload, foil, conflict, tail, rival_tail)
    )
    base = rng.choice(pool[2 * (k + h) + 40 :], size=(WIDTH // PAGE, PAGE)).astype("<i4")
    b = loc.offset
    for j in range(2):
        for page, phrase, reply in (
            (loc.b[j], link[j], payload[j]),
            (loc.foil[j], _near(link[j]), foil[j]),
            (loc.clash[j], np.roll(link[j], 1), conflict[j]),
        ):
            base[page, b : b + h + 4] = np.r_[phrase, reply]
        rival = np.r_[_near(key[j]), _near(link[j]), rival_tail[j]][: PAGE - offset]
        base[loc.rival[j], offset : offset + len(rival)] = rival

    def emit(condition, q, x):
        doc = base.copy()
        doc[-1, -k:] = key[q]
        a = offset
        if condition == "gap" and offset + k + h == PAGE:
            a -= 1
        for i in range(2):
            anchor = doc[loc.a[i]]
            record = np.r_[key[i], link[i ^ x], tail[i]][: PAGE - offset]
            anchor[offset : offset + len(record)] = record
            if condition == "gap":
                # Insert a filler between K and H without changing the bag.
                if a == offset:
                    anchor[a + k :] = np.roll(anchor[a + k :], 1)
                else:
                    anchor[a : a + k + 1] = np.roll(anchor[a : a + k + 1], -1)
            elif condition == "broken":
                part = doc[loc.b[i], b + h - 2 : b + h]
                part[:] = part[::-1].copy()
            elif condition == "ambiguous":
                doc[loc.clash[i], b : b + h] = link[i]
            elif condition in CROWD:
                pairs = np.stack((link[i, :-1], link[i, 1:]), axis=1)[::-1].reshape(-1)
                for t in (2 * i, 2 * i + 1):
                    early, late = loc.early[t], loc.late[t]
                    doc[early, : len(pairs)] = pairs
                    if condition == "crowd_late":
                        doc[[early, late]] = doc[[late, early]]

        def ids(x):
            return tuple(map(int, x))

        j = q ^ x
        end = a + k + h + int(condition == "gap")
        positive = condition not in NEGATIVES
        label = Label(
            family=family,
            condition=condition,
            q=q,
            x=x,
            stratum=family % len(STRATA),
            k=k,
            h=h,
            a_offset=a,
            b_offset=b,
            anchor=loc.a[q],
            reply=loc.b[j],
            other_reply=loc.b[1 - j],
            foil_page=loc.foil[j],
            conflict_page=loc.clash[j],
            required=(loc.a[q], loc.b[j]) if positive else (),
            answer=ids(payload[j]) if positive else (),
            payload=ids(payload[j]),
            other=ids(payload[1 - j]),
            foil=ids(foil[j]),
            conflict=ids(conflict[j]),
            tail=ids(doc[loc.a[q], end : end + 4]) if end <= 12 else (),
        )
        # A fresh bytes owner prevents a reader from recovering the family
        # buffers through a writable view or a NumPy base array.
        prefix = np.frombuffer(doc.tobytes(), dtype="<i4")
        verify(prefix, label)
        return prefix, label

    return emit


def _locations(history, phrase):
    """All in-page matches, including ones at which no full reply would fit."""
    rows, starts = np.nonzero(history == phrase[0])
    return {
        (int(row), int(start))
        for row, start in zip(rows, starts, strict=True)
        if np.array_equal(history[row, start : start + len(phrase)], phrase)
    }


def verify(prefix: np.ndarray, label: Label) -> None:
    """Fail closed on inconsistent roles, ambiguous links, or unearned positive labels.

    Verify both chains by exhaustive in-page occurrence checks over visible
    IDs. No generated reference prefix, candidate shortlist or routing code is used.
    """
    _require(
        isinstance(prefix, np.ndarray)
        and prefix.shape == (WIDTH,)
        and prefix.dtype == np.dtype("<i4")
        and prefix.min() >= 0
        and prefix.max() < VOCAB,
        "invalid visible prefix",
    )
    _require(type(label) is Label, "missing score metadata")
    f, q, x, c = label.family, label.q, label.x, label.condition
    _require(
        type(f) is int
        and 0 <= f < FAMILIES
        and type(q) is int
        and q in (0, 1)
        and type(x) is int
        and x in (0, 1)
        and type(c) is str
        and c in CONDITIONS
        and (c == "main" or (q, x) == (0, 0))
        and (c not in CROWD or f in CROWD_FAMILIES),
        "invalid trial",
    )
    stratum = f % len(STRATA)
    k, h, a = STRATA[stratum]
    if c == "gap" and a + k + h == PAGE:
        a -= 1
    loc = _sites(f)
    b = loc.offset
    j = q ^ x
    actual = (
        label.stratum,
        label.k,
        label.h,
        label.a_offset,
        label.b_offset,
        label.anchor,
        label.reply,
        label.other_reply,
        label.foil_page,
        label.conflict_page,
    )
    _require(
        all(type(z) is int for z in actual)
        and actual
        == (stratum, k, h, a, b, loc.a[q], loc.b[j], loc.b[1 - j], loc.foil[j], loc.clash[j]),
        "wrong topology",
    )
    for value in (
        label.required,
        label.answer,
        label.payload,
        label.other,
        label.foil,
        label.conflict,
        label.tail,
    ):
        _require(type(value) is tuple and all(type(v) is int for v in value), "invalid record IDs")

    doc = prefix.reshape(-1, PAGE)
    history = doc[:-1]
    start = a + k + int(c == "gap")
    a0 = STRATA[stratum][2]
    _require(np.array_equal(doc[-1, -k:], history[loc.a[q], a : a + k]), "wrong query")
    for i in range(2):
        target = i ^ x
        anchor = history[loc.a[i]]
        key = anchor[a : a + k]
        link = anchor[start : start + h]
        _require(_locations(history, key) == {(loc.a[i], a)}, "nonunique full key")
        expected = {(loc.a[i], start)}
        if c != "broken":
            expected.add((loc.b[target], b))
        if c == "ambiguous":
            expected.add((loc.clash[target], b))
        _require(_locations(history, link) == expected, "wrong bridge support")
        if c == "gap":
            _require(
                _locations(history, anchor[a + k : a + k + h]) == {(loc.a[i], a + k)},
                "gap accidentally admits a link",
            )
        if c == "broken":
            swapped = np.r_[link[:-2], link[-1], link[-2]]
            _require(
                np.array_equal(history[loc.b[target], b : b + h], swapped), "wrong broken link"
            )
        if c != "ambiguous":
            _require(
                np.array_equal(history[loc.clash[target], b : b + h], np.r_[link[-1], link[:-1]]),
                "wrong partial link",
            )
        _require(
            np.array_equal(history[loc.rival[i], a0 : a0 + k], _near(key))
            and np.array_equal(history[loc.rival[target], a0 + k : a0 + k + h], _near(link))
            and np.array_equal(history[loc.foil[target], b : b + h], _near(link)),
            "wrong near-match foil",
        )
        if c in CROWD:
            positions = loc.early if c == "crowd_early" else loc.late
            for pos in positions[target * 2 : target * 2 + 2]:
                chunks = history[pos, : 2 * (h - 1)].reshape(-1, 2)
                _require(
                    np.array_equal(chunks[::-1], np.lib.stride_tricks.sliding_window_view(link, 2)),
                    "wrong crowd",
                )

    values = (
        (label.payload, label.reply),
        (label.other, label.other_reply),
        (label.foil, label.foil_page),
        (label.conflict, label.conflict_page),
    )
    for value, page in values:
        _require(
            len(value) == 4 and _locations(history, value) == {(page, b + h)}, "wrong continuation"
        )
    end = start + h
    tail = tuple(map(int, history[label.anchor, end : end + 4])) if end <= PAGE - 4 else ()
    _require(
        label.tail == tail and (not tail or all(tail != v for v, _ in values)), "wrong anchor tail"
    )
    if c in NEGATIVES:
        _require(label.required == label.answer == (), "diagnostic negative given an answer")
    else:
        _require(
            label.answer == label.payload and label.required == (label.anchor, label.reply),
            "wrong answer or support",
        )


def cases(
    family: int | None = None, *, include_crowd: bool = True
) -> Iterator[tuple[np.ndarray, Label]]:
    """Stream verified cases. Only the first element may be passed to a reader."""
    _require(family is None or (type(family) is int and 0 <= family < FAMILIES), "invalid family")
    _require(type(include_crowd) is bool, "invalid crowd flag")
    for f in range(FAMILIES) if family is None else (family,):
        emit = _family(f)
        for x in (0, 1):
            for q in (0, 1):
                yield emit("main", q, x)
        for condition in NEGATIVES:
            yield emit(condition, 0, 0)
        if include_crowd and f in CROWD_FAMILIES:
            for condition in CROWD:
                yield emit(condition, 0, 0)


def digest() -> str:
    """Bind every prefix and score record in canonical order using constant storage."""
    h = sha256((VERSION + "\n").encode("ascii"))
    for prefix, label in cases():
        h.update(prefix.tobytes())
        h.update(json.dumps(asdict(label), sort_keys=True, separators=(",", ":")).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def registered() -> str:
    actual = digest()
    _require(actual == PIN, "unregistered synthetic panel")
    return actual


if __name__ == "__main__":
    print(registered())
