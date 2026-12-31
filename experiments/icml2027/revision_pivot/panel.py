"""Matched whole-page relocations. Pure NumPy, with no data loader or reader."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

VERSION = "revision-pivot-v1"
LANGUAGES = ("english", "chinese")
DOCS = (23, 27, 31, 35)
SEED, WIDTH, PAGE, BLOCK, VOCAB = 42, 16384, 16, 32, 248070
TAIL = WIDTH - 2048


@dataclass(frozen=True)
class Label:
    """For the scorer only. Source positions use pages and the query cut uses tokens."""

    j: int
    cut: int
    query_start: int
    first: bool
    band: str
    pivot: int | None
    earlier: int
    later: int
    old: tuple[int, ...]
    answer: tuple[int, ...]
    announcement: tuple[int, ...]
    pivot_original_latest: bool | None


@dataclass(frozen=True, eq=False)
class World:
    index: int
    tokens: np.ndarray
    labels: tuple[Label, ...]
    fingerprint: str


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _ids(values):
    return tuple(map(int, values))


def _block(tokens, cut, query_start):
    # Exchange the descriptor before the key with same-length earlier
    # material in this very block. Both donor and recipient are visible.
    d = cut - 8 - query_start
    _check(0 < 2 * d <= BLOCK - 8, "descriptor and donor must be disjoint")
    block = tokens[cut - BLOCK : cut].copy()
    start = BLOCK - 8 - d
    donor = block[:d].copy()
    _check(not np.array_equal(donor, block[start:-8]), "unchanged descriptor")
    block[:d] = block[start:-8]
    block[start:-8] = donor
    return block


def prefix(world: World, j: int, control: bool = False) -> np.ndarray:
    """An immutable visible prefix. The backing bytes stop before the current answer."""
    _check(type(world) is World and type(j) is int and 0 <= j < 16, "wrong trial")
    _check(type(control) is bool, "expected a boolean prompt control")
    row = world.labels[j]
    data = world.tokens[: row.cut]
    if control:
        data = data.copy()
        data[-BLOCK:] = _block(world.tokens, row.cut, row.query_start)
    return np.frombuffer(data.tobytes(), dtype="<u4")


def canonical(prefix: np.ndarray, pair) -> tuple[int, int]:
    """Order the selected set by full visible content. Equal bytes keep input order."""
    _check(
        isinstance(prefix, np.ndarray)
        and prefix.ndim == 1
        and prefix.dtype.kind in "iu"
        and 0 < prefix.size <= WIDTH
        and prefix.size % BLOCK == 0
        and prefix.min() >= 0
        and prefix.max() < VOCAB,
        "invalid committed prefix",
    )
    _check(
        isinstance(pair, (list, tuple, np.ndarray))
        and np.ndim(pair) == 1
        and len(pair) == 2
        and all(
            (type(i) is int or isinstance(i, np.integer)) and 0 <= i < prefix.size // PAGE - 1
            for i in pair
        )
        and pair[0] != pair[1],
        "expected two distinct eligible pages",
    )
    pages = prefix.reshape(-1, PAGE)

    def key(i):
        data = np.ascontiguousarray(pages[i], dtype="<u4").tobytes()
        return sha256(data).digest(), data

    left, right = sorted(map(int, pair), key=key)
    return left, right


def _source(meta, tokens, annotations):
    _check(
        type(meta) is dict
        and meta.get("task") == "update"
        and meta.get("domain") in LANGUAGES
        and type(meta.get("id")) is int
        and meta["id"] in DOCS,
        "expected a registered linked update identity",
    )
    _check(
        isinstance(tokens, np.ndarray)
        and tokens.shape == (WIDTH,)
        and tokens.dtype.kind in "iu"
        and tokens.min() >= 0
        and tokens.max() < VOCAB,
        "invalid linked IDs",
    )
    _check(type(annotations) is list and len(annotations) == 16, "expected sixteen questions")
    x = np.ascontiguousarray(tokens, dtype="<u4")
    records, keys, values, markers = [], set(), set(), set()
    for j, ann in enumerate(annotations):
        _check(
            type(ann) is dict and set(ann) == {"answer", "evidence", "query_start"}, "wrong fields"
        )
        for name in ("answer", "evidence"):
            field = ann[name]
            _check(
                type(field) in (list, tuple)
                and len(field) == 2
                and all(type(i) is int for i in field),
                "wrong offsets",
            )
        cut, end = ann["answer"]
        old, new = ann["evidence"]
        start = ann["query_start"]
        _check(
            cut == TAIL + 128 * j + 96
            and end == cut + 4
            and type(start) is int
            and old % 128 == new % 128 == 0
            and 2 <= old // 128 <= 31
            and 40 <= new // 128 <= 77
            and start - new > 4096,
            "wrong linked geometry",
        )
        _block(x, cut, start)
        key = _ids(x[cut - 8 : cut])
        older, later = _ids(x[old + 8 : old + 12]), _ids(x[new + 8 : new + 12])
        _check(
            key == _ids(x[old : old + 8]) == _ids(x[new : new + 8])
            and later == _ids(x[cut:end])
            and older != later,
            "key, record or announcement mismatch",
        )
        records.append((old // PAGE, new // PAGE))
        keys.add(key)
        values.update((older, later))
        markers.add(_ids(x[start : cut - 8]))
    _check(
        len(set(p for pair in records for p in pair)) == 32
        and len(keys) == 16
        and len(values) == 32
        and len(markers) == 1,
        "duplicate binding or inconsistent prompt",
    )
    # Same identity formula as evaluation.linked, without importing the neural stack.
    digest = sha256(x.tobytes())
    digest.update(json.dumps(annotations, sort_keys=True, separators=(",", ":")).encode())
    _check(meta.get("fingerprint") == digest.hexdigest(), "source fingerprint mismatch")
    return x, records


def _design(meta, records):
    """Assign groups independently of token content, scores, and source distances."""
    d, r = LANGUAGES.index(meta["domain"]), DOCS.index(meta["id"])
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, d, meta["id"]])))
    groups = np.stack([rng.permutation(8), 8 + rng.permutation(8)]).reshape(4, 2, 2)
    # Each half contains each (band, role, pivot provenance) combination once.
    # Across the eight documents, so does the first query in isolation.
    band0, side0 = r % 2, r // 2
    src = tuple(np.argwhere(groups == 0)[0])
    dst = (0, band0, side0)
    groups[src], groups[dst] = groups[dst], groups[src]
    bits = rng.integers(2, size=(2, 2))
    bits[0, band0] = band0 ^ d
    for g, group in enumerate(groups):
        for band in (0, 1):
            slots = sorted(records[int(i)][band] for i in group.flat)
            latest = bool(bits[g // 2, band] ^ (g % 2))
            yield band, list(map(int, group[band])), slots, latest


def _materialize(meta, x, annotations, records, world):
    pages = x.reshape(-1, PAGE)
    moved = pages.copy()
    # Old/new here always refer to physical chronology in this world.
    positions = [(a, b, "original", None, None) for a, b in records]
    if world >= 0:
        sources, destinations = [], []
        for band, questions, slots, latest in _design(meta, records):
            for side, j in enumerate(questions):
                pivot = slots[1 + side]
                outer = slots[3 * (side ^ world)]
                for dst, src in (
                    (pivot, records[j][int(latest)]),
                    (outer, records[j][int(not latest)]),
                ):
                    moved[dst] = pages[src]
                    sources.append(src)
                    destinations.append(dst)
                left, right = sorted((pivot, outer))
                positions[j] = (left, right, ("early", "late")[band], pivot, latest)
        occupied = sorted(i for row in records for i in row)
        _check(sorted(sources) == sorted(destinations) == occupied, "incomplete page permutation")
    data = np.frombuffer(moved.tobytes(), dtype="<u4")
    _check(np.array_equal(data[TAIL:], x[TAIL:]), "changed announcements")
    labels = []
    controls = []
    for j, (left, right, band, pivot, latest) in enumerate(positions):
        start = annotations[j]["query_start"]
        cut, end = annotations[j]["answer"]
        key = _ids(data[cut - 8 : cut])
        _check(
            key == _ids(moved[left, :8]) == _ids(moved[right, :8]) and start - right * PAGE > 4096,
            "misplaced records",
        )
        labels.append(
            Label(
                j,
                cut,
                start,
                j == 0,
                band,
                pivot,
                left,
                right,
                _ids(moved[left, 8:12]),
                _ids(moved[right, 8:12]),
                _ids(data[cut:end]),
                latest,
            )
        )
        controls.append(_block(data, cut, start).tobytes())
    h = sha256()
    h.update(
        json.dumps(
            dict(version=VERSION, source=meta, world=world, labels=[asdict(lab) for lab in labels]),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    h.update(data.tobytes())
    for block in controls:
        h.update(block)
    return World(world, data, tuple(labels), h.hexdigest())


def original(meta, tokens, annotations) -> World:
    """Same annotations and prompt intervention at the original source positions."""
    x, records = _source(meta, tokens, annotations)
    return _materialize(meta, x, annotations, records, -1)


def build(meta, tokens, annotations) -> tuple[World, World]:
    """Construct both pivot worlds, reversing chronology around an immobile page."""
    x, records = _source(meta, tokens, annotations)
    one, two = (_materialize(meta, x, annotations, records, i) for i in (0, 1))
    for a, b in zip(one.labels, two.labels, strict=True):
        _check(
            a.pivot == b.pivot
            and a.pivot in (a.earlier, a.later)
            and (a.pivot == a.later) != (b.pivot == b.later)
            and (a.answer, a.old) == (b.old, b.answer)
            and a.announcement == b.announcement
            and a.band == b.band
            and a.pivot_original_latest == b.pivot_original_latest,
            "broken pivot crossover",
        )
    return one, two
