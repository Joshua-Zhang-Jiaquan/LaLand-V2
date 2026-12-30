"""Invented prefixes with instrumented access to the deployed two-slot index."""

import numpy as np
import pytest

from bridge_probe.conditional import ConditionalIndex
from posting_check.guard import Result, assess


def _page(*ids):
    return ids + (ids[-1],) * (16 - len(ids))


# Both 102157 and 28543 come from multiplying the opposite hash coefficient
# by 21 modulo 2**20. Their pair hashes to the same bucket as (0, 0).
_SOURCE = _page(0, 0, 1, 2, 3)
_COLLISION = (102157, 28543) * 8
_RIVAL = _page(1, 2, 3)


def _bucket(a, b):
    return ((a * 1000003) ^ (b * 104729)) & 1048575


def _keys(run):
    return tuple(sorted({_bucket(a, b) for a, b in zip(run, run[1:])}))


def _index(pages, source=0, incremental=False):
    # Append a duplicate as the visible page. Counting it would change every outcome.
    prefix = np.array([*pages, pages[source]], dtype=np.int64)
    index = ConditionalIndex()
    if incremental:
        for page in prefix:
            index.extend(page)
    else:
        index.extend(prefix.ravel())
    return index


class _Observed(np.ndarray):
    def __getitem__(self, key):
        if isinstance(key, tuple):
            page, span = key
            assert self.field == "tokens" and span.step is None
            self.log.append(("source", page, span.start, span.stop))
        else:
            assert isinstance(key, np.ndarray) and key.ndim == 1
            self.log.append((self.field, tuple(key.tolist())))
        return np.asarray(super().__getitem__(key))


def _watch(index):
    log = []
    for field in ("tokens", "frequency", "postings"):
        table = getattr(index, field).view(_Observed)
        table.field, table.log = field, log
        setattr(index, field, table)
    return log


@pytest.mark.parametrize("source", [0, 1])
@pytest.mark.parametrize("incremental", [False, True])
def test_collision_in_either_age_order_with_one_extra_read(source, incremental):
    pages = [_COLLISION]
    pages.insert(source, _SOURCE)
    index = _index(pages, source, incremental)
    log = _watch(index)
    result = assess(index, source, 0, 5)
    assert result == Result(False, True, 4, 4, 1, 1, False)
    assert tuple(map(type, result)) == (bool, bool, int, int, int, int, bool)
    assert log == [
        ("source", source, 0, 5),
        ("frequency", _keys(_SOURCE[:5])),
        ("postings", (0,)),
        ("tokens", (1 - source,)),
    ]


def test_same_source_duplicate_pair_and_internal_collision():
    run = (0, 0, 0, 102157, 28543, 1)
    index = _index([_page(88, 88, *run)])
    log = _watch(index)
    assert assess(index, 0, 2, len(run)) == Result(True, True, 4, 3, 0, 0, False)
    assert log == [("source", 0, 2, 8), ("frequency", _keys(run))]


def test_deduplicate_extra_pages_and_charge_all_before_any_rejection():
    index = _index([_RIVAL, _SOURCE, _COLLISION], source=1)
    log = _watch(index)
    assert assess(index, 1, 0, 5) == Result(False, False, 4, 4, 3, 2, False)
    assert log == [
        ("source", 1, 0, 5),
        ("frequency", _keys(_SOURCE[:5])),
        ("postings", tuple(sorted((0, _bucket(1, 2), _bucket(2, 3))))),
        ("tokens", (0, 2)),
    ]


def test_overflow_preempts_even_a_resolvable_two_page_hit():
    index = _index([_SOURCE, _RIVAL, _COLLISION, _COLLISION])
    log = _watch(index)
    assert assess(index, 0, 0, 5) == Result(False, False, 4, 4, 0, 0, True)
    assert log == [("source", 0, 0, 5), ("frequency", _keys(_SOURCE[:5]))]


def test_eleven_separate_postings_and_pages():
    run = (0, 1, 0, 3, 0, 5, 0, 7, 0, 9, 0, 11)
    index = _index([_page(*run), *(_page(a, b) for a, b in zip(run, run[1:]))])
    log = _watch(index)
    assert assess(index, 0, 0, 12) == Result(False, False, 11, 11, 11, 11, False)
    assert log == [
        ("source", 0, 0, 12),
        ("frequency", _keys(run)),
        ("postings", _keys(run)),
        ("tokens", tuple(range(1, 12))),
    ]


@pytest.mark.parametrize(
    "args",
    [
        (-1, 0, 5),
        (1, 0, 5),
        (False, 0, 5),
        (0, True, 5),
        (0, -1, 5),
        (0, 8, 5),
        (0, 0, 13),
        (0, 0, 4),
        (0, 0, 5.0),
    ],
)
def test_invalid_run_rejected_without_access(args):
    index = _index([_SOURCE])
    log = _watch(index)
    with pytest.raises(ValueError):
        assess(index, *args)
    assert not log


@pytest.mark.parametrize("row", [(2, 0), (2, 2), (1, 2), (4, 1), (5, 1), (3, 2), (3, 1)])
def test_bad_order_padding_membership_age_or_witness(row):
    index = _index([_SOURCE, _COLLISION, _page(64)])
    index.postings[0] = row
    with pytest.raises(ValueError):
        assess(index, 0, 0, 5)


def test_reject_contradictory_counts_on_an_already_nominated_page():
    index = _index([_SOURCE, _page(102157, 28543, 1, 2)])
    index.frequency[_bucket(1, 2)] = 1
    with pytest.raises(ValueError, match="raw evidence"):
        assess(index, 0, 0, 5)


def test_invalid_metadata_counts_ids_and_ineligible_run():
    index = _index([_SOURCE, _COLLISION])
    for name, bad in [
        ("depth", 4),
        ("bucket_bits", 18),
        ("size", True),
        ("tokens", index.tokens[:-1]),
        ("postings", index.postings[:, :1]),
        ("frequency", index.frequency.view(np.int16)),
        ("frequency", np.ma.array(index.frequency, copy=False)),
    ]:
        saved = getattr(index, name)
        setattr(index, name, bad)
        with pytest.raises(ValueError):
            assess(index, 0, 0, 5)
        setattr(index, name, saved)
    for impossible in (0, index.size):
        index.frequency[0] = impossible
        with pytest.raises(ValueError, match="page count"):
            assess(index, 0, 0, 5)
    index.frequency[0] = 2
    for page, invalid in ((1, -1), (0, 1 << 18)):
        index.tokens[page, 0] = invalid
        with pytest.raises(ValueError, match="raw IDs"):
            assess(index, 0, 0, 5)
    index.tokens[0] = 0
    with pytest.raises(ValueError, match="four distinct"):
        assess(index, 0, 0, 5)
