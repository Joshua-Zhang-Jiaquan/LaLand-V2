"""Generated examples instrument the full set of reads for each bounded rule."""

import numpy as np
import pytest

from bridge_probe.conditional import ConditionalIndex
from phrase_guard.guard import Result, assess


_KEY = (1, 0, 3, 0, 5)
_CODES = (1000003, 314187, 902857, 523645)
_FRAGMENT = (1, 0, 3, 8, 3, 0, 5)


def _page(ids, offset=0):
    return (8,) * offset + ids + (8,) * (16 - len(ids) - offset)


_SOURCE = _page(_KEY, 2)
_PARTIAL = _page(_FRAGMENT)
_AT_END = _page(_KEY, 11)


def _index(pages, source=0):
    # The final visible page duplicates the source and must never be counted.
    index = ConditionalIndex()
    for page in (*pages, pages[source]):
        index.extend(np.array(page, dtype=np.int64))
    return index


class _Reads(np.ndarray):
    def __getitem__(self, key):
        if isinstance(key, tuple):
            page, span = key
            assert self.name == "tokens" and span.step is None
            self.calls.append(("source", page, span.start, span.stop))
        elif self.name == "postings":
            assert type(key) is int
            self.calls.append(("posting", key))
        else:
            assert isinstance(key, np.ndarray) and key.ndim == 1
            self.calls.append((self.name, tuple(key.tolist())))
        return np.asarray(super().__getitem__(key))


def _watch(index):
    calls = []
    for name in ("frequency", "postings", "tokens"):
        table = getattr(index, name).view(_Reads)
        table.name, table.calls = name, calls
        setattr(index, name, table)
    return calls


def _check(pages, source, minimum, expected, extra=()):
    index = _index(pages, source)
    calls = _watch(index)
    result = assess(index, source, 2, 5)
    posting = int(minimum in (2, 3))
    assert result == Result(
        *expected, 4, 4, minimum, _CODES[0], posting, int(minimum == 2), len(extra)
    )
    assert tuple(map(type, result)) == (bool, bool) + (int,) * 7
    want = [("source", source, 2, 7), ("frequency", _CODES)]
    if posting:
        want.append(("posting", _CODES[0]))
    if extra:
        want.append(("tokens", extra))
    assert calls == want


def test_first_minimum_with_duplicate_on_source_needs_no_posting():
    index = _index([_page(_KEY + _KEY), _page(_KEY[:2])])
    calls = _watch(index)
    assert assess(index, 0, 5, 5) == Result(True, True, 4, 4, 1, _CODES[1], 0, 0, 0)
    assert calls == [("source", 0, 5, 10), ("frequency", _CODES)]


def test_repeated_pair_and_internal_bucket_collision_are_charged_once():
    # Both (0, 0) and (102157, 28543) hash to zero.
    run = (0, 0, 0, 102157, 28543, 1)
    index = _index([_page(run)])
    calls = _watch(index)
    assert assess(index, 0, 0, 6) == Result(True, True, 4, 3, 1, 0, 0, 0, 0)
    assert len(calls) == 2 and calls[1][0] == "frequency"
    assert len(set(calls[1][1])) == len(calls[1][1]) == 3


@pytest.mark.parametrize("source", [0, 1])
@pytest.mark.parametrize("other,unique", [(_AT_END, False), (_PARTIAL, True)])
def test_count_two_requires_whole_run_even_without_continuation(source, other, unique):
    pages = [other]
    pages.insert(source, _SOURCE)
    _check(pages, source, 2, (unique, unique), (1 - source,))


def test_count_three_charges_both_even_on_an_immediate_match():
    _check([_SOURCE, _PARTIAL, _AT_END], 0, 3, (False, False), (2, 1))
    _check([_SOURCE, _page(_KEY, 5), _PARTIAL], 0, 3, (False, False), (2, 1))


def test_cross_page_occurrence_is_not_a_repeat():
    page = _KEY[2:] + (8,) + _FRAGMENT + (8, 8, 8) + _KEY[:2]
    assert len(page) == 16 and page[-2:] + page[:3] == _KEY
    _check([_SOURCE, page, page], 0, 3, (False, True), (2, 1))


def test_retained_source_and_overflow_do_not_fetch_any_witness():
    _check([_PARTIAL, _SOURCE, _PARTIAL], 1, 3, (False, False))
    _check([_PARTIAL, _PARTIAL, _SOURCE], 2, 3, (False, False))
    _check([_SOURCE, _PARTIAL, _PARTIAL, _PARTIAL], 0, 4, (False, False))


def test_unresolved_first_tie_does_not_retry_a_more_favorable_posting():
    # All counts are three. Only the earliest bigram retains the source.
    pages = [_page(_KEY[:2]), _SOURCE, _PARTIAL, _page(_KEY[1:])]
    _check(pages, 1, 3, (False, False))


@pytest.mark.parametrize("posting", [(2, 0), (1, 2), (2, 2), (4, 1), (5, 1), (3, 2), (3, 1)])
def test_corrupt_posting_order_padding_membership_or_witness(posting):
    index = _index([_SOURCE, _PARTIAL, _page(())])
    index.postings[_CODES[0]] = posting
    with pytest.raises(ValueError):
        assess(index, 0, 2, 5)


@pytest.mark.parametrize("row", [(4, 2), (4, 1)])
def test_count_three_cannot_have_a_missing_newer_source_or_no_older_page(row):
    index = _index([_page(()), _PARTIAL, _SOURCE, _PARTIAL], source=2)
    index.postings[_CODES[0]] = row
    with pytest.raises(ValueError):
        assess(index, 2, 2, 5)


def test_invalid_metadata_and_unobservable_or_ineligible_run():
    index = _index([_SOURCE, _PARTIAL])
    for args in [(True, 2, 5), (2, 2, 5), (-1, 2, 5), (0, -1, 5), (0, 8, 5), (0, 2, 4), (0, 0, 13)]:
        with pytest.raises(ValueError):
            assess(index, *args)
    for field, invalid in [
        ("bucket_bits", 18),
        ("size", True),
        ("depth", 4),
        ("postings", index.postings[:, :1]),
        ("frequency", index.frequency.view(np.int16)),
        ("tokens", index.tokens[:-1]),
    ]:
        previous = getattr(index, field)
        setattr(index, field, invalid)
        with pytest.raises(ValueError):
            assess(index, 0, 2, 5)
        setattr(index, field, previous)
    for count in (0, index.size):
        index.frequency[_CODES[1]] = count
        with pytest.raises(ValueError, match="frequency"):
            assess(index, 0, 2, 5)
    index.frequency[_CODES[1]] = 2
    index.tokens[1, 0] = -1
    with pytest.raises(ValueError, match="IDs"):
        assess(index, 0, 2, 5)
    index.tokens[0] = 0
    with pytest.raises(ValueError, match="distinct"):
        assess(index, 0, 2, 5)
