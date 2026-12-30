"""Synthetic raw pages and a deliberately slow forward posting log."""

from types import SimpleNamespace

import numpy as np
import pytest
from phrase_index import oracle

ARMS = ("P0R0", "P0R1", "P1R0", "P1R1")
MOD = 2**18


def _keys(page, width):
    for start in range(17 - width):
        piece = page[start : start + width]
        if width == 2:
            yield (piece[0] * 1000003 ^ piece[1] * 104729) % MOD
        else:
            value = 0
            for x in piece:
                value = (value * 1000003 + x) % MOD
            yield value


def _expected(rows, widths):
    postings = []
    for width, count in widths:
        log = {}
        for i, page in enumerate(rows[:-1]):
            for code in set(_keys(page, width)):
                log.setdefault(code, []).insert(0, i)
        for code in _keys(rows[-1], width):
            postings.extend((log.get(code, []) + [-1] * count)[:count])
    return tuple(postings)


def _fixture(rows, direct, *, bridge, protected=None):
    prefix = np.array(rows, dtype=np.int32).ravel()
    prefix.flags.writeable = False
    slots = (
        _expected(rows, ((1, 2), (2, 2))),
        _expected(rows, ((1, 1), (2, 2), (8, 1))),
    )
    actual = {}
    for i, arm in enumerate(ARMS):
        found = slots[i // 2]
        actual[arm] = SimpleNamespace(
            postings=found,
            candidates=tuple(sorted({x for x in found if x != -1})),
            lexical=direct[i],
            bridge=bridge,
            protected=direct[i] if protected is None else protected,
        )
    return prefix, actual


def test_distinct_latest_page_and_slots_across_tiles():
    q = [1] * 16
    rows = [q] + [[0] * 16] * 1024 + [q, q]
    x, actual = _fixture(rows, [(1025, 0)] * 4, bridge=(1025, 0))
    assert actual["P0R0"].postings == (1025, 0) * 31
    assert actual["P1R1"].postings == (1025,) * 16 + (1025, 0) * 15 + (1025,) * 9
    oracle.check(x, actual)
    # The same nominations in the wrong slot order must also fail.
    actual["P0R1"].postings = (0, 1025) * 31
    with pytest.raises(ValueError, match="posting"):
        oracle.check(x, actual)


def test_empty_slots_and_recency_are_separate_from_nominations():
    for history, pair, ids in (
        ([0, 0], (1, 0), ()),
        ([1, 0, 0], (0, 2), (0,)),
        ([0, 0, 1], (2, 1), (2,)),
        ([1, 1, 1], (2, 1), (1, 2)),
    ):
        rows = [[i] * 16 for i in (*history, 1)]
        x, actual = _fixture(rows, [pair] * 4, bridge=pair)
        assert all(r.candidates == ids for r in actual.values())
        oracle.check(x, actual)


def test_collision_nominates_a_zero_score_page_without_certifying_it():
    # Solve the low eighteen bits for an unrelated bigram in the same bucket.
    code = (1000003 ^ 104729) % MOD
    right = (code ^ (2 * 1000003)) * pow(104729, -1, MOD) % MOD
    assert right != 1
    rows = [[2, right] + [2] * 14, [0] * 16, [0] * 16, [1] * 16]
    x, actual = _fixture(rows, [(2, 1)] * 4, bridge=(2, 1))
    assert all(r.candidates == (0,) for r in actual.values())
    oracle.check(x, actual)
    actual["P0R0"].candidates = ()
    with pytest.raises(ValueError, match="nomination"):
        oracle.check(x, actual)


def test_crowding_needs_both_posting_and_ranking_changes():
    q = list(range(1, 17))
    intact = q[:8] + [100] * 8
    left = q[:7] + [101] + q[9:] + [102]
    right = q[1:8] + [103] + q[9:] + [104]
    x, actual = _fixture(
        [intact, left, right, left, right, q], [(4, 2)] * 3 + [(0, 4)], bridge=(4, 2)
    )
    assert 0 not in actual["P0R1"].candidates
    assert 0 in actual["P1R0"].candidates
    oracle.check(x, actual)
    actual["P1R1"].lexical = (4, 2)
    with pytest.raises(ValueError, match="ranking"):
        oracle.check(x, actual)


def test_eightgram_hash_hit_requires_raw_verification():
    q = list(range(1, 17))
    intact = q[:8] + [0] * 8
    fake = q[:6] + [8, (8 - 1000003) % MOD] + [0] + q[9:]
    assert next(_keys(fake, 8)) == next(_keys(intact, 8))
    x, actual = _fixture([intact, fake, [0] * 16, q], [(1, 0), (0, 1)] * 2, bridge=(1, 0))
    assert actual["P1R1"].postings[-9] == 1
    oracle.check(x, actual)


def test_rightmost_weight_and_distinct_terms():
    q = [7, 8] + list(range(20, 33)) + [7]
    x, actual = _fixture([[7] * 16, [8] * 16, [8] * 16, q], [(0, 2)] * 4, bridge=(0, 2))
    oracle.check(x, actual)
    # Repeating a match cannot earn an extra unigram or bigram credit.
    q = [7] * 8 + list(range(20, 28))
    x, actual = _fixture([[7] * 16, [26, 27] + [0] * 14, q], [(1, 0), (0, 1)] * 2, bridge=(1, 0))
    oracle.check(x, actual)


@pytest.mark.parametrize(
    "common,edge,chosen",
    [
        (False, False, (0, 2)),
        (True, False, (0, 1)),
        (False, True, (0, 1)),
    ],
)
def test_strict_chain_guard_and_blocked_query_edges(common, edge, chosen):
    q = list(range(1, 17))
    link = [1, 2, 450] if edge else [451, 452, 453]
    lead = q[:7] + link + [100] * 6
    secondary = (q[:3] if common else q[10:13]) + [200] * 13
    tail = link + [300] * 13
    x, actual = _fixture([lead, secondary, tail, q], [(0, 1)] * 4, bridge=(0, 2), protected=chosen)
    oracle.check(x, actual)
    actual["P0R1"].protected = (0, 1) if chosen == (0, 2) else (0, 2)
    with pytest.raises(ValueError, match="protection"):
        oracle.check(x, actual)


def test_no_cross_page_nominations_or_shared_bridge_drift():
    q = list(range(1, 17))
    x, actual = _fixture([[0] * 12 + q[:4], q[4:8] + [0] * 12, q], [(1, 0)] * 4, bridge=(1, 0))
    assert actual["P1R0"].postings[-9] == -1
    oracle.check(x, actual)
    actual["P1R1"].bridge = (0, 1)
    with pytest.raises(ValueError, match="bridge"):
        oracle.check(x, actual)


def test_invalid_shapes_metadata_and_page_types():
    x, actual = _fixture([[0] * 16, [0] * 16, [1] * 16], [(1, 0)] * 4, bridge=(1, 0))
    for invalid in (
        x[:-1],
        x[:32],
        x.reshape(3, 16),
        x.astype(np.int64),
        x.tolist(),
        x - 2,
        x + MOD,
    ):
        with pytest.raises(ValueError):
            oracle.check(invalid, actual)
    for bad in ({}, dict(reversed(list(actual.items()))), dict(actual, other=None)):
        with pytest.raises(ValueError):
            oracle.check(x, bad)
    for field, value in (
        ("bridge", (1, 1)),
        ("bridge", (2, 0)),
        ("lexical", (True, 0)),
        ("postings", (-1,) * 61),
        ("candidates", []),
        ("protected", (0, 1)),
    ):
        wrong = SimpleNamespace(**{**vars(actual["P0R0"]), field: value})
        with pytest.raises(ValueError):
            oracle.check(x, dict(actual, P0R0=wrong))


def test_guard_preserves_direct_primary_even_when_bridge_order_differs():
    q = list(range(1, 17))
    link = [101, 102, 103]
    first = q[:8] + link + [200] * 5
    anchor = q[8:11] + link + [201] * 10
    second = q[12:16] + [202] * 12
    x, actual = _fixture([first, anchor, second, q], [(0, 2)] * 4, bridge=(1, 0), protected=(0, 1))
    oracle.check(x, actual)
    outside = link + [203] * 13
    x, actual = _fixture([first, anchor, second, outside, q], [(0, 2)] * 4, bridge=(1, 3))
    oracle.check(x, actual)
