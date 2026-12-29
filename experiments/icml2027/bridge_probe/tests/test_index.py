"""Independent dictionary and exact n-gram checks for synthetic prefixes."""

from collections import defaultdict

import numpy as np
import pytest

from bridge_probe.fixtures import cases
from bridge_probe.index import PrefixIndex, BUCKETS
from bridge_probe.control import lexical


def grams(page, k):
    return {tuple(map(int, page[i : i + k])) for i in range(17 - k)}


def code(gram, bits=18):
    return (gram[0] * 1000003 ^ gram[1] * 104729) % (1 << bits)


def score(source, other, omit=None):
    pairs = grams(source, 2) & grams(other, 2)
    triples = grams(source, 3) & grams(other, 3)
    if omit is not None:
        ignored = grams(omit, 2)
        pairs -= ignored
        triples = {t for t in triples if t[:2] not in ignored and t[1:] not in ignored}
    return len(pairs) + 2 * len(triples)


def dictionary(pages, bits=18):
    buckets = defaultdict(list)
    for page, position in zip(pages[:-1], range(len(pages) - 1), strict=True):
        for id_ in {code(k, bits) for k in grams(page, 2)}:
            buckets[id_].append(position)
    return buckets


def slow(pages, policy="score", bits=18):
    postings = dictionary(pages, bits)
    q = pages[-1]
    matched = grams(q, 2)
    direct = {p for key in matched for p in postings[code(key, bits)][-2:]}
    order = sorted(
        (p for p in direct if score(q, pages[p])),
        key=lambda p: (-score(q, pages[p]), tuple(pages[p]), p),
    )
    anchors = order[:2]
    first = anchors.copy()
    for p in reversed(range(len(pages) - 1)):
        if len(first) < 2 and p not in first:
            first.append(p)
    chosen = tuple((first + [-1, -1])[:2])
    value = sum(score(q, pages[i]) for i in anchors)
    if policy in ("protect", "guarded") and len(anchors) == 2:
        observed = [matched & grams(pages[p], 2) for p in anchors]
        if observed[0] == observed[1]:
            return chosen, direct, set()
    trigram = policy in ("trigram", "guarded")
    if trigram:
        value = -1
    residual = {code(g, bits) for p in anchors for g in grams(pages[p], 2) - matched}
    keys = sorted(
        (k for k in residual if len(postings[k]) >= 2), key=lambda k: (len(postings[k]), k)
    )
    more = {j for k in keys[:16] for j in postings[k][-2:]} - direct
    for p in anchors:
        possible = (direct | more) - {p}
        if trigram:
            possible = {
                j
                for j in possible
                if any(
                    t[:2] not in matched and t[1:] not in matched
                    for t in grams(pages[p], 3) & grams(pages[j], 3)
                )
            }
        options = sorted(
            possible,
            key=lambda j: (
                -score(pages[p], pages[j], q),
                tuple(pages[j]),
                0 if j in direct else 1,
                j,
            ),
        )
        if options:
            total = score(q, pages[p]) + score(pages[p], pages[options[0]], q)
            if total > value:
                chosen = (p, options[0])
                value = total
    return chosen, direct, more


def test_posting_table_and_immutable_query_match_scalar_reference():
    rng = np.random.default_rng(34)
    for count in (1, 2, 5, 33, 127):
        pages = rng.integers(23, size=(count, 16), dtype=np.int32)
        if count > 5:
            pages[:3] = 5
            pages[-1, 3:7] = pages[5, :4]
        idx = PrefixIndex().extend(pages.ravel())
        d = dictionary(pages)
        assert idx.frequency.sum() == sum(len(v) for v in d.values())
        for k, ps in d.items():
            assert idx.postings[k].tolist() == ([v + 1 for v in reversed(ps)] + [0, 0])[:2]
            assert idx.frequency[k] == len(ps)
        before = (idx.tokens[: idx.size].copy(), idx.frequency.copy(), idx.postings.copy())
        result = idx.select()
        expected, initial, extra = slow(pages)
        assert result.selected == expected
        assert (
            set(result.direct_candidates) == initial and set(result.additional_candidates) == extra
        )
        assert result.posting_ids <= 62 and result.raw_candidate_pages <= result.posting_ids
        assert result.frequency_reads <= 30
        assert all(
            np.array_equal(a, b)
            for a, b in zip(
                before, (idx.tokens[: idx.size], idx.frequency, idx.postings), strict=True
            )
        )


def test_scalar_parity_with_competitors_and_exact_hash_collision():
    for case in cases(177, 2048):
        index = PrefixIndex().extend(case.prefix)
        result = index.select()
        assert result.selected == slow(case.prefix.reshape(-1, 16))[0]
        assert result.direct == index.select(bridge=False).selected
    assert code((0, 0)) == code((104729, 213571))
    pages = np.arange(16 * 8, dtype=np.int32).reshape(-1, 16) + 1
    pages[0] = 0
    pages[-1, :2] = [104729, 213571]
    result = PrefixIndex().extend(pages.ravel()).select()
    assert 0 in result.direct_candidates and 0 not in result.selected


def test_segment_boundaries_and_future_mutation_cannot_rewrite_prior_results():
    rng = np.random.default_rng(236)
    pages = rng.integers(BUCKETS, size=(2350, 16), dtype=np.int32)
    part = PrefixIndex().extend(pages[:1303].ravel())
    expected = part.select()
    pages[1303:] = pages[24]
    assert part.select() == expected
    for start in range(1303, len(pages), 17):
        part.extend(pages[start : start + 17].ravel())
    whole = PrefixIndex().extend(pages.ravel())
    assert part.select() == whole.select()
    assert np.array_equal(part.postings, whole.postings)
    assert np.array_equal(part.frequency, whole.frequency)
    assert PrefixIndex().extend(pages[:1303].ravel()).select() == expected


def test_capacity_and_repeated_key_overflow():
    all_same = np.full(524288, 262143, dtype=np.int32)
    index = PrefixIndex().extend(all_same)
    result = index.select()
    assert set(result.selected) == {32765, 32766}
    assert int(index.frequency.max()) == 32767
    assert index.storage["posting_bytes"] == 1048576 and index.storage["frequency_bytes"] == 524288
    assert index.storage["allocated_raw_bytes"] == index.storage["used_raw_bytes"] == 2097152
    for x in (np.zeros(16, dtype=int), np.arange(17), np.full(16, -1), np.full(16, 262144)):
        with pytest.raises(ValueError):
            index.extend(x)
    for x in (np.zeros(16), np.arange(17), np.full(16, -1), np.full(16, 262144)):
        with pytest.raises(ValueError):
            PrefixIndex().extend(x)
    with pytest.raises(ValueError):
        PrefixIndex(depth=4).extend(np.arange(32)).select()


def test_control_order_and_counterfactual_prefixes():
    demo = {x.name: x for x in cases(40410)}
    left, right = demo["near"], demo["near_changed"]
    assert np.array_equal(left.prefix[:-16], right.prefix[:-16])
    assert (left.prefix != right.prefix).sum() == 1
    assert set(left.required).isdisjoint(right.required)
    original = demo["related"]
    assert lexical(original.prefix)[0] == original.required[0]
    assert PrefixIndex().extend(original.prefix).select().selected == original.required


def test_guarded_policies_agree_with_scalar_oracle_across_partial_matches():
    from bridge_probe.guarded import POLICIES

    rng = np.random.default_rng(82071)
    for vocab in (3, 7, 13, 36, 64):
        for _ in range(5):
            pages = rng.integers(vocab, size=(64, 16), dtype=np.int32)
            idx = PrefixIndex().extend(pages.ravel())
            for key in POLICIES:
                result = idx.select(policy=key)
                expected, initial, extra = slow(pages, key)
                assert result.selected == expected
                assert (
                    set(result.direct_candidates) == initial
                    and set(result.additional_candidates) == extra
                )
                assert result.posting_ids <= 62 and result.frequency_reads <= 30
    with pytest.raises(ValueError):
        idx.select(bridge=False, policy="guarded")
    with pytest.raises(ValueError):
        idx.select(policy="bogus")


def test_corroborated_and_competing_chains_have_opposite_tradeoffs():
    # Two descriptions with the same query evidence should be protected
    # despite another historical page sharing a longer secondary feature.
    pages = np.arange(16 * 12, dtype=np.int32).reshape(-1, 16)
    pages[-1, :4] = pages[1, :4] = pages[3, :4]
    pages[5, :8] = pages[1, 7:15]
    index = PrefixIndex().extend(pages.ravel())
    assert set(index.select().selected) == {1, 5}
    result = index.select(policy="guarded")
    assert set(result.selected) == {1, 3} and result.frequency_reads == 0
    assert result.posting_ids == 30 and not result.bridge_anchors
    # Two-token links disappear when a residual trigram is required.
    pages[3, :4] = np.arange(1000, 1004)
    pages[5, 2:8] = np.arange(1010, 1016)
    index = PrefixIndex().extend(pages.ravel())
    assert index.select().selected == (1, 5)
    assert index.select(policy="guarded").selected == index.select(bridge=False).selected


def test_ambiguous_cases_are_identical_at_selection_and_distinct_at_scoring():
    from bridge_probe.guarded import extended

    examples = {r.name: r for r in extended(72139)}
    left, right = examples["joint_direct"], examples["joint_chain"]
    assert np.array_equal(left.prefix, right.prefix)
    assert len(set(left.required + right.required)) == 3
    clean, clash = examples["two_direct_clean"], examples["two_direct"]
    different = np.flatnonzero((clean.prefix != clash.prefix).reshape(-1, 16).any(axis=1))
    assert different.tolist() == [examples["changed"].required[-1]]
    assert clean.required == clash.required


@pytest.mark.parametrize("bits", [18, 19, 20])
def test_guarded_width_oracle_and_memory_ceiling(bits):
    for row in cases(20391, 2048):
        idx = PrefixIndex(bucket_bits=bits).extend(row.prefix[:1600]).extend(row.prefix[1600:])
        result = idx.select(policy="guarded")
        expected, initial, more = slow(row.prefix.reshape(-1, 16), "guarded", bits)
        assert expected == result.selected
        assert (
            set(result.direct_candidates) == initial and set(result.additional_candidates) == more
        )
        assert idx.storage["posting_bytes"] + idx.storage["frequency_bytes"] == 6 * (1 << bits)
        assert idx.storage["allocated_raw_bytes"] + 6 * (1 << bits) <= 8 * (1 << 20)
    with pytest.raises(ValueError):
        PrefixIndex(bucket_bits=21)
    with pytest.raises(ValueError):
        PrefixIndex(bucket_bits=20, depth=4)
