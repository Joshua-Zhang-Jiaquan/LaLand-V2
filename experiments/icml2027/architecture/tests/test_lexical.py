"""Generic prefix posting checks independent of training examples."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from architecture.tests.lexical_probe import BUCKETS, PAGE, PROBES, Lexical, bucket, grams


@pytest.mark.parametrize("boundary", [True, False])
def test_index_and_ranking_match_direct_postings(boundary):
    rng = np.random.default_rng(705)
    pages = rng.integers(0, 71, (137, PAGE), dtype=np.int64)
    router = Lexical(boundary)
    result = router.select(pages.reshape(-1))
    assert len(result) <= PROBES and len(set(result)) == len(result)
    assert (result < len(pages) - 1).all()
    postings = defaultdict(list)
    for i, page in enumerate(pages):
        for level, keys in enumerate(grams(page)):
            for code in set(bucket(level, keys)):
                postings[level, code].append(i)
    for (level, code), ids in postings.items():
        expected = (ids[::-1] + [-1] * 3)[:3]
        assert router.table[level, code].tolist() == expected
    candidates = set()
    q = grams(pages[-1])
    for level, keys in enumerate(q):
        for code in bucket(level, keys):
            candidates.update(postings[level, code][-3:-1])

    def score(p):
        total = 0
        for level, values in enumerate(grams(pages[p])):
            hit = {}
            for j, x in enumerate(q[level]):
                if x in values:
                    hit[x] = (level + 1) * ((PAGE + level + j) if boundary else 1)
            total += sum(hit.values())
        return total, p

    expected = sorted((j for j in candidates if score(j)[0]), key=score, reverse=True)
    assert result.tolist() == expected


def test_boundary_weight_is_monotone_and_prefix_only():
    pages = np.arange(5 * PAGE, dtype=np.int64).reshape(5, PAGE)
    # Equal-sized matches at opposite ends of one full visible page.
    pages[-1, :8] = pages[1, :8]
    pages[-1, 8:] = pages[0, :8]
    uniform = Lexical(False)
    weighted = Lexical(True)
    assert uniform.select(pages.reshape(-1)).tolist() == [1, 0]
    assert weighted.select(pages.reshape(-1)).tolist() == [0, 1]
    prefix = pages.reshape(-1).copy()
    continuation = np.concatenate((prefix, np.arange(PAGE)))
    assert np.array_equal(weighted.select(continuation[:-PAGE]), weighted.select(prefix))
    assert not weighted.select(np.arange(PAGE)).size
    assert weighted.select(np.arange(2 * PAGE)).tolist() == [0]
    assert weighted.select(np.arange(5 * PAGE)).tolist() == [3, 2]
    with pytest.raises(ValueError):
        weighted.select(np.arange(5 * PAGE - 1))
    with pytest.raises(ValueError):
        weighted.select(np.full(PAGE, BUCKETS))


def test_aggregate_preserves_candidate_pool_and_all_tasks():
    where = Path(__file__).resolve().parents[1] / "evidence"
    a, b = [
        json.loads((where / name).read_text())
        for name in ("lexical_uniform.json", "lexical_boundary.json")
    ]
    assert a["max_candidates"] == b["max_candidates"] == 62
    assert a["index_bytes"] == b["index_bytes"] == 6 * 2**20
    for part, counts in a["training"].items():
        assert set(counts) == {"span", "related", "update", "math"}
        for key, t in counts.items():
            paired = b["training"][part][key]
            for metric in ("queries", "valid_candidates", "all_required_candidates"):
                assert t[metric] == paired[metric]
