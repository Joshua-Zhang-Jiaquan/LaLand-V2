"""Independent scalar postings, exact overlap and ordered prefix fallbacks."""

from collections import defaultdict, deque


def _bucket(gram):
    if len(gram) == 1:
        return gram  # Tuples and integer hashes occupy disjoint namespaces.
    a, b = gram
    return ((a * 1_000_003) ^ (b * 104_729)) % 262_144


def _oracle(pages):
    """Read just before indexing each odd page, so only two predecessors are needed."""
    index = defaultdict(lambda: deque(maxlen=2))
    history = []
    result = [[-1] * 16]
    for page, row in enumerate(pages):
        # Overwriting a feature gives it the weight of its rightmost ending token.
        weights = {
            tuple(row[end - width : end]): width * (15 + end)
            for width in (1, 2)
            for end in range(width, 17)
        }
        buckets = set(map(_bucket, weights))
        if page % 2 and page + 1 < len(pages):
            pool = {old for key in buckets for old in index[key]}
            scores = []
            for old in pool:
                score = sum(weights[item] for item in history[old].intersection(weights))
                if score:
                    scores.append((score, old))
            ranked = [old for _, old in sorted(scores, reverse=True)]
            for old in range(page - 1, -1, -1):
                if len(ranked) >= 2:
                    break
                if old not in ranked:
                    ranked.append(old)
            result.append((ranked + [-1] * 16)[:16])
        for key in buckets:
            index[key].append(page)
        history.append(set(weights))
    return result


def _check(pages, *tiles):
    import torch
    from route_replay.plan import shortlists

    expected = _oracle(pages)
    ids = torch.tensor(pages, dtype=torch.long).reshape(1, -1)
    vocab = max(map(max, pages)) + 1
    for tile in tiles:
        got = shortlists(ids, text_vocab=vocab, tile=tile)
        assert got.shape == (1, len(pages) // 2, 16)
        assert got.dtype == torch.int16 and got.device.type == "cpu" and got.is_contiguous()
        actual = got[0].tolist()
        assert actual == expected
        assert ids.view(-1, 16).tolist() == pages
    return actual


def test_ordered_fallbacks_and_duplicate_scores():
    pages = [[i] * 16 for i in range(16)]
    pages[7] = [6] * 16
    pages[9] = [0] * 16
    pages[11] = [0] * 12 + [1, 1, 0, 0]
    pages[13] = [0] * 14 + [1, 1]
    assert _check(pages[:2], 32, 4096) == [[-1] * 16]
    rows = _check(pages, 32, 96, 4096)
    assert [r[:2] for r in rows[:6]] == [[-1, -1], [0, -1], [2, 1], [4, 3], [6, 5], [0, 8]]
    assert rows[6][:3] == [9, 0, 1]
    assert rows[7][:3] == [11, 1, 9]


def test_pair_hash_collision_evicts_a_hit_without_scoring():
    a, b = 262143, 245760
    collision = [72491, 197468]
    assert _bucket((a, b)) == _bucket(tuple(collision)) == 97725
    # Both unigram postings of page 0 are already hidden. The pair is its last route.
    pages = [[a, b] * 8, [a] * 16, [a] * 16, [b] * 16, [b] * 16, [5] * 16, collision * 8]
    pages.extend([[7] * 14 + [a, b], [8] * 16, [9] * 16])
    assert _check(pages, 64, 128, 4096)[4] == [0, 4, 3, 2, 1] + [-1] * 11
    pages[5] = collision * 8
    assert _check(pages, 64, 128, 4096)[4] == [4, 3, 2, 1] + [-1] * 12


def test_sixteenth_tie_and_future_change_at_a_tile_boundary():
    # Two matching pages per key 0..14, but only one for the highest weight key.
    pages = [[7 * i % 15] * 16 for i in range(30)]
    pages.extend([[15] * 16, [31] * 16, [32] * 16, list(range(16))])
    pages.extend([[i] * 16 for i in range(34, 38)])
    prefix = _check(pages, 32, 160, 544, 4096)
    # Page 16 ties with page 1 for the final slot and wins by recency.
    assert prefix[17] == [30, 17, 2, 19, 4, 21, 6, 23, 8, 25, 10, 27, 12, 29, 14, 16]

    # The first invisible page starts at token 544. Change that whole block and suffix.
    pages[34:] = [[37] * 16, [0] * 16, [15] * 16, [1] * 16]
    changed = _check(pages, 160, 544, 4096)
    assert changed[:18] == prefix[:18]
    assert prefix[18][:2] == [34, 33] and changed[18][:2] == [15, 0]
