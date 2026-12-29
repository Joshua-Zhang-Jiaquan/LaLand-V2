"""Scalar predecessor lookup and full-graph route checks on clean random prefixes."""

from collections import defaultdict
import pytest
import torch
from mechanism_audit.online import build


def scalar_prefix(pages):
    if not pages:
        return [-1, -1]

    def features(page):
        # Distinct tokens and exact adjacent pairs receive their last position's weight.
        weights = {(value,): 16 + i for i, value in enumerate(page)}
        weights.update(
            {(prev, cur): 2 * (17 + i) for i, (prev, cur) in enumerate(zip(page, page[1:]))}
        )
        return weights

    def bucket(item):
        if len(item) == 1:
            return item[0]
        return (1 << 18) + (((1000003 * item[0]) ^ (104729 * item[1])) % (1 << 18))

    seen = defaultdict(list)
    old = [features(p) for p in pages[:-1]]
    for page, entries in enumerate(old):
        for key in {bucket(item) for item in entries}:
            seen[key].append(page)
    query = features(pages[-1])
    candidates = {p for item in query for p in seen[bucket(item)][-2:]}

    def score(p):
        return sum(value for item, value in query.items() if item in old[p])

    overlap = sorted(((score(p), p) for p in candidates), reverse=True)
    first = [p for s, p in overlap if s > 0]
    first.extend(p for p in range(len(old) - 1, -1, -1) if p not in first)
    return (first + [-1, -1])[:2]


@torch.no_grad()
@pytest.mark.parametrize("key", ["17", "24", "30"])
def test_anchor_selection_across_tiled_and_live_history(key):
    model = build(key).eval()
    g = torch.Generator().manual_seed(28)
    ids = torch.randint(0, 35, (1, 448), generator=g)
    # Long duplicate runs exercise the distinction between events and pages.
    ids[:, :41] = 6
    ids[:, 271:307] = 7
    pages = ids.reshape(-1, 16).tolist()
    expected = [scalar_prefix(pages[:n]) for n in range(0, len(pages), 2)]
    seed = 1004
    for widths in [(448,), (192, 64, 160, 32)]:
        i = 0
        carry = None
        for n in widths:
            cut = ids[:, i : i + n].reshape(1, -1, 32)
            pos = model.rotation(cut, i)
            _, _, chosen, _, carry = model.prepare(cut, pos, False, True, carry, seeds=seed)
            assert chosen.tolist()[0] == expected[i // 32 : (i + n) // 32]
            i += n
    carry = None
    for i, row in enumerate(ids.split(32, 1)):
        _, _, chosen, _ = model.predict(carry, generate=False, seed=seed)
        assert chosen.tolist()[0] == expected[i]
        carry = model.commit(row, carry, seeds=seed)
