"""Integer-only capacity arithmetic and synthetic row assignments."""

import pytest

from controls import preset
from replica_serving.layout import FAMILIES, NEW_IDS, SPANS, collect, order, payload


@pytest.mark.parametrize("family", FAMILIES)
def test_all_geometries(family):
    for size, gib in (("200m", 7), ("1b", 18)):
        cfg = preset(size, family)
        for span in SPANS:
            for batch in (1, 8):
                ranks = order(batch)
                local = [payload(cfg, local_batch=len(p.rows), span=span) for p in ranks]
                assert len(ranks) == (1 if batch == 1 else 4)
                assert sum(local) == gib * 2**30 * batch * span // 524288
                assert max(local) == min(local)
                assert sum(local) == payload(cfg, local_batch=batch, span=span)


@pytest.mark.parametrize("batch", [1, 8])
def test_ordered_and_invalid(batch):
    seed = 2**32 - 1
    ranks = order(batch, seed)
    seq = [(p, [[i] * NEW_IDS for i in p.rows]) for p in ranks]

    def check(rows):
        return collect(rows, batch=batch, seed=seed, vocab=batch)

    assert check(reversed(seq)) == [[i] * NEW_IDS for i in range(batch)]
    assert tuple(i for p in ranks for i in p.seeds) == tuple(
        (1000003 * i - 1) % 2**32 for i in range(batch)
    )
    p, ids = seq[0]
    for wrong in (
        seq[1:],
        seq + [seq[0]],
        [(p, ids[1:])] + seq[1:],
        [(p._replace(seeds=(0,)), ids)] + seq[1:],
        [(p._replace(rank=True), ids)] + seq[1:],
        [(p._replace(rows=(-1,)), ids)] + seq[1:],
    ):
        with pytest.raises(ValueError):
            check(wrong)
    for item in (True, -1, batch, 2.0):
        ids[0][0] = item
        with pytest.raises(ValueError):
            check(seq)


@pytest.mark.parametrize("batch,seed", [(True, 42), (2, 42), (8, True), (1, -1)])
def test_fixed_topology(batch, seed):
    with pytest.raises(ValueError):
        order(batch, seed)
