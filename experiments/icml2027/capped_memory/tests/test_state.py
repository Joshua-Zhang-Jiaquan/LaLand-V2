import torch
import pytest
import model as block
from architecture import memory
from architecture.archive import Pages
from capped_memory import state as c, check


def case(p=4080, seed=42):
    gen = torch.Generator().manual_seed(seed)
    total = p + 16
    k, v = [torch.randn(1, total, 1, 16, 4, generator=gen).bfloat16() for _ in range(2)]
    # Use fragmented archives deliberately.
    keys, values = [Pages(tuple(z.split(77, 1))) for z in (k, v)]
    pos = torch.arange(p, total, 2)
    state = memory.scan(block.state_of(k, v), None, None)
    state = state._replace(full=state.full[:, -8:], old=state.old[:, -8:])
    cut = c.cutoff(p)
    pairs = torch.tensor(
        [[[1, 2], [cut, cut + 1], [cut - 1, cut], [3, p - 2]] * 2], dtype=torch.long
    )
    return keys, values, pos, state, pairs


def test_cutoff_weight_and_segments():
    assert [c.cutoff(p) for p in (0, 1008, 1024, 4080, 32752)] == [
        0,
        0,
        256,
        3072,
        31744,
    ]
    assert c.alpha("capped", 3072) == pytest.approx(1 / 3)
    assert c.alpha("capped", 31744) == pytest.approx(1 / 31)
    assert c.alpha("capped", 256) == 1.0
    assert c.alpha("recent", 256) == 0.0
    for p in (-2, 3, 1.2):
        with pytest.raises(ValueError):
            c.cutoff(p)
    with pytest.raises(ValueError):
        c.alpha("other", 0)
    with pytest.raises(ValueError):
        c.alpha("capped", 12)


def test_direct_disjoint_sum_mixed_exact_pages_and_unchanged_lanes():
    k, v, p, s, a = case()
    control = memory.partition(s, p, a, k, v, "surviving")
    oracle = check.enumerate_states(k, v, p, a)
    for mode in c.MODES:
        observed = c.partition(s, p, a, k, v, "surviving", rule=mode)
        assert all(torch.equal(x, y) for x, y in zip(control[1:], observed[1:]))
        proof = check.compare(oracle, mode, observed)
        assert max(proof["normalized"].values()) < 2e-5
        assert torch.equal(observed[0], control[0]) == (mode == "baseline")


def test_short_widths_are_the_original_reader():
    for offset in (240, 1008):
        k, v, p, s, a = case(offset)
        # Keep the test addresses valid also when cutoff is zero.
        a[0, 2::4, 0] = 2
        source = memory.partition(s, p, a, k, v, "surviving")
        for mode in c.MODES:
            trial = c.partition(s, p, a, k, v, "surviving", rule=mode)
            assert all(torch.equal(x, y) for x, y in zip(trial, source))


def test_stream_reuses_exactly_three_sums_and_latest_exclusion():
    ring = c.Ring()
    x = torch.arange(7 * 256, dtype=torch.float32)[None, :, None, None, None]
    for n, z in enumerate(x.split(c.SEGMENT, 1)):
        calc = ring.query(z)
        for i in (0, 1, 31, 127):
            begin = 256 * max(n - 3, 0)
            full = x[:, begin : n * 256 + 2 * i]
            assert calc.full[0, i].item() == float(full.sum())
            assert calc.old[0, i].item() == float(full[:, :-1].sum())
        ring = ring.commit(z)
        assert len(ring.totals) == min(n + 1, 3)
        assert all(
            a.untyped_storage().nbytes() == 4 for a in (*ring.totals, ring.prior)
        )


def test_current_and_future_writes_are_excluded():
    k, v, p, s, a = case()
    source = c.partition(s, p, a, k, v, "surviving", rule="capped")
    x, y = (z.dense().clone() for z in (k, v))
    for z in (x, y):
        z[:, int(p[3]) :].fill_(1)
    scan = memory.scan(block.state_of(x, y), None, None)
    scan = scan._replace(full=scan.full[:, -8:], old=scan.old[:, -8:])
    other = c.partition(
        scan, p, a, Pages((x,)), Pages((y,)), "surviving", rule="capped"
    )
    assert all(
        torch.equal(left[:, :4], right[:, :4]) for left, right in zip(source, other)
    )
    assert not torch.equal(source[0][:, 4:], other[0][:, 4:])


def test_rejects_wrong_history_and_bad_promotions():
    k, v, p, s, a = case()
    for bad in (torch.zeros_like(a), a + 4096, a - 4096):
        with pytest.raises(ValueError, match="sparse pages"):
            c.partition(s, p, bad, k, v, "surviving", rule="capped")
    with pytest.raises(ValueError, match="corrected"):
        c.partition(s, p, a, k, v, "surviving", True, rule="capped")
    with pytest.raises(ValueError, match="segment"):
        c.partition(s, p + 8, a, k, v, "surviving", rule="capped")
