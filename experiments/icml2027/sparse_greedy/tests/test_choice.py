from types import SimpleNamespace
import pytest
import torch

from sparse_greedy import choose, from_terms


def check(z, c, ids, w, tiles=(1024, 9)):
    kind = c.dtype
    dense = z.to(kind).softmax(-1) * c[:, None]
    dense.scatter_add_(1, ids, w)
    maximum, winner = dense.max(-1)
    for tile in tiles:
        result = choose(z, c.log(), ids, w.log(), tile=tile)
        assert torch.equal(result.ids, winner)
        torch.testing.assert_close(
            result.log_prob,
            maximum.log(),
            atol=1.0e-10 if kind == torch.float64 else 2.0e-5,
            rtol=0,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize(
    "sizes",
    [(1, 3, 0), (2, 1, 5), (11, 112, 96), (7, 31, 48), (4, 23, 7), (3, 248070, 48)],
)
def test_disjoint_and_overlapping(dtype, sizes):
    n, v, k = sizes
    rng = torch.Generator().manual_seed(4287)
    kind = torch.float64 if dtype == torch.float64 else torch.float32
    z = torch.randn((n, v), generator=rng).to(dtype)
    ids = torch.randint(v, (n, k), generator=rng)
    p = torch.randn((n, k + 1), dtype=kind, generator=rng).softmax(-1)
    if k >= 5:
        ids[:, 0] = z.argmax(-1)
        ids[:, -1] = ids[:, 1]
        ids[:, -2] = ids[:, 0]
    check(z, p[:, 0], ids, p[:, 1:], tiles=(4096, 32768) if v > 1000 else (1, 5, 4096))


def test_exact_ties_overlapping_max_padding_and_extremes():
    z = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [3e20, 3e20, 3e20],
            [1e9, -1e9, 0.0],
            [-1000.0, -1001.0, -999.0],
        ],
        dtype=torch.float64,
    )
    c = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.5], dtype=z.dtype)
    ids = torch.tensor(
        [[2, 1, 2, 1], [2, 0, 0, 0], [0, 2, 2, 0], [1, 2, 0, 0], [1, 1, 1, 2]]
    )
    mass = torch.tensor(
        [
            [0.25, 0.25, 0.25, 0.25],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.25, 0.25, 0.5],
            [0.0, 0.0, 0.0, 0.0],
            [0.125, 0.125, 0.25, 0.0],
        ],
        dtype=z.dtype,
    )
    check(z, c, ids, mass)


def test_invalid_ids_nonfinite_scores_and_channel_mass():
    z = torch.zeros(1, 3)
    ids = torch.tensor([[1]])
    keep = torch.zeros(1)
    w = torch.full((1, 1), -torch.inf)
    for arg in (ids - 2, ids + 2):
        with pytest.raises(ValueError, match="ID"):
            choose(z, keep, arg, w)
    for bad in (torch.nan, torch.inf, -torch.inf):
        with pytest.raises(ValueError, match="vocabulary"):
            choose(torch.full_like(z, bad), keep, ids, w)
    for bad in (1.0, -torch.inf, torch.nan):
        with pytest.raises(ValueError, match="mass"):
            choose(z, torch.full_like(keep, bad), ids, w)
    with pytest.raises(ValueError, match="tile"):
        choose(z, keep, ids, w, tile=False)


def test_decoding_uses_only_the_selected_addresses():
    read = SimpleNamespace(
        ids=torch.tensor([[[0, 0, 2], [1, 1, 2]]]),
        valid=torch.tensor([[[False, True, True], [False, False, False]]]),
    )
    terms = SimpleNamespace(
        pointer=torch.tensor(
            [
                [
                    [[-30.0, -0.5, -0.5], [0.0, 0.75, 0.25]],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                ]
            ]
        )
        .clamp_min(0)
        .log(),
        log_copy=torch.tensor([[[0.2, 0.8], [0.0, 0.0]]]).log(),
        log_keep=torch.tensor([[[0.8, 0.2], [1.0, 1.0]]]).log(),
    )
    mask = torch.tensor([[[False, True], [True, False]]])
    z = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    out = from_terms(z, read, terms, mask)
    assert out.ids.tolist() == [0, 2]
    assert out.log_prob[0].exp().item() == pytest.approx(0.8 * 0.75 + 0.2 / 3)
    assert out.log_prob[1].item() == pytest.approx(z[1].log_softmax(-1)[2].item())


def test_dispatch_counts_allocations_and_excludes_aliases():
    from sparse_greedy.audit import Footprint

    raw = torch.zeros(2, 1009)
    ids = torch.tensor([[1, 5, 1], [2, 4, 5]])
    mass = torch.tensor([[0.1, 0.2, 0.3], [0.1, 0.0, 0.8]])
    keep = 1 - mass.sum(1)
    with Footprint(raw.shape) as dense:
        clone = raw.clone()
        clone.view_as(clone)
        clone.add_(0.01)
        clone.softmax(-1)
    assert dense.dense == 2
    assert dense.bytes == 2 * raw.numel() * raw.element_size()
    with Footprint(raw.shape) as opt:
        choose(raw, keep.log(), ids, mass.log(), tile=128)
    assert opt.dense == 0
    assert opt.maximum <= 256


def test_independent_literal_merges_duplicates_and_invalid_support():
    from sparse_greedy.diagnose import literal

    raw = torch.zeros(2, 3)
    ids = torch.tensor([[0, 1, 1], [0, 0, 2]])
    valid = torch.tensor([[False, True, True], [False, False, False]])
    y, loss, vocab, deviation = literal(
        raw,
        ids,
        valid,
        torch.zeros_like(ids, dtype=torch.float32),
        torch.tensor([0.0, 0.0]),
        torch.tensor([0.0, -torch.inf]),
    )
    assert y.tolist() == [1, 0]
    assert loss.exp().tolist() == pytest.approx([2 / 3, 1 / 3])
    assert vocab.exp().tolist() == pytest.approx([1 / 3, 1 / 3])
    assert deviation < 1e-11
    with pytest.raises(ValueError, match="support"):
        literal(raw, ids, valid, torch.zeros_like(raw), torch.zeros(2), torch.zeros(2))


def test_live_storage_tracks_alias_lifetime_without_pinning():
    from sparse_greedy.retained import LiveOutputs

    x = torch.zeros(4, 9)
    with torch.inference_mode(), LiveOutputs(x.shape) as meter:
        a = x.clone()
        b = a[0]
        del a
        assert meter.observe() == 4 * 9 * 4
        c = b.clone()
        assert meter.observe() == (4 * 9 + 9) * 4
        del b
        assert meter.observe() == 9 * 4
        d = c.clone()
        del c, d
        assert meter.observe() == 0
    assert meter.peak_elements == 45 and meter.peak_bytes == 180
    assert meter.bytes == 54 * 4 and meter.allocations == 3
    assert meter.dense == 1
