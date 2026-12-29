"""Synthetic CPU cases for the independent omission reference."""

import math

import pytest
import torch

from value_sample.reference import states


def _sequential(k, v, p, pair):
    """Token-at-a-time outer products using explicit normalized exponentials."""
    _, heads, _, width = k.shape
    result = torch.zeros(heads, 2 * width, width + 1, dtype=torch.float64)
    for page in range(p - 1):
        if page in pair:
            continue
        x = k[page].double()
        features = []
        for direction in (x, -x):
            e = (direction - direction.amax(-1, keepdim=True)).exp()
            features.append(e / e.sum(-1, keepdim=True))
        phi = torch.cat(features, dim=-1) * math.sqrt(width / 2)
        for t in range(16):
            scale = phi[:, t, :, None]
            result[..., :-1] += scale * v[page, :, t, None, :].double()
            result[..., -1:] += scale
    return result


def _inputs(pages=103, heads=2, width=5):
    g = torch.Generator().manual_seed(173)
    # Noncontiguous token/head layout, including repeated values in both signs.
    x = torch.randn(2, pages, 16, heads, width, generator=g)
    return x[0].transpose(1, 2), x[1].transpose(1, 2)


@pytest.mark.parametrize(
    ("key_dtype", "value_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
    ],
)
def test_matches_sequential_across_tile_edges(key_dtype, value_dtype):
    k, v = _inputs()
    k, v = k.to(key_dtype), v.to(value_dtype)
    pos = torch.tensor([0, 2, 4, 32, 34, 66, 98, 102])
    ids = torch.tensor(
        [[-1, -1], [0, -1], [2, 0], [-1, 9], [32, 31], [64, 5], [-1, -1], [98, 1]]
    )
    actual = list(states(k, v, pos, ids))
    assert len(actual) == len(pos)
    for out, p, pair in zip(actual, pos.tolist(), ids.tolist(), strict=True):
        assert out.shape == (2, 10, 6) and out.dtype == torch.float64 and out.is_cpu
        expected = _sequential(k, v, p, pair)
        torch.testing.assert_close(out, expected, rtol=2e-12, atol=2e-12)


def test_production_width_small_prefix_and_no_graph():
    k, v = _inputs(10, 2, 64)
    pos, ids = torch.tensor([10]), torch.tensor([[4, 2]])
    expected = _sequential(k, v, 10, [4, 2])
    k.requires_grad_()
    v.requires_grad_()
    with torch.enable_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        iterator = states(k, v, pos, ids)
        out = next(iterator)
        assert torch.is_grad_enabled() and not out.requires_grad
        assert next(iterator, None) is None
    assert out.shape == (2, 128, 65)
    torch.testing.assert_close(out, expected, rtol=2e-12, atol=2e-12)


def test_omitted_recent_and_future_pages_are_never_subtracted():
    k, v = _inputs(100)
    pos = torch.tensor([66, 100])
    ids = torch.tensor([[60, 2], [-1, -1]])
    original, later = states(k, v, pos, ids)
    # Extreme selected values would erase valid writes in an aggregate-minus-pair sum.
    v[[2, 60]] = 1e34
    k[65:] = 5
    v[65:] = -1e30
    first, last = states(k, v, pos, ids)
    assert torch.equal(original, first)
    assert not torch.equal(later, last)
    assert torch.all(first[..., -1] > 0)
    assert first.data_ptr() != last.data_ptr()


def test_uniform_features_and_signed_values():
    k = torch.zeros(6, 1, 16, 2)
    v = torch.tensor([2, -3], dtype=torch.bfloat16).expand_as(k)
    (out,) = states(k, v, torch.tensor([6]), torch.tensor([[3, 1]]))
    # Three retained pages, sixteen tokens each, four features of weight 1/2.
    expected = torch.tensor([48, -72, 24], dtype=torch.float64).expand(1, 4, 3)
    assert torch.equal(out, expected)


def test_empty_queries_bank_and_null_pair():
    k, v = _inputs(0)
    pos = torch.empty(0, dtype=torch.long)
    assert not list(states(k, v, pos, torch.empty(0, 2, dtype=torch.long)))
    (zero,) = states(k, v, torch.tensor([0]), torch.tensor([[-1, -1]]))
    assert zero.shape == (2, 10, 6) and not zero.count_nonzero()
    k, v = _inputs(2)
    empty, single = states(k, v, torch.tensor([0, 2]), torch.full((2, 2), -1))
    assert not empty.count_nonzero() and single[..., -1].gt(0).all()
    (omitted,) = states(k, v, torch.tensor([2]), torch.tensor([[-1, 0]]))
    assert not omitted.count_nonzero()


@pytest.mark.parametrize(
    ("positions", "selected"),
    [
        ([-2], [[-1, -1]]),
        ([1], [[-1, -1]]),
        ([10], [[-1, -1]]),
        ([2, 2], [[-1, -1], [0, -1]]),
        ([6, 4], [[2, 0], [2, 0]]),
        ([2], [[0, 0]]),
        ([4], [[-2, 0]]),
        ([4], [[3, 0]]),
        ([4], [[0, 4]]),
        ([0], [[-1, 0]]),
        ([2, 4], [[-1, 0]]),
        ([4], [[1]]),
    ],
)
def test_reject_invalid_boundaries_and_selections(positions, selected):
    k, v = _inputs(8)
    with pytest.raises(ValueError):
        list(states(k, v, torch.tensor(positions), torch.tensor(selected)))


def test_reject_wrong_types_shapes_devices_and_nonfinite_data():
    k, v = _inputs(8)
    p, pair = torch.tensor([4]), torch.tensor([[0, 1]])
    for inputs in (
        (k.half(), v, p, pair),
        (k, v.double(), p, pair),
        (k, None, p, pair),
        (k, v[:4], p, pair),
        (k[..., :8, :], v[..., :8, :], p, pair),
        (k[:, :0], v[:, :0], p, pair),
        (k[..., :0], v[..., :0], p, pair),
        (k[:, 0], v[:, 0], p, pair),
        (k, v, p.int(), pair),
        (k, v, p.view(1, 1), pair),
        (k, v, p, pair.float()),
        (k, v, p, torch.empty(1, 2, device="meta", dtype=torch.long)),
    ):
        with pytest.raises(ValueError):
            list(states(*inputs))
    for bad in (k, v):
        old = bad[7, 0, 0, 0].item()
        bad[7, 0, 0, 0] = float("nan")
        with pytest.raises(ValueError, match="nonfinite"):
            list(states(k, v, p, pair))
        bad[7, 0, 0, 0] = old
