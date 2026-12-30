"""Tiny generated CPU inputs and a dense FP64 omission oracle for the fixed-span read."""

import math
from functools import partial
from unittest.mock import patch

import pytest
import torch

import model as block
from architecture import archive, memory, network
from read_horizon import state


def _inputs(dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(12030)
    return tuple(torch.randn(2, 16, 2, 16, 4, generator=g).to(dtype) for _ in range(2))


def _original(k, v, end=8):
    # Different chunk boundaries for K and V exercise slicing and exact reads independently.
    a, b = k[:, :end], v[:, :end]
    if end:
        native = memory.scan(block.state_of(a, b), None, None)
        prior, full = native.prior, native.final
    else:
        full = torch.zeros(2, 1, 2, 8, 5)
        prior = full.clone()
    return network.Carry(
        encoder=(torch.ones(2, 1),),
        last=torch.zeros(2, 1, 8),
        prior=prior,
        full=full,
        keys=archive.Pages(a.split(3, dim=1)),
        values=archive.Pages(b.split(5, dim=1)),
        route=archive.Pages((torch.empty(2, end, 0),)),
        history=None,
        index=torch.arange(4),
        delay=None,
        latent=None,
        copy_ids=archive.Pages((torch.arange(2 * end * 16, dtype=torch.int32).view(2, end, 16),)),
    )


def _dense(k, v, row, visible):
    """Contract retained tokens directly in FP64, with no archive, scan or partition calls."""
    h, d = k.size(2), k.size(-1)
    if not visible:
        return torch.zeros(h, 2 * d, d + 1, dtype=torch.float64)
    x, y = (t[row, visible].double().transpose(0, 1).reshape(h, -1, d) for t in (k, v))

    def norm(z):
        weight = z.exp()
        return weight / weight.sum(-1, keepdim=True)

    phi = torch.cat((norm(x), norm(-x)), -1) * math.sqrt(d / 2)
    values = torch.cat((y, torch.ones_like(y[..., :1])), -1)
    return phi.transpose(-1, -2) @ values


def _close(actual, expected):
    torch.testing.assert_close(actual.double(), expected, atol=2e-5, rtol=2e-5)


def _snapshot(past):
    tensors = (
        *past.encoder,
        past.last,
        past.prior,
        past.full,
        *past.keys.chunks,
        *past.values.chunks,
        *past.route.chunks,
        past.index,
        *past.copy_ids.chunks,
    )
    return [(x, x.clone()) for x in tensors]


def _assert_unchanged(snapshot):
    for x, expected in snapshot:
        assert torch.equal(x, expected)


def _suffix(k, v, start=4):
    past = state.recent(_original(k, v), start)
    scan = memory.scan(block.state_of(k[:, 8:], v[:, 8:]), None, None, past)
    keys = archive.Pages.append(past.keys, k[:, 8:])
    values = archive.Pages.append(past.values, v[:, 8:])
    pos = torch.tensor([8, 10, 12, 14])
    chosen = torch.tensor([[[0, 1], [4, 2], [9, 4], [1, -1]], [[6, 4], [0, 1], [2, 5], [12, 4]]])
    return scan, pos, chosen, keys, values, "surviving"


def _boundary(past):
    return memory.Scan(past.full, past.prior, past.prior, past.full, None, None, None, None)


def _verify(k, v, pos, chosen, result, start, disabled=False):
    background, rk, rv, valid, count = result
    assert background.dtype == torch.float32
    assert valid.dtype == torch.bool and count.dtype == torch.long
    for row in range(k.size(0)):
        for j, p in enumerate(pos.tolist()):
            ids = [-1] * 3 if disabled else [p - 1, *chosen[row, j].tolist()]
            kept = [i for i in range(start, p) if i not in ids]
            assert int(count[row, j]) == len(kept) * 16
            _close(background[row, j], _dense(k, v, row, kept))
            if not kept:
                assert not background[row, j].count_nonzero()
            for lane, page in enumerate(ids):
                part = slice(lane * 16, (lane + 1) * 16)
                assert (valid[row, j, part] == (page >= 0)).all()
                for raw, exact in ((k, rk), (v, rv)):
                    expected = raw[row, page] if page >= 0 else torch.zeros_like(raw[row, 0])
                    assert exact.dtype == raw.dtype
                    assert torch.equal(exact[row, j, :, part], expected)


@pytest.mark.parametrize("start", [0, 3, 4, 7, 8])
@torch.inference_mode()
def test_rebuild_original_recent_writes_preserving_carry(start):
    k, v = _inputs()
    source = _original(k, v)
    # A tempting long-prefix difference would use these deliberately wrong totals.
    source = source._replace(
        full=torch.full_like(source.full, 1e20), prior=torch.full_like(source.prior, -1e20)
    )
    snapshot = _snapshot(source)
    with (
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
        patch.object(
            archive.Pages, "dense", side_effect=AssertionError("materialized distant prefix")
        ),
        patch.object(block, "state_of", wraps=block.state_of) as writes,
    ):
        recent = state.recent(source, start)
    assert isinstance(recent, network.Carry)
    for name in source._fields:
        if name not in ("full", "prior"):
            assert getattr(recent, name) is getattr(source, name)
    if start == 8:
        assert writes.call_count == 0
    else:
        assert writes.call_count == 1
        for arg, raw in zip(writes.call_args.args, (k, v), strict=True):
            assert arg.dtype == torch.bfloat16 and torch.equal(arg, raw[:, start:8])
    for row in range(2):
        _close(recent.full[row, 0], _dense(k, v, row, list(range(start, 8))))
        _close(recent.prior[row, 0], _dense(k, v, row, list(range(start, 7))))
    _assert_unchanged(snapshot)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_batched_far_near_mixed_and_padded_lanes(dtype):
    k, v = _inputs(dtype)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        args = _suffix(k, v)
        scan, pos, chosen, keys, values, _ = args
        saved = [
            (x, x.clone()) for x in (scan.full, scan.old, pos, chosen, *keys.chunks, *values.chunks)
        ]
        bank = partial(state.partition, start=4)(*args)
        native = memory.partition(
            memory.scan(block.state_of(k[:, 8:], v[:, 8:]), None, None, _original(k, v)), *args[1:]
        )
        reverse = state.partition(scan, pos, chosen.flip(-1), keys, values, "surviving", start=4)
    _verify(k, v, pos, chosen, bank, 4)
    # Both distant promotions stay exact with no subtraction from the recent sum.
    assert torch.equal(bank[0][0, 0], scan.old[0, 0])
    assert bank[4].tolist() == [[48, 64, 80, 144], [16, 80, 96, 112]]
    for exact, original in zip(bank[1:4], native[1:4], strict=True):
        assert torch.equal(exact, original)
    torch.testing.assert_close(bank[0], reverse[0], atol=2e-5, rtol=2e-5)
    assert torch.equal(bank[4], reverse[4])
    _assert_unchanged(saved)


@torch.inference_mode()
def test_zero_cutoff_uses_native_correction_and_no_sparse_keeps_latest():
    k, v = _inputs()
    args = _suffix(k, v, start=0)
    observed = state.partition(*args, start=0)
    reference = memory.partition(*args)
    assert all(torch.equal(a, b) for a, b in zip(observed, reference, strict=True))
    scan, pos, chosen, keys, values, mode = _suffix(k, v, start=4)
    disabled = state.partition(scan, pos, chosen, keys, values, mode, True, start=4)
    _verify(k, v, pos, chosen, disabled, 4, True)
    assert torch.equal(disabled[0], scan.full)
    empty = torch.full_like(chosen, -1)
    recency = state.partition(scan, pos, empty, keys, values, mode, start=4)
    _verify(k, v, pos, empty, recency, 4)
    assert torch.equal(recency[0], scan.old)


@pytest.mark.parametrize("start", [5, 6, 7, 8])
@torch.inference_mode()
def test_read_only_exact_pages_when_background_is_empty(start):
    k, v = _inputs()
    past = state.recent(_original(k, v), start)
    pos = torch.tensor([8])
    chosen = torch.tensor([[[5, 6]], [[6, 5]]])
    bank = state.partition(
        _boundary(past), pos, chosen, past.keys, past.values, "surviving", start=start
    )
    _verify(k, v, pos, chosen, bank, start)
    assert bank[3].all() and not bank[4].count_nonzero()
    assert not bank[0].count_nonzero()


@torch.inference_mode()
def test_empty_initial_prefix():
    k, v = _inputs()
    past = state.recent(_original(k, v, 0), 0)
    pos = torch.tensor([0])
    chosen = torch.full((2, 1, 2), -1)
    bank = state.partition(
        _boundary(past), pos, chosen, past.keys, past.values, "surviving", start=0
    )
    _verify(k, v, pos, chosen, bank, 0)


@torch.inference_mode()
def test_no_future_or_distant_write_leaks():
    k, v = _inputs()
    args = _suffix(k, v)
    base = state.partition(*args, start=4)
    altered = [x.clone() for x in (k, v)]
    for x in altered:
        x[:, 10:] *= -5
    other_args = _suffix(*altered)
    other = state.partition(*other_args, start=4)
    for a, b in zip(base, other, strict=True):
        assert torch.equal(a[:, :2], b[:, :2])
    assert torch.equal(args[0].full[:, :2], other_args[0].full[:, :2])
    for x in altered:
        x[:, :4] *= -3
    far_args = _suffix(*altered)
    far = state.partition(*far_args, start=4)
    assert torch.equal(other[0], far[0])
    assert not torch.equal(other[1], far[1])
    assert not torch.equal(other[2], far[2])


@torch.inference_mode()
def test_reject_wrong_membership_mode_and_mass():
    k, v = _inputs()
    args = _suffix(k, v)
    scan, pos, chosen, keys, values, mode = args
    for pair in ((1, 1), (4, 4), (7, 1), (8, 0), (-2, 0)):
        bad = chosen.clone()
        bad[0, 0] = torch.tensor(pair)
        with pytest.raises(ValueError):
            state.partition(scan, pos, bad, keys, values, mode, start=4)
    for bad in ("subtract", "uncorrected", "evicted"):
        with pytest.raises(ValueError):
            state.partition(*args[:-1], bad, start=4)
    with pytest.raises(ValueError, match="count"):
        state.partition(*args, start=0)
    for bad in (
        scan._replace(history=object()),
        scan._replace(delay=object()),
        scan._replace(full=scan.full + float("nan")),
        scan._replace(old=-scan.old),
    ):
        with pytest.raises(ValueError):
            state.partition(bad, *args[1:], start=4)
    shifted = scan.full.clone()
    shifted[..., 0] += 1
    with pytest.raises(ValueError, match="latest"):
        state.partition(scan._replace(full=shifted), *args[1:], start=4)
    # Keep total mass and full-minus-old fixed. Removing both near writes now
    # leaves one negative coordinate despite apparently valid input counts.
    full, old = scan.full.clone(), scan.old.clone()
    amount = old[1, 0, 0, 0, -1].clone()
    for t in (full, old):
        t[1, 0, 0, 0, -1] -= amount
        t[1, 0, 0, 1, -1] += amount
    with pytest.raises(ValueError, match="corrected"):
        state.partition(scan._replace(full=full, old=old), *args[1:], start=4)
    with pytest.raises(ValueError):
        state.recent(_original(k, v)._replace(history=object()), 4)
    for start in (-1, 9, 1.5, True):
        with pytest.raises(ValueError):
            state.recent(_original(k, v), start)
