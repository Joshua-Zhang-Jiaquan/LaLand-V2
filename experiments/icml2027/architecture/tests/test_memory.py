"""Independent numerical and structural checks on artificial data."""

from types import SimpleNamespace

import pytest
import torch

from architecture import memory
from architecture.archive import Pages, lookup, query_index
from model import state_of


def reference(k, v, f, w, selected):
    """Replay in FP64, applying decay even on excluded pages. Never subtract."""
    d = k.size(-1)
    phi = (
        torch.cat([torch.softmax(k.double(), -1), torch.softmax(-k.double(), -1)], -1)
        * (d / 2) ** 0.5
    )
    writes = phi.transpose(-1, -2) @ torch.nn.functional.pad(v.double(), (0, 1), value=1.0)
    states = []
    for p in range(0, k.size(1), 2):
        state = torch.zeros_like(writes[:, 0])
        for i in range(p):
            if f is not None:
                state = state * f[:, i].double()
            keep = (selected[:, p // 2] != i).all(-1) & (i != p - 1)
            update = writes[:, i] if w is None else w[:, i].double() * writes[:, i]
            state = state + keep[:, None, None, None] * update
        states.append(state)
    return torch.stack(states, 1)


@pytest.mark.parametrize("gates", ["additive", "forget", "write", "gated"])
@pytest.mark.parametrize("mode", ["surviving", "evicted"])
def test_exclusion_matches_fp64_across_scan_tiles_and_segments(gates, mode):
    torch.manual_seed(601)
    b, n, h, d = 2, 138, 2, 4
    width = 7 if mode == "evicted" else None
    k = torch.randn(b, n, h, 16, d)
    v = torch.randn_like(k)
    f = 0.8 + 0.2 * torch.rand(b, n, h, 2 * d, 1) if gates in ("forget", "gated") else None
    w = torch.rand(b, n, h, 2 * d, 1) if gates in ("write", "gated") else None
    pos = torch.arange(0, n, 2)
    lag = width or 44
    selected = (pos[:, None] - torch.tensor([2, lag])).clamp_min(-1).expand(b, -1, -1).clone()
    selected[1, :, 0] = -1
    expected = reference(k, v, f, w, selected)
    past = keys = values = None
    results = []
    for start, end in [(0, 2), (2, 70), (70, 86), (86, n)]:
        sub = slice(start, end)
        reads = slice(start // 2, end // 2)
        keys = Pages.append(keys, k[:, sub])
        values = Pages.append(values, v[:, sub])
        scan = memory.scan(
            state_of(k[:, sub], v[:, sub]),
            None if f is None else f[:, sub],
            None if w is None else w[:, sub],
            past,
            width,
        )
        observed, _, _, valid, bg = memory.partition(
            scan, pos[reads], selected[:, reads], keys, values, mode
        )
        assert (bg + valid.sum(-1) == 16 * pos[reads]).all()
        assert (observed[..., -1] >= 0).all()
        if gates == "additive" and mode == "surviving":
            direct = memory.partition(
                scan, pos[reads], selected[:, reads], keys, values, "subtract"
            )[0]
            torch.testing.assert_close(direct.double(), expected[:, reads], atol=4e-5, rtol=2e-5)
        results.append(observed)
        history = scan.history
        if width is not None:
            keys, values = keys.tail(width), values.tail(width)
            if history is not None:
                history = history[0], history[1].tail(width)
        past = SimpleNamespace(full=scan.final, prior=scan.prior, history=history, delay=scan.delay)
    observed = torch.cat(results, 1)
    torch.testing.assert_close(observed.double(), expected, atol=4e-5, rtol=2e-5)


def test_evicted_only_retains_tiny_survivors_after_large_recent_write():
    # An extreme write makes direct subtraction round away the positive remainder.
    k = torch.zeros(1, 12, 1, 16, 2)
    v = torch.ones_like(k)
    f = torch.full((1, 12, 1, 4, 1), 0.8)
    w = torch.ones_like(f)
    w[:, :7] = 1e-10
    pos = torch.arange(0, 12, 2)
    selected = (pos[:, None] - torch.tensor([2, 3])).clamp_min(-1)[None]
    scan = memory.scan(state_of(k, v), f, w, width=3)
    args = (scan, pos, selected, Pages((k,)), Pages((v,)))
    fifo = memory.partition(*args, "evicted")[0]
    reference_state = reference(k, v, f, w, selected)
    assert (fifo[:, -1, ..., -1] > 0).all()
    torch.testing.assert_close(fifo.double(), reference_state, atol=1e-14, rtol=1e-5)


def test_no_correction_and_no_sparse_controls():
    k = torch.randn(2, 12, 2, 16, 4)
    v = torch.randn_like(k)
    pos = torch.arange(0, 12, 2)
    selected = (pos[:, None] - torch.tensor([2, 3])).clamp_min(-1)[None].expand(2, -1, -1)
    scan = memory.scan(state_of(k, v), None, None)
    args = (scan, pos, selected, Pages((k,)), Pages((v,)))
    for mode, disabled in (("uncorrected", False), ("surviving", True)):
        state, _, _, valid, bg = memory.partition(*args, mode, disabled)
        torch.testing.assert_close(state, scan.full)
        assert (bg == 16 * pos).all()
        assert bool(valid.any()) != disabled


@pytest.mark.parametrize("collision", [True, False])
def test_angular_lookup_exactly_matches_serial_search(collision):
    torch.manual_seed(778)
    b, s = 2, 60
    k = torch.randint(1 if collision else 8, (b, 4, 2 * s))
    q = torch.randint(1 if collision else 8, (b, 4, s))
    pos = torch.arange(0, s * 2, 2)
    ids, index = lookup(k, q, pos, 0)
    assert ids.shape == (b, s, 64)
    for i in range(b):
        for j, p in enumerate(pos.tolist()):
            found = set()
            for table in range(4):
                matches = [x for x in range(p - 1) if k[i, table, x] == q[i, table, j]]
                found.update(matches[-16:])
            for lag in [2, 3]:
                if len(found) < 2 and p >= lag:
                    found.add(p - lag)
            assert sorted(found) == ids[i, j][ids[i, j] >= 0].tolist()
    carry = None
    parts = []
    for start, end in [(0, 5), (5, 47), (47, s)]:
        query = q[:, :, start : start + 1]
        observed = query_index(query, pos[start : start + 1], carry)
        assert torch.equal(observed, ids[:, start : start + 1])
        piece, carry = lookup(
            k[:, :, 2 * start : 2 * end], q[:, :, start:end], pos[start:end], 2 * start, carry
        )
        parts.append(piece)
    assert torch.equal(torch.cat(parts, 1), ids)
    assert torch.equal(index, carry)
    assert index.numel() == b * 4 * 4096 * 17


def test_incremental_archive_and_physical_eviction():
    pieces = [torch.arange(i, i + 2).reshape(1, 2, 1) for i in range(0, 252, 2)]
    archive = None
    for x in pieces:
        archive = Pages.append(archive, x)
    assert len(archive.chunks) <= 8
    tail = archive.tail(11)
    assert sum(x.size(1) for x in tail.chunks) == 11
    assert tail.size(1) == archive.size(1) == 252
    ids = torch.tensor([[[-1, 240, 241, 250, 251, 252]]])
    assert tail.fetch(ids).flatten().tolist() == [0, 0, 241, 250, 251, 0]
