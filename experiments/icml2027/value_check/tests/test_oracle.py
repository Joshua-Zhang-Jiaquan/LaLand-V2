"""Generated CPU checks for the two signed-value alarms and their replay path."""

import math

import torch

from value_check.reader import Guarded


def omitted(data, ids):
    """Rebuild each query from zero in FP64. Exact pages decay history but never write."""
    k, v, f, w = (x[0] for x in data)
    phi = torch.cat([z.softmax(-1) for z in (k, -k)], -1) * math.sqrt(k.size(-1) / 2)
    values = torch.cat((v, torch.ones_like(v[..., :1])), -1)
    writes = torch.einsum("phti,phtj->phij", phi, values) * w
    rows = []
    for q, exact in enumerate(ids.tolist()):
        acc = torch.zeros_like(writes[0])
        for page in range(2 * q):
            acc = f[page] * acc
            if page not in exact:
                acc = acc + writes[page]
        rows.append(acc)
    return torch.stack(rows)[None]


def run(data, chosen, cuts):
    reader = Guarded()
    rows, flags = [], []
    start = 0
    for end in cuts:
        k, v, f, w = (x[:, start:end] for x in data)
        pair = chosen[:, start // 2 : end // 2]
        rows.append(reader.step(k, v, pair, forget=f, write=w))
        flags.append(torch.stack(reader.last, -1))
        start = end
    assert reader.calls == chosen.size(1)
    events = torch.cat(flags, 1)
    assert reader.repairs == int(events.any(-1).sum())
    return tuple(torch.cat(col, 1) for col in zip(*rows, strict=True)), events


def test_opposed_tokens_in_one_late_page():
    rng = torch.Generator().manual_seed(8365)
    shape = (1, 26, 2, 16, 3)
    k = torch.rand(shape, generator=rng) - 0.5
    v = torch.rand(shape, generator=rng) - 0.5
    gates = (1, 26, 2, 6, 1)
    f = 0.97 + 0.03 * torch.rand(gates, generator=rng)
    w = 0.6 + 0.3 * torch.rand(gates, generator=rng)
    # The two extreme tokens share a key. Their signed contribution cancels, even
    # though the per-head peak in the second older slot must request repair at p=22.
    k[0, 20, 1, 15] = k[0, 20, 1, 0]
    v[0, 20, 1, 0, 2] = 2**25
    v[0, 20, 1, 15, 2] = -(2**25)
    chosen = torch.full((1, 13, 2), -1, dtype=torch.long)
    chosen[0, 1, 1] = 0
    chosen[0, 2:, 0] = torch.arange(2, 24, 2)
    chosen[0, 11:] = torch.tensor([[-1, 20], [20, 3]])
    stop = torch.arange(0, 26, 2)
    ids = torch.cat([(stop - 1)[:, None], chosen[0]], 1)
    valid = (ids >= 0).repeat_interleave(16, -1)
    raw = (k, v, f, w)
    cuts = (4, 10, 18, 26)
    data = tuple(t.detach().requires_grad_() for t in raw)
    fp64 = tuple(t.double().requires_grad_() for t in raw)
    expected = omitted(fp64, ids)
    bank, flags = run(data, chosen, cuts)
    state, keys, vals, mask, tokens = bank
    assert flags.nonzero().tolist() == [[0, 11, 2], [0, 12, 2]]
    assert not state[:, :2].count_nonzero()
    torch.testing.assert_close(state.double(), expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(mask[0], valid)
    assert torch.equal(tokens[0], 16 * stop - valid.sum(-1))
    for actual, source in ((keys, k), (vals, v)):
        slots = source[0, ids.clamp_min(0)].transpose(1, 2).flatten(2, 3)
        assert torch.equal(actual[0], slots.masked_fill(~valid[:, None, :, None], 0))

    # A native read and a guarded read share a cut. Neither can see later inputs.
    for q in (10, 11):
        probe = torch.rand(state[0, q].shape, generator=rng) - 0.5
        got = torch.autograd.grad(state[0, q], data, probe, retain_graph=q == 10)
        want = torch.autograd.grad(expected[0, q], fp64, probe.double(), retain_graph=q == 10)
        for dx, ref in zip(got, want, strict=True):
            assert not dx[:, 2 * q :].count_nonzero()
            torch.testing.assert_close(dx.double(), ref, atol=2e-5, rtol=3e-5)
        if q == 11:
            for dx in (got[0], got[1], got[3]):
                assert not dx[:, 20:22].count_nonzero()
            assert got[2][:, 20:22].abs().sum() > 0

    changed = tuple(t.clone() for t in raw)
    for t, value in zip(changed, (3.0, 2**24, 0.81, 0.25), strict=True):
        t[:, 22:] = value
    other, events = run(changed, chosen, cuts)
    assert events[0, 12, 1] and not flags[0, 12, 1]
    for x, y in zip((*bank, flags), (*other, events), strict=True):
        assert torch.equal(x[:, :12], y[:, :12])


def test_large_recent_value_and_empty_bank_do_not_trigger_selected_alarm():
    k = torch.zeros((1, 10, 1, 16, 2), dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    v[:, 0] = v[:, 5] = 2**20
    # Empty after removing 0, no removal, prior only (5 recent), then both alarms.
    pairs = torch.tensor([[[-1, -1], [0, -1], [-1, -1], [1, -1], [5, 0]]])
    reader = Guarded()
    state, _, values, _, tokens = reader.step(k, v, pairs)
    mass, prior, selected = reader.last
    assert not mass.any()
    assert prior.tolist() == [[False, False, False, True, True]]
    assert selected.tolist() == [[False, False, False, False, True]]
    assert reader.repairs == 2
    assert tokens.tolist() == [[0, 0, 48, 64, 80]]
    assert values.dtype == torch.bfloat16
    assert torch.equal(values[0, 3, :, :16], v[0, 5])
    assert state[0, :, 0, 0, 0].tolist() == [0, 0, 2**23, 2**23, 0]
