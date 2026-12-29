"""Generated prefixes only, one CPU thread."""

import pytest
import torch

from joint_adjoint.operator import same_bits
from numerics.exclusion import replay
from suffix_replay.checked import stream
from suffix_replay.cost import count
from suffix_replay.coverage import generate, routes, summarize
from suffix_replay.numerical import run_case
from suffix_replay.suffix import eligible


def samples(mode, quantized=False):
    g = torch.Generator().manual_seed(6923)

    def draw(*shape):
        return torch.randn(*shape, generator=g)

    n = 22
    k, v = [draw(2, n, 2, 16, 8) for _ in range(2)]
    if quantized:
        k, v = k.bfloat16(), v.bfloat16()
    f = 0.8 + 0.2 * draw(2, n, 2, 16, 1).sigmoid() if mode in ("forget", "gated") else None
    w = 0.0001 + 0.9999 * draw(2, n, 2, 16, 1).sigmoid() if mode in ("write", "gated") else None
    ids = torch.full((2, n // 2, 2), -1, dtype=torch.long)
    ids[:, 1, 0] = 0
    ages = ((2, 3), (3, 2), (2, 4), (3, 4), (2, 7), (9, 10))
    for i in range(2, n // 2):
        for b in range(2):
            candidate = torch.tensor(ages[(i - 2 + b) % len(ages)])
            ids[b, i] = 2 * i - candidate
    return tuple(None if t is None else t.requires_grad_() for t in (k, v, f, w)), ids


def oracle(inputs, chosen):
    k, v, f, w = inputs
    identity = torch.ones_like(k[..., :1, :1]).expand(-1, -1, -1, 16, -1)
    f = identity if f is None else f
    w = identity if w is None else w
    rows = []
    for b in range(k.size(0)):
        sl = slice(b, b + 1)
        states = [k.new_zeros(1, 1, 2, 16, 9)]
        for i in range(1, chosen.size(1)):
            states.append(
                replay(k[sl], v[sl], f[sl], w[sl], 2 * i, chosen[b, i].tolist(), torch.float64)
            )
        rows.append(torch.cat(states, 1))
    return torch.cat(rows, 0)


def adjoint(state, leaves):
    g = torch.Generator().manual_seed(9242)
    probe = torch.randn(state.shape, generator=g)
    return torch.autograd.grad((state * probe).sum(), [a for a in leaves if a is not None])


@pytest.mark.parametrize("width", [3, 4, 8, 16])
@pytest.mark.parametrize("mode", ["additive", "write", "forget", "gated"])
def test_stream_positive_and_all_gradients(mode, width):
    inputs, ids = samples(mode)
    # Six-page cuts leave a short four-page tail. The oldest queued values
    # can be carried across several replay groups.
    (native, state, rk, rv, valid, bg, used), cursor = stream(
        inputs, ids, width, 6, group=2, checkpoint=True
    )
    assert cursor.keys.size(1) == cursor.values.size(1) == 22
    assert not state[:, :2].count_nonzero()
    assert (state[:, 2:, ..., -1] > 0).all()
    same_bits(native[~used], state[~used])
    assert used.any() and not used[:, :2].any()
    assert torch.equal(bg[:, 2:], (torch.arange(4, 22, 2) - 3).expand(2, -1) * 16)
    assert valid[:, 2:].all()
    for x, out in zip(inputs[:2], (rk, rv), strict=True):
        for i in range(2, ids.size(1)):
            for b in range(2):
                positions = [2 * i - 1, *ids[b, i].tolist()]
                expected = x[b, positions].transpose(0, 1).flatten(1, 2)
                same_bits(expected, out[b, i])
    full = tuple(None if x is None else x.detach().double().requires_grad_() for x in inputs)
    truth = oracle(full, ids)
    torch.testing.assert_close(state.double(), truth, rtol=5e-5, atol=1e-5)
    actual = adjoint(state, inputs)
    wanted = adjoint(truth, full)
    for a, b in zip(actual, wanted, strict=True):
        assert torch.isfinite(a).all()
        assert (a.double() - b).norm() / b.norm() < 1e-5


@pytest.mark.parametrize("width", [3, 4, 8])
def test_checkpoint_and_rank_order(width):
    inputs, ids = samples("gated", True)

    def read(ck):
        out, _ = stream(inputs, ids, width, 6, group=2, checkpoint=ck)
        return out, adjoint(out[1], inputs)

    base = read(False)
    same_bits(base, read(True))
    flipped, _ = stream(inputs, ids.flip(-1), width, 6)
    mask = base[0][-1]
    same_bits(flipped[1][mask], base[0][1][mask])
    same_bits(flipped[-1], mask)


@pytest.mark.parametrize("width", [3, 4, 8])
def test_suffix_causal_and_promoted_decay(width):
    x, ids = samples("gated")
    p = 12
    ids[:, p // 2] = torch.tensor([p - 2, p - 3])
    out, _ = stream(x, ids, width, 6, group=2, checkpoint=True)
    assert out[-1][:, p // 2].all()
    k, v, f, w = torch.autograd.grad(out[1][:, p // 2].sum(), x)
    assert all(not a[:, p:].count_nonzero() for a in (k, v, f, w))
    # All three promoted writes vanish. Their decays still affect the older state.
    assert all(not a[:, p - 3 : p].count_nonzero() for a in (k, v, w))
    assert (f[:, p - 3 : p].abs().sum((0, 2, 3, 4)) > 0).all()
    assert v[:, 0].count_nonzero()
    other = [a.detach().clone() for a in x]
    for t in other[:2]:
        t[:, p:] *= -1
    mutated, _ = stream(other, ids, width, 6)
    same_bits(out[1][:, : p // 2 + 1], mutated[1][:, : p // 2 + 1])


@pytest.mark.parametrize("mode", ["additive", "gated"])
def test_near_and_remote_precision(mode):
    near = run_case("adversarial", mode, 3)
    assert near["native"]["max_mass_relative"] > 1e-4
    assert near["suffix"]["max_mass_relative"] < 1e-5
    assert near["suffix"]["worst_state_derivative_relative"] < 1e-5
    far = run_case("both-older", mode, 3)
    assert not far["positive_used"] and far["native"] == far["suffix"]
    rescued = run_case("both-older", mode, 8)
    assert rescued["positive_used"] and rescued["suffix"]["max_mass_relative"] < 1e-5


def test_eligibility_rejects_invalid_ids():
    ids = torch.tensor([[[8, 7], [7, 8], [7, 7], [9, 8], [10, 7], [-1, 8], [6, 7]]])
    assert eligible(ids, torch.full((7,), 10), 3).tolist() == [
        [True, True, False, False, False, False, False]
    ]
    with pytest.raises(ValueError):
        eligible(ids, torch.full((7,), 10), 5)


def test_original_lexical_prefix_traces():
    local = generate("repeated-page", 4096, 1)
    a = routes(local)
    same_bits(a, routes(local, 64))
    assert summarize(a, 4096)["suffix"]["3"]["older_fraction"] == 0
    periodic = routes(generate("period-128", 4096, 1))
    metrics = summarize(periodic, 4096)
    assert metrics["suffix"]["3"]["one_older"] > 0
    assert metrics["suffix"]["64"]["older_fraction"] == metrics["suffix"]["3"]["older_fraction"]
    x = generate("small-alphabet", 4096, 9)
    y = x.clone()
    y[:, 128:] = 0
    same_bits(routes(x)[:, :65], routes(y)[:, :65])


@pytest.mark.parametrize("width", [3, 4, 16])
@pytest.mark.parametrize("gated", [False, True])
def test_shape_accounting_matches_eager_cpu(width, gated):
    opts = dict(heads=1, dim=8, pages=32, width=width, gated=gated)
    assert count(**opts, device="meta") == count(**opts, device="cpu")
    large = count(width=width, gated=gated)
    if width == 3 and not gated:
        assert large["persistent_carry_bytes"] == 66560
        assert large["forward"].get("matrix_fp_ops", 0) == 0
        assert large["forward"]["element_selects"] == 128 * 2 * 128 * 65
        assert large["saved_storage_upper"] == 128
