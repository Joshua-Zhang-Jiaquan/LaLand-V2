import pytest
import torch

from laland.audit import counts
from laland.config import recipe
from laland.memory import geometry
from laland.model import LaLand, Stream
from laland.muir import scan
from laland.objective import ce_sum

torch.set_num_threads(1)


def test_budget():
    assert counts("1b")["total"] == 998871202
    assert 150e6 < counts("pilot")["total"] < 250e6


def test_scan_and_gradients():
    torch.manual_seed(4)
    q, k, v, decay, b = [
        torch.rand(2, 3, 81, 4, dtype=torch.double, requires_grad=True) for _ in range(5)
    ]
    state = torch.randn(2, 3, 4, 4, dtype=torch.double, requires_grad=True)
    args = (q, k / 2, v, -decay * 3, b, state)
    expected = scan(*args, 1)
    actual = scan(*args, 49)

    def grads(output):
        return torch.autograd.grad(
            sum(x.square().mean() for x in output), [q, k, v, decay, b, state], retain_graph=True
        )

    for a, e in zip([*actual, *grads(actual)], [*expected, *grads(expected)]):
        torch.testing.assert_close(a, e, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("rank", [0, 3, 8])
def test_regularized_inverse(rank):
    d = torch.randn(2, 16, rank, dtype=torch.double) @ torch.randn(2, rank, 8, dtype=torch.double)
    r = geometry(d)
    a = d.mT @ d
    a.diagonal(dim1=-2, dim2=-1).add_(
        (1e-4 * a.diagonal(dim1=-2, dim2=-1).mean(-1)).clamp_min(1e-8)[:, None]
    )
    torch.testing.assert_close(r @ r.mT, d @ torch.linalg.solve(a, d.mT))


@pytest.fixture
def model():
    torch.manual_seed(123)
    return LaLand(recipe("tiny")).eval()


@torch.no_grad()
def test_prefix_and_segment_causality(model):
    x = torch.randint(0, 512, (2, 561))
    h = model.backbone(x)[0]
    s = Stream()
    prefix = model.commit(x[:, :197], s)[0]
    torch.testing.assert_close(prefix, h[:, :197], rtol=2e-4, atol=1e-5)
    model.commit(x[:, 197:], s)
    a = model.prefill(x, chunk=41)
    for pair, ref in zip(a.cache, s.cache):
        for v, r in zip(pair, ref):
            torch.testing.assert_close(v, r, atol=1e-5, rtol=1e-4)
    assert a.history.total_pages == s.history.total_pages
    torch.testing.assert_close(
        a.history.keys.float(), s.history.keys.float(), atol=0.005, rtol=0.02
    )
    assert a.history.count == 561


@torch.no_grad()
def test_solver_does_not_write_and_generation_commits_once(model):
    x = torch.randint(512, (1, 529))
    s = model.prefill(x)
    condition = model.condition(s)
    before = [a.clone() for pair in s.cache for a in pair]
    for steps in [1, 2, 4, 8]:
        assert model.sample(condition, steps).shape == (1, 16, 32)
    assert s.history.count == 529
    assert all(torch.equal(a, b) for a, b in zip(before, [x for pair in s.cache for x in pair]))
    y = model.generate(s, 19)
    reference = model.prefill(x)
    model.commit(y, reference)
    torch.testing.assert_close(s.last, reference.last, atol=1e-5, rtol=1e-4)
    assert s.history.count == 548
    assert torch.equal(s.history.keys, reference.history.keys)


@torch.no_grad()
def test_fifo_and_recent_tie_break(model):
    s = model.prefill(torch.randint(512, (1, 16 * 8 * 19 + 3)))
    h = s.history
    assert h.keys.size(1) == 16 and h.total_pages == 18
    assert h.page_index(0) is None and h.page_index(256) == 0
    model.router.query.weight.zero_()
    assert model.condition(s).selected.tolist() == [[15, 14]]
    assert model.condition(s, "recent").selected.numel() == 0


def test_zero_prompt_gradient(model):
    x = torch.randn(1, 5, 32, requires_grad=True)
    loss = ce_sum(model, x, torch.tensor([[-100, -100, 1, 2, 3]]))
    loss.backward()
    assert torch.count_nonzero(x.grad[:, :2]) == 0
    assert x.grad[:, 2:].abs().sum() > 0


def test_depthwise_cpu_gradients():
    from laland.muir import depthwise

    conv = torch.nn.Conv1d(32, 32, 4, groups=32, bias=False).double()
    x = torch.randn(2, 21, 32, dtype=torch.double).transpose(1, 2).requires_grad_()
    ref = conv(x)
    out = depthwise(conv, x)
    torch.testing.assert_close(out, ref)
    g = torch.randn_like(out)
    for a, b in zip(
        torch.autograd.grad(out, (x, conv.weight), g), torch.autograd.grad(ref, (x, conv.weight), g)
    ):
        torch.testing.assert_close(a, b)
