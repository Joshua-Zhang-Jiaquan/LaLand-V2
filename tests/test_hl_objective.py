import torch

from laland.hl_config import recipe
from laland.hl_model import Pair
from laland.hl_objective import Objective, chunk_ce, group_parameters


def test_ce_reference():
    h = torch.randn(2, 5, 8, requires_grad=True)
    w = torch.randn(101, 8, requires_grad=True)
    ids = torch.randint(101, (2, 5))
    mask = torch.tensor([[0, 1, 0, 1, 0], [0, 0, 0, 0, 1]]).bool()
    loss = chunk_ce(h, w, ids, mask, 1).sum()
    ref = torch.nn.functional.cross_entropy(
        (h[:, :-1] @ w.T)[mask[:, 1:]], ids[:, 1:][mask[:, 1:]], reduction="sum"
    )
    torch.testing.assert_close(loss, ref)
    for a, b in zip(torch.autograd.grad(loss, (h, w)), torch.autograd.grad(ref, (h, w))):
        torch.testing.assert_close(a, b)


def test_objective_isolation():
    torch.manual_seed(31)
    p = Pair(recipe("tiny"), "diffusion")
    x = torch.randint(101, (2, 21))
    clean = torch.randn(2, 21, 8, requires_grad=True)
    args = (x, torch.ones_like(x, dtype=torch.bool), ["a", "b"], [12, 4], 1, 0)
    objective = Objective(p)
    ce, aux, *_ = objective(*args, clean)
    ce2, aux2, *_ = objective(*args, clean.flip(1))
    torch.testing.assert_close(ce, ce2)
    assert not torch.allclose(aux, aux2)
    params = (p.high.bridge.weight, p.high.feedback.weight, p.high.refiner.out.weight, clean)
    grads = torch.autograd.grad(ce.sum() + aux, params, allow_unused=True)
    assert grads[-1] is None and all(g.norm() > 0 for g in grads[:-1])
    low = Pair(recipe("tiny"), "low")
    assert {group["owner"] for group in group_parameters(low)} == {"L"}
