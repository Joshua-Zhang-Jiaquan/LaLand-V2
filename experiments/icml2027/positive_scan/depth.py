"""Very narrow matrix probes at a 4096-page prefix. No full-width model."""

import json

import torch

from .scan import scan


def relative(x, y):
    return float((x.detach().double() - y.detach()).norm() / y.detach().norm())


def narrow():
    if torch.get_num_threads() != 1:
        raise ValueError("one CPU thread required")
    p = 4096
    older = [p - 31, p - 1441]
    exact = [p - 1, *older]
    generator = torch.Generator().manual_seed(551)
    x = torch.rand(1, p, 1, 2, 3, generator=generator)
    x[..., :-1] -= 0.5
    x[..., -1] *= 0.01
    x[:, older] *= 2000.0
    f = 0.999 + 0.0007 * torch.rand(1, p, 1, 2, 1, generator=generator)
    w = torch.full_like(f, 1.1e-4)
    w[:, older] = 0.999
    probe = torch.randn(1, 1, 1, 2, 3, generator=generator)
    args = [t.requires_grad_() for t in (x, f, w)]
    result = scan(x, torch.tensor([p]), torch.tensor([[older]]), forget=f, write=w)
    assert result.ids.flatten().tolist() == exact
    assert int(result.tokens) == (p - len(exact)) * 16
    grads = torch.autograd.grad((result.state * probe).sum(), args)

    # One linear-size FP64 sum with the explicit suffix product after each leaf.
    a, b, c = [t.detach().double().requires_grad_() for t in args]
    survival = b[:, 1:].flip(1).cumprod(1).flip(1)
    survival = torch.cat((survival, torch.ones_like(b[:, :1])), 1)
    keep = torch.ones(1, p, 1, 1, 1, dtype=torch.float64)
    keep[:, exact] = 0.0
    ref = (a * c * survival * keep).sum(1, keepdim=True)
    truth = torch.autograd.grad((ref * probe).sum(), (a, b, c))
    assert not grads[0][:, exact].count_nonzero() and not grads[2][:, exact].count_nonzero()
    assert (grads[1][:, exact] != 0).all()
    return dict(
        pages=p,
        queries=1,
        matrix_shape=[2, 3],
        ages=[p - j for j in exact],
        state_l2=relative(result.state, ref),
        mass_max_rel=float(
            ((result.state.detach()[..., -1] / ref.detach()[..., -1]) - 1).abs().max()
        ),
        gradients_l2={
            name: relative(u, v)
            for name, u, v in zip(("matrix", "forget", "write"), grads, truth, strict=True)
        },
    )


def signed_counterexample():
    x = torch.tensor([[1.0e8, 1.0], [1.0, 1.0], [-1.0e8, 1.0], [1.0, 1.0]]).view(1, 4, 1, 1, 2)
    state = scan(x, torch.tensor([4]), recent=False).state
    return dict(tree=state.flatten().tolist(), fp64=x.double().sum(1).flatten().tolist())


if __name__ == "__main__":
    print(
        json.dumps(
            dict(narrow=narrow(), signed=signed_counterexample()), indent=2, sort_keys=True
        )
    )
