"""Exact generated checks outside timing. Compare the body only, with real AdamW."""

from copy import deepcopy

import torch

from stream_cast.candidate import require
from stream_cast.replay import exact
from training.train import optimizer
from .body import vjp


def rng(device):
    result = [torch.default_generator.get_state()]
    if device.type == "cuda":
        result.append(torch.cuda.get_rng_state(device))
    return result


def _apply(body, opt, values):
    # Explicit parameter derivatives start after output, mass and four input gradients.
    require(
        all(p.grad is None for p in body.parameters()),
        "unexpected gradient accumulation",
    )
    for p, grad in zip(body.parameters(), values[6:], strict=True):
        require(grad.shape == p.shape and grad.dtype == p.dtype, "wrong gradient")
        p.grad = grad
    norm = torch.nn.utils.clip_grad_norm_(
        body.parameters(), 1.0, error_if_nonfinite=True
    )
    require(norm.item() > 1, "generated update needs active clipping")
    opt.step()
    opt.zero_grad(set_to_none=True)
    return norm


def _state(body, opt):
    return body.state_dict(), opt.state_dict()


def _fresh(body, trial, a, b):
    # Keep A live across B. Checking it only before B would miss a reused output.
    left, right = trial(a), trial(b)
    require(
        not torch.equal(left[0], right[0])
        and all(x.data_ptr() != y.data_ptr() for x, y in zip(left, right, strict=True)),
        "stale or aliased result",
    )
    exact(left, vjp(body, a), "retained A")
    exact(right, vjp(body, b), "B")
    other = b._replace(upstream=-b.upstream)
    changed = trial(other)
    exact(changed, vjp(body, other), "changed cotangent")
    require(
        torch.equal(right[0], changed[0]) and not torch.equal(right[2], changed[2]),
        "cotangent leaked into forward or was ignored",
    )
    exact(left, trial(a), "A after B")


def verify(body, trial, cases):
    """Two updates from matched weights and one repeated second update in place."""
    a, b = cases
    before = rng(a.x.device)
    _fresh(body, trial, a, b)
    control = deepcopy(body)
    opt = optimizer(body, a.x.is_cuda)
    baseline = optimizer(control, a.x.is_cuda)
    norms = []
    for step, cut in enumerate(cases, 1):
        actual, reference = trial(cut), vjp(control, cut)
        exact(actual, reference, "output, mass and complete VJP")
        previous = body.final.weight.detach().clone()
        x = _apply(body, opt, actual)
        y = _apply(control, baseline, reference)
        require(
            not torch.equal(previous, body.final.weight)
            and len(opt.state) == len(list(body.parameters())),
            "missing optimizer transition",
        )
        exact(x, y, "preclip norm")
        exact(_state(body, opt), _state(control, baseline), "weights and AdamW")
        norms.append(float(x.item()))
        if step == 1:
            checkpoint = deepcopy(_state(body, opt))
        del actual, reference
    # In-place restore is essential. Replacing parameters invalidates captured addresses.
    body.load_state_dict(checkpoint[0], strict=True)
    opt.load_state_dict(checkpoint[1])
    replayed = trial(b)
    exact(replayed, vjp(body, b), "restored B")
    repeated = _apply(body, opt, replayed)
    exact(repeated, y, "restored norm")
    exact(_state(body, opt), _state(control, baseline), "restored weights and AdamW")
    exact(before, rng(a.x.device), "RNG changed")
    return dict(exact=True, preclip_norms=norms, updates=2, restored_second=True)
