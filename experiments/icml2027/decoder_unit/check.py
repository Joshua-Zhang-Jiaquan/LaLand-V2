"""Independent checkpointed derivatives, clipping and in-place optimizer restoration."""

from copy import deepcopy

import torch

from decoder_graph.body import Body
from decoder_graph.check import _apply, _state
from stream_cast.candidate import require
from stream_cast.replay import exact
from training.train import optimizer

from .unit import _buffer, eager, sample


def _bytes(items):
    return sum(t.numel() * t.element_size() for t in items)


def _changed(left, right):
    require(not torch.equal(left[0], right[0]) and not torch.equal(left[2], right[2]),
            "expected different hidden states and input derivatives")


def _ownership(graph, reference, a, b):
    left, right = graph(a, audit=True), graph(b, audit=True)
    _changed(left, right)
    previous = {t.untyped_storage().data_ptr() for t in left}
    require(all(t.untyped_storage().data_ptr() not in previous for t in right),
            "live A overlaps live B")
    exact(right, eager(reference, b), "B")
    changed = b._replace(upstream=_buffer(b.upstream).neg_())
    opposite = graph(changed, audit=True)
    exact(opposite, eager(reference, changed), "cotangent only")
    exact(right[:2], opposite[:2], "forward depends on gradient")
    require(not torch.equal(right[2], opposite[2]), "stale input derivative")
    # C was never used in a warmup, capture or timing window.
    unseen = b._replace(x=b.x.roll(3, dims=2))
    fresh = graph(unseen, audit=True)
    exact(fresh, eager(reference, unseen), "unseen input")
    _changed(fresh, right)
    exact(right, eager(reference, b), "retained B")
    exact(left, eager(reference, a), "retained A")
    require(all(t.dtype == torch.float32 for t in (*left[:4], *left[6:]))
            and all(t.dtype == torch.bfloat16 for t in left[4:6]),
            "wrong returned precision")
    return _bytes(left)


def verify_updates(body, graph, cuts, size):
    """Optimizer checks are deliberately outside all latency windows."""
    d = cuts[0].x.device
    control = Body(size).to(d)
    exact(body.state_dict(), control.state_dict(), "changed initial state")
    require(all(p.grad is None for p in body.parameters()), "unexpected accumulated gradient")
    output_bytes = _ownership(graph, control, *cuts)
    opt, baseline = [optimizer(m, d.type == "cuda") for m in (body, control)]
    norms = []
    for step, cut in enumerate(cuts, 1):
        actual = graph(cut, audit=True)
        reference = eager(control, cut)
        exact(actual, reference, "checkpoint and captured gradients")
        before = actual[:3]
        x = _apply(body, opt, actual)
        y = _apply(control, baseline, reference)
        exact(x, y, "preclip norm")
        exact(actual, reference, "clipped derivatives")
        exact(_state(body, opt), _state(control, baseline), "weights and moments")
        norms.append(float(x.item()))
        del actual, reference
        if step == 1:
            updated = graph(cut, audit=True)
            exact(updated, eager(control, cut), "same input after AdamW")
            _changed(before, updated)
            del updated
            restart = deepcopy(_state(body, opt))

    body.load_state_dict(restart[0], strict=True)
    opt.load_state_dict(restart[1])
    repeated = graph(cuts[1], audit=True)
    exact(repeated, eager(body, cuts[1]), "restored derivatives")
    exact(_apply(body, opt, repeated), y, "restored norm")
    exact(_state(body, opt), _state(control, baseline), "restored weights and moments")
    for i, cut in enumerate(cuts):
        exact(cut, sample(body, i), "input mutation")
    require(all(p.grad is None for p in body.parameters()), "gradient leak")
    return output_bytes, norms
