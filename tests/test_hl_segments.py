"""Numerical identities on synthetic inputs. No optimizer or parameter updates."""

import pytest
import torch

from laland.hl_config import recipe
from laland.hl_model import Low, Pair
from laland.hl_objective import Objective, chunk_ce, group_batch, stream_ce, targets, velocity_loss
from laland.hl_segments import segment_gradients


def connected_loss(pair, args, clean, segment):
    """One unbroken graph across the same scan boundaries, without replay or detaches."""
    ids, valid, *context = args
    state = pair.initial(len(ids), *context)
    loss = 0
    for start in range(0, ids.size(1), segment):
        end = start + segment
        h, following, ctx, _ = pair.hidden(ids[:, start:end], state)
        labels = slice(start, end + 1)
        mask = valid[:, labels]
        loss = loss + chunk_ce(h, pair.low.text_weight, ids[:, labels], mask).sum()
        if clean is not None:
            loss = loss + 0.1 * velocity_loss(pair, ctx, state, clean[:, labels], mask)
        state = following
    return loss


@pytest.mark.parametrize("variant", ["low", "slow", "iterative", "diffusion"])
def test_reverse_replay_matches_full_derivatives(variant):
    torch.manual_seed(123)
    c = recipe("tiny", stride=4, page=3, capacity=2, topk=2)
    pair = Pair(c, variant, history=True).eval()
    model = Objective(pair).eval()
    ids = torch.randint(101, (2, 41))
    valid = torch.rand(ids.shape) > 0.3
    valid[:, 0] = False
    valid[:, 8::8] = True
    valid[:, 17:24] = False
    args = (ids, valid, ["doc1", "doc2"], [0, 144], 57, 3)
    clean = torch.randn(2, 41, c["plan"]) if variant == "diffusion" else None
    factor = 0.037
    ref = model(*args, clean)
    params = [p for p in model.parameters() if p.requires_grad]
    expected = torch.autograd.grad(
        (ref[0].sum() + 0.1 * ref[1]) * factor, params, allow_unused=True
    )
    connected = torch.autograd.grad(
        connected_loss(pair, args, clean, 8) * factor, params, allow_unused=True
    )
    seen = []
    hook = pair.low.early[0].register_forward_pre_hook(lambda _, x: seen.append(x[0].size(1)))
    actual = segment_gradients(model, args, clean, factor, c["stride"], segment=8, group=2)
    hook.remove()
    assert max(seen) == 8
    for a, b in zip(actual, ref, strict=True):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
    for p, grad, direct in zip(params, expected, connected, strict=True):
        # Isolate replay error from the FP32 reduction order of a different scan.
        torch.testing.assert_close(p.grad, direct, atol=1e-6, rtol=1e-6)
        # Same cross-kernel tolerances as test_cached_gradients.
        torch.testing.assert_close(p.grad, grad, atol=8e-5, rtol=2e-5)
    state = pair.initial(2, *args[2:])
    loss, last = stream_ce(pair, ids, valid, state, segment=8)
    torch.testing.assert_close(loss, ref[0])
    with torch.no_grad():
        torch.testing.assert_close(last, pair.hidden(ids, state)[0][:, -1], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("length,segment", [(35, 8), (8193, 4096)])
@torch.no_grad()
def test_teacher_projection(length, segment):
    torch.manual_seed(3)
    c = recipe("tiny")
    teacher = Low(c).eval()
    ids = torch.randint(101, (2, length))
    # Calibration returns orthonormal eigenvectors. A dense Gaussian map instead
    # amplifies differences in the FP32 accumulation order across CPU kernels.
    pca = dict(
        mean=torch.rand(32), basis=torch.linalg.qr(torch.randn(32, 8)).Q, scale=torch.rand(8) + 1
    )
    expected = ((teacher(ids) - pca["mean"]) @ pca["basis"]) / pca["scale"]
    torch.testing.assert_close(
        targets(teacher, pca, ids, segment=segment), expected, atol=2e-5, rtol=2e-5
    )


def test_packed_short_documents():
    pieces = [dict(ids=range(57)) for _ in range(170)] + [dict(ids=range(5000))] * 2
    groups = group_batch(pieces, bounded=True)
    assert sum(map(len, groups.values())) == len(pieces)
    assert all(
        len(g) == 1 or len(g) * max(len(p["ids"]) for p in g) <= 4096 for g in groups.values()
    )
