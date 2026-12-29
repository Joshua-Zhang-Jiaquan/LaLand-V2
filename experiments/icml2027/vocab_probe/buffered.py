"""Experimental, first-order CE for FP32-normalized BF16 vocabulary logits.

The original function remains the default. The candidate retains the unmodified
BF16 matrix and reconstructs native FP32 log probabilities during backward.
"""

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from architecture import vocabulary

MODES = ("native", "anchor", "fused_anchor")


def row_summary(logits, logprob):
    maximum, index = logits.max(-1)
    # BF16 inputs have exact FP32 representations. A maximum logit's
    # normalized score is the additive term after native max subtraction.
    anchor = logprob.gather(1, index[:, None]).flatten()
    return maximum.float(), anchor


def reconstructed(scores, maximum, anchor):
    return scores.float().sub_(maximum[:, None]).add_(anchor[:, None])


class _Buffered(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, tile, mode):
        ctx.tile = tile
        ctx.mode = mode
        if mode == "native":
            ctx.save_for_backward(logits, targets)
            return F.cross_entropy(logits.float(), targets, reduction="none")
        logprob = F.log_softmax(logits.float(), dim=-1)
        ctx.save_for_backward(logits, targets, *row_summary(logits, logprob))
        return F.nll_loss(logprob, targets, reduction="none")

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        logits, y, *summary = ctx.saved_tensors
        n, v = logits.shape
        rows = min(n, ctx.tile)
        out = torch.empty_like(logits)
        if not n:
            return out, None, None, None
        with torch.autocast(logits.device.type, enabled=False):
            # Only one entry of each row is nonzero. Restore that entry to
            # positive zero before applying the next tile's signed derivative.
            scratch = torch.zeros((rows, v), dtype=torch.float32, device=logits.device)
            where = y[:, None]
            target = where.masked_fill(where == -100, 0)
            values = (-upstream.float()[:, None]).masked_fill(where == -100, 0.0)
            for start in range(0, n, rows):
                stop = min(n, start + rows)
                used = stop - start
                grad = scratch[:used]
                if start:
                    grad.scatter_(1, target[start - rows : stop - rows], 0.0)
                grad.scatter_(1, target[start:stop], values[start:stop])
                if ctx.mode == "native":
                    logprob = F.log_softmax(logits[start:stop].float(), dim=-1)
                else:
                    recover = reconstructed
                    if ctx.mode == "fused_anchor":
                        from .anchored import reconstruct

                        recover = reconstruct
                    logprob = recover(logits[start:stop], *(x[start:stop] for x in summary))
                # Keep the original ATen derivative. Replacing this with
                # exp(logprob) * dy - one_hot(y) * dy changes some BF16 bits.
                dx = torch.ops.aten._log_softmax_backward_data.default(
                    grad, logprob, -1, torch.float32
                )
                out[start:stop].copy_(dx)
                del dx, logprob
        return out, None, None, None


def buffered_ce(logits, targets, tile=128, mode="native"):
    """One loss per row. Accept arbitrary upstream coefficients and first derivatives."""
    if (
        logits.dtype != torch.bfloat16
        or logits.ndim != 2
        or not logits.is_contiguous()
        or logits.size(1) < 1
        or targets.dtype != torch.long
        or targets.shape != (len(logits),)
        or targets.device != logits.device
        or type(tile) is not int
        or not 1 <= tile <= 1024
        or mode not in MODES
    ):
        raise ValueError(
            "expected dense BF16 scores, aligned int64 labels and positive tile <=1024"
        )
    return _Buffered.apply(logits, targets, tile, mode)


def retained(model, hidden, y, cache, tile, mode):
    """Preserve the two production projections and one FP32 gradient cast per chunk."""
    table = (
        model.table.weight[: model.cfg.text_vocab] if cache is None else vocabulary.view(cache)
    )
    reduced = F.linear(hidden, model.projection.weight.T)
    logits = F.linear(reduced, table)
    return buffered_ce(logits, y, tile, mode)


def chunks(model, hidden, y, *, chunk=1024, retained_chunks, mode="original", tile=128):
    """Synthetic head experiment with a fixed retention count outside checkpoint replay.

    Materialize the same order and the same CE split in both variants. Only
    directly retained chunks may use the new derivative. The other chunks
    always use the unchanged model's original full-projection replay.
    """
    if not (
        mode in ("original", *MODES)
        and type(retained_chunks) is int
        and retained_chunks >= 0
        and type(chunk) is int
        and chunk > 0
        and hidden.ndim == 2
        and hidden.size(1) == model.cfg.d_model
        and y.shape == (len(hidden),)
        and y.dtype == torch.long
        and y.device == hidden.device
        and torch.is_autocast_enabled(hidden.device.type)
        and torch.get_autocast_dtype(hidden.device.type) == torch.bfloat16
        and model.table.weight.dtype == model.projection.weight.dtype == torch.float32
    ):
        raise ValueError("expected BF16 autocast, FP32 masters and aligned selected targets")
    cache = (
        vocabulary.cache(model.table.weight[: model.cfg.text_vocab])
        if len(hidden) > chunk
        else None
    )
    costs = []
    for i, (f, t) in enumerate(zip(hidden.split(chunk), y.split(chunk), strict=True)):
        if i >= retained_chunks:
            ce = checkpoint(model._ce, f, t, cache, use_reentrant=False, preserve_rng_state=False)
        elif mode != "original":
            ce = retained(model, f, t, cache, tile, mode)
        else:
            ce = model._ce(f, t, cache)
        costs.append(ce)
    return torch.cat(costs)
