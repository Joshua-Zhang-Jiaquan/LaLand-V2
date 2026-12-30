"""Separate errors from reducing neural logits and applying the sparse mixture."""

import torch
from torch.nn import functional as F

from data import check
from evaluation.development import slot_logits
from guarded_neural import scoring as old

ARMS = old.ARMS
NATIVE_GUARD = 5e-5
ROUNDING = 1e-10


def comparison(native, wide, dense):
    """Measure the failed original test even when each wider calculation agrees."""
    check(
        all(
            x.dtype == torch.double and tuple(x.shape) == (2, 8, 4, 4) and torch.isfinite(x).all()
            for x in (native, wide, dense)
        ),
        "invalid comparison grid",
    )
    err = (native - dense).abs()
    precise = (wide - dense).abs()
    allowance = err[..., 0:1]
    residual = (err - allowance).clamp_min(0)
    check((precise <= ROUNDING).all(), "FP64 dense replay changed")
    check((residual <= ROUNDING).all(), "loss changed more than the base normalization")
    return [
        dict(
            native_vs_dense=diff.amax((0, 1)).tolist(),
            wide_vs_dense=high.amax((0, 1)).tolist(),
            excess=float(excess.max()),
            failed_blocks=int((diff > NATIVE_GUARD).any(-1).any(-1).sum()),
            failed_slots=(diff > NATIVE_GUARD).sum((0, 1)).tolist(),
        )
        for diff, high, excess in zip(err, precise, residual, strict=True)
    ]


def score(ready, arms, gold):
    check(
        gold.shape == (2, 8, 32)
        and gold.dtype == torch.long
        and gold.device.type == "cpu"
        and tuple(arms) == ARMS[1:]
        and all(torch.equal(item.ids, ready.mass.ids) for item in arms.values())
        and ((gold >= 0) & (gold < ready.model.cfg.text_vocab)).all(),
        "unaligned frequency cell",
    )
    y = gold[:, :, :4].flatten(0, 1)
    native, wide, dense, top = [], [], [], []
    for k in range(4):
        clean = gold.clone()
        clean[:, :, k:] = ready.model.cfg.mask_id
        h, _, _ = ready.model.denoise(clean, clean.new_full((2, 8), 4), *ready.prepared)
        logits = slot_logits(ready.model, h, ready.prepared[2], k).flatten(0, 1)
        check(logits.dtype == torch.float32, "unexpected deployed logits")
        native.append(F.cross_entropy(logits, y[:, k], reduction="none").double())
        with torch.autocast("cpu", enabled=False):
            wide.append(F.cross_entropy(logits.double(), y[:, k], reduction="none"))
            weights = {name: w.value[:, k] for name, w in arms.items()}
            loss, winners = old.distributions(logits, ready.mass.ids, weights, y[:, k])
        dense.append(loss)
        top.append(winners)
        del h, logits

    def sparse(scores):
        base = torch.stack(scores, -1)
        return torch.stack(
            [base] + [base + arm.nll_delta(y, base) for arm in arms.values()], -1
        ).view(2, 8, 4, 4)

    a, b = sparse(native), sparse(wide)
    report = comparison(a, b, torch.stack(dense, 1).view(2, 8, 4, 4))
    return torch.stack([a, b], 1), torch.stack(top, 1).view(2, 8, 4, 4), report


def summarize(loss, choices, y, ref, error):
    """Use sealed totals only to check the native arm. Retain separate numerical diagnostics."""
    native, wide = loss.unbind(0)
    item = old.summarize(native, choices, y, ref, max(error["native_vs_dense"]))
    check(item.pop("max_dense_error") == max(error["native_vs_dense"]), "incorrect native error")
    item.update(wide_active=wide.sum((0, 1)).tolist(), precision=error)
    return item
