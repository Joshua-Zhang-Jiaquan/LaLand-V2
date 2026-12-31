"""Isolate the arithmetic of the copy head without fitting or changing any model."""

from math import isfinite

import torch

from copy_state import check
from copy_state.extract import gather

THRESHOLD = 0.0002


def chosen(scores, y):
    return scores.gather(-1, y.unsqueeze(-1)).squeeze(-1)


def chunked(scores):
    """Compare a fixed two-level FP32 reduction against the installed operation."""
    check(scores.ndim == 2 and scores.dtype == torch.float32, "FP32 matrix required")
    parts = torch.stack([piece.logsumexp(-1) for piece in scores.split(1024, -1)], -1)
    return parts.logsumexp(-1)


def stages(logits, combined, labels):
    check(
        logits.shape == combined.shape
        and logits.ndim == 2
        and labels.shape == (len(logits),)
        and labels.dtype == torch.long
        and combined.dtype == torch.float32,
        "invalid diagnostic tile",
    )
    before = logits.double().log_softmax(-1)
    v64 = chosen(before, labels)
    del before
    v32 = chosen(logits.float().log_softmax(-1), labels)
    raw = -chosen(combined, labels)
    lse64 = combined.double().logsumexp(-1)
    lse32 = combined.logsumexp(-1)
    reduced = chunked(combined)
    final = -chosen(combined.log_softmax(-1), labels)
    return dict(
        v64=v64,
        v32=v32,
        raw=raw.double(),
        renorm64=raw.double() + lse64,
        native=final.double(),
        lse=(raw + lse32).double(),
        chunked=(raw + reduced).double(),
    )


def decomposition(head, hidden, read, truth, columns):
    required = {"v64", "v32", "raw", "renorm64", "native", "lse", "chunked"}
    check(
        set(columns) == required
        and all(v.shape == truth.shape for v in columns.values()),
        "columns",
    )
    terms = head.terms(hidden, read)
    ref = gather(terms, read, truth, columns["v64"]).cost
    fp = gather(terms, read, truth, columns["v32"]).cost
    loss = head.loss(hidden, read, truth, -columns["v32"]).double()
    raw = columns["raw"]
    normalized = columns["renorm64"]
    current = columns["native"]
    increments = dict(
        vocabulary=fp - ref,
        assemble=raw - fp,
        exact_renormalization=normalized - raw,
        last_log_softmax=current - normalized,
    )
    check(
        torch.allclose(sum(increments.values()), current - ref, rtol=0, atol=1e-12),
        "inconsistent sum",
    )
    return dict(
        **increments,
        deployed=current - ref,
        target_only=loss - ref,
        explicit=columns["lse"] - ref,
        chunked=columns["chunked"] - ref,
        assembled=raw - ref,
        double_reduction=normalized - ref,
    )


def report(errors):
    index = errors["deployed"].abs().reshape(-1).argmax().item()

    def summarize(x):
        values = x.flatten().double()
        check(
            bool(values.isfinite().all())
            and values.shape == errors["deployed"].flatten().shape,
            "invalid measurements",
        )
        return dict(
            maximum=float(values.abs().max()),
            mean_absolute=float(values.abs().mean()),
            exceeding=int((values.abs() > THRESHOLD).sum()),
            signed_at_peak=float(values[index]),
        )

    result = {k: summarize(v) for k, v in errors.items()}
    check(isfinite(result["deployed"]["maximum"]), "invalid discrepancy")
    return result
