"""Extract only the three sufficient training statistics from the aligned AR head."""

from typing import NamedTuple

import numpy as np
import torch

from remote_cues.intervention import prepare

from . import Record, check


class Evidence(NamedTuple):
    logits: torch.Tensor
    posterior: torch.Tensor
    cost: torch.Tensor


def gather(terms, read, truth, log_v):
    """Pool duplicate-ID mass. The caller must supply the observed ID after predicting."""
    ids = read.ids.unsqueeze(-2)
    mask = (ids == truth[..., None]) & read.valid.unsqueeze(-2)
    check(
        truth.shape == log_v.shape == terms.log_keep.shape == terms.log_copy.shape
        and mask.shape == terms.pointer.shape
        and torch.isfinite(terms.log_keep).all()
        and torch.isfinite(terms.log_copy).all()
        and torch.isfinite(log_v).all()
        and (log_v <= 0.0).all(),
        "unregistered or empty support",
    )
    # Re-normalize the two factors in double precision. Never invert a rounded
    # sigmoid, and leave posterior odds exactly at -infinity for missing IDs.
    lp = terms.pointer.double()
    valid = read.valid.unsqueeze(-2)
    total = lp.masked_fill(~valid, -torch.inf).logsumexp(-1)
    check(
        torch.isfinite(total).all() and total.abs().max() < 1e-4,
        "pointer mass mismatch",
    )
    match = lp.masked_fill(~mask, -torch.inf).logsumexp(-1) - total
    u = terms.log_copy.double() - terms.log_keep.double()
    keep = -torch.logaddexp(u, torch.zeros_like(u))
    copy = -torch.logaddexp(-u, torch.zeros_like(u))
    a, b = copy + match, keep + log_v.double()
    loss = -torch.logaddexp(a, b)
    check(
        torch.isfinite(loss).all() and (loss >= -1e-12).all(),
        "invalid trained loss",
    )
    return Evidence(u, a - b, loss.clamp_min(0.0))


def adjusted(terms, shift):
    """Adjust only the trained copy probability. Empty support remains disabled."""
    check(
        terms.log_keep.shape == shift.shape == terms.log_copy.shape
        and torch.isfinite(shift).all(),
        "invalid correction",
    )
    prior = terms.log_copy.double() + shift.double()
    normalizer = torch.logaddexp(terms.log_keep.double(), prior)
    return terms._replace(
        log_copy=prior - normalizer,
        log_keep=terms.log_keep.double() - normalizer,
    )


@torch.inference_mode()
def extract(model, tokens, *, tile=32):
    """Compute teacher-forced, prefix-only likelihoods without storing raw predictions."""
    check(
        not model.training
        and model.cfg.decoder == "ar"
        and model.cfg.retrieval == "lexical"
        and model.cfg.correction == "surviving"
        and model.cfg.alignment
        and tokens.ndim == 2
        and tokens.shape[0] == 1
        and tokens.shape[1] in (4096, 16384)
        and tokens.device.type == "cpu"
        and tokens.dtype == torch.long
        and tile in (16, 32, 64)
        and ((0 <= tokens) & (tokens < model.cfg.text_vocab)).all(),
        "unexpected reader or input",
    )
    truth = tokens[:, -256:].reshape(1, 8, 32)
    _, pages, bank, hidden = prepare(model, tokens, 256)
    read = bank[5]
    check(
        (pages >= 0).all() and read.ids.shape == (1, 8, 32) and read.valid.all(),
        "insufficient history",
    )
    terms = model.copy_head.terms(hidden, read)
    log_v, baseline = [], []
    flat = torch.arange(truth.numel()).reshape(truth.shape)
    for start in range(0, truth.numel(), tile):
        take = (flat >= start) & (flat < start + tile)
        target = truth[take].unsqueeze(-1)
        logits = model.logits(hidden[take])
        log_v.append(logits.double().log_softmax(-1).gather(-1, target).squeeze(-1))
        combined = model.copy_head.combine(logits, hidden, read, take)
        baseline.append(
            -combined.float().log_softmax(-1).gather(-1, target).squeeze(-1)
        )
        del logits, combined
    e = gather(terms, read, truth, torch.cat(log_v).reshape_as(truth))
    error = (e.cost - torch.cat(baseline).reshape_as(truth)).abs()
    check(error.max() <= 0.0002, "deployed head differs from decomposition")
    stats = np.stack([t[0].cpu().numpy() for t in e], axis=0).astype("<f8", copy=False)
    Record(*stats)
    return stats, float(error.max())
