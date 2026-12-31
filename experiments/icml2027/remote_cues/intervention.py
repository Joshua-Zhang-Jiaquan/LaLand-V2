"""Hold all 16K input tokens fixed while substituting the address selected at 4K."""

import torch
from torch.nn import functional as F

from data import check


def buckets(x, selected, short, suffix):
    """Classify each block from the two committed pages and the visible cue."""
    batch, length = x.shape
    blocks = suffix // 32
    check(
        short % 32 == length % 32 == suffix % 32 == 0
        and length > short >= suffix + 64
        and suffix > 0
        and selected.shape == (batch, blocks, 2)
        and selected.dtype == torch.long,
        "unaligned intervention",
    )
    starts = torch.arange(length - suffix, length, 32, device=x.device)
    check(
        ((selected >= 0) & (selected < starts[None, :, None] // 16 - 1)).all()
        and (selected[:, :, 0] != selected[:, :, 1]).all(),
        "unavailable history",
    )
    far = selected < (length - short) // 16
    pages = x.unflatten(1, (-1, 16))
    contexts = pages[torch.arange(batch, device=x.device)[:, None, None], selected]
    visible = x[:, starts[:, None] - torch.arange(4, 0, -1, device=x.device)]
    # Start a four-token run in slots 0 to 11. Do not inspect its continuation.
    present = (
        (contexts[..., :-1].unfold(-1, 4, 1) == visible[:, :, None, None, :])
        .all(-1)
        .any(-1)
    )
    cue = (present & far).any(-1)
    return torch.where(cue, 1, far.any(-1).long() * 2)


def prepare(m, x, suffix, *, prefix=None, force=None):
    if prefix is None:
        prefix = m.commit(x[:, :-suffix])
    clean = x[:, -suffix:].reshape(len(x), -1, 32)
    angles = m.rotation(clean, x.size(1) - suffix)
    diagnostics = {} if force is None else {"force": force}
    plan, bank, pages, _, _ = m.prepare(
        clean, angles, False, False, prefix, diagnostics=diagnostics
    )
    check(
        len(bank) == 6 and (force is None or torch.equal(force, pages)),
        "unexpected address",
    )
    h, _, mass = m.denoise(clean, clean.new_ones(clean.shape[:2]), angles, plan, bank)
    check(torch.isfinite(mass).all(), "nonfinite mass")
    return prefix, pages, bank, h


def losses(m, h, bank, labels, keep):
    """One vocabulary projection supplies both readout variants."""
    check(
        keep.shape == labels.shape[:2] and keep.dtype == torch.bool,
        "expected block mask",
    )
    selected = keep[..., None].expand_as(labels)
    indices = torch.arange(labels.numel(), device=h.device).view_as(labels)
    live, disabled = [], []
    for start in range(0, labels.numel(), 64):
        take = (indices >= start) & (indices < start + 64) & selected
        if not take.any():
            continue
        raw = m.logits(h[take])
        combined = m.copy_head.combine(raw, h, bank[5], take)
        truth = labels[take]
        live.append(F.cross_entropy(combined, truth, reduction="none"))
        disabled.append(F.cross_entropy(raw, truth, reduction="none"))
    result = torch.stack([torch.cat(values) for values in (live, disabled)], -1)
    check(torch.isfinite(result).all() and (result >= 0).all(), "invalid probabilities")
    return result.view(-1, 32, 2)


@torch.inference_mode()
def score(m, x, short=4096, suffix=256):
    check(
        not m.training
        and m.cfg.decoder == "ar"
        and m.cfg.location == "local"
        and m.cfg.correction == "surviving"
        and m.cfg.retrieval == "lexical"
        and m.cfg.alignment,
        "wrong reader",
    )
    check(
        x.ndim == 2
        and x.dtype == torch.long
        and x.device == m.bos.device
        and len(x) > 0
        and x.size(1) <= m.cfg.max_seq
        and ((x >= 0) & (x < m.cfg.text_vocab)).all()
        and x.size(1) % 32 == short % 32 == suffix % 32 == 0
        and x.size(1) > short >= suffix + 64
        and suffix > 0,
        "bad context or suffix",
    )
    labels = x[:, -suffix:].reshape(len(x), -1, 32)
    all_blocks = torch.ones_like(labels[..., 0], dtype=torch.bool)
    _, near, bank, h = prepare(m, x[:, -short:], suffix)
    check((near >= 0).all(), "incomplete short selection")
    trimmed = losses(m, h, bank, labels, all_blocks).view(*all_blocks.shape, 32, 2)
    translated = near + (x.size(1) - short) // 16
    prefix, actual, bank, h = prepare(m, x, suffix)
    groups = buckets(x, actual, short, suffix)
    long = losses(m, h, bank, labels, all_blocks).view_as(trimmed)
    changed = (translated != actual).any(-1)
    counter = long.clone()
    if changed.any():
        _, fixed, forced, alternate = prepare(
            m, x, suffix, prefix=prefix, force=translated
        )
        check(
            torch.equal(alternate[~changed], h[~changed]),
            "different hidden state for unchanged address",
        )
        for v, w in zip(bank[:5], forced[:5], strict=True):
            check(
                torch.equal(v[~changed], w[~changed]),
                "changed bank at unmodified block",
            )
        for v, w in zip(bank[5], forced[5], strict=True):
            check(
                torch.equal(v[~changed], w[~changed]),
                "changed pointer at unmodified block",
            )
        # Keep the projection tile dimensions identical across alternatives.
        counter = losses(m, alternate, forced, labels, all_blocks).view_as(long)
        check(
            torch.equal(counter[~changed], long[~changed]),
            "changed scores for an untouched address",
        )
    # Conditions S, L and C. Positions then readout modes, live and pointer-off.
    return groups, changed, torch.stack((trimmed, long, counter), dim=2)
