"""Score every clamped prefix without re-running routing or mixing target positions."""

import torch
from data import check
from architecture.network import Model
from evaluation import development as native


def expand(x, n):
    return x if n == 1 else x.repeat(n, *([1] * (x.ndim - 1)))


def tile(m, x, rot, plan, bank, start, width):
    """Each replica reads exactly k observed slots from its current 32-slot block."""
    b, s, t = x.shape
    check(1 <= start <= 31 and 1 <= width <= 32 - start and t == 32, "invalid tile")
    slots = torch.arange(start, start + width, device=x.device, dtype=torch.long)
    keep = torch.arange(32, device=x.device)[None, :] < slots[:, None]
    clamped = torch.where(keep[:, None, None, :], x[None], m.cfg.mask_id)
    times = (4 - slots // 8)[:, None, None].expand(-1, b, s).reshape(width * b, s)
    hidden, _, _ = m.denoise(
        clamped.flatten(0, 1),
        times,
        rot,
        expand(plan, width),
        tuple(expand(v, width) for v in bank[:5]),
    )
    # Read only the first hidden target of each replica. Copies come from the
    # original prefix and are scored after packing by their original slot index.
    chosen = hidden.reshape(width, b, s, t, -1)[
        torch.arange(width, device=x.device), :, :, slots, :
    ]
    return chosen.permute(1, 2, 0, 3)


def prefix(m, seq, suffix):
    check(
        type(m) is Model and not m.training and not any(p.training for p in m.modules()),
        "requires frozen research model",
    )
    check(m.cfg.decoder == "diffusion", "masked block decoder required")
    check(seq.ndim == 2 and seq.dtype == torch.long and seq.device == m.bos.device, "invalid input")
    b, n = seq.shape
    check(
        b
        and type(suffix) is int
        and 32 <= suffix < n <= m.cfg.max_seq
        and suffix % 32 == n % 32 == 0,
        "bad length",
    )
    check(bool((seq >= 0).all()) and bool((seq < m.cfg.text_vocab).all()), "invalid tokens")
    offset = n - suffix
    state = m.commit(seq[:, :offset])
    x = seq[:, offset:].reshape(b, -1, 32)
    rot = m.rotation(x, offset)
    plan, bank, *_ = m.prepare(x, rot, False, False, state)
    check(
        len(bank) == (6 if m.cfg.copy_dim else 5)
        and all(v.shape[:2] == x.shape[:2] for v in (plan, *bank[:5])),
        "incompatible read bank",
    )
    return x, rot, plan, bank


def features(m, x, rot, plan, bank, width):
    check(type(width) is int and 1 <= width <= 31, "invalid reveal width")
    h0, _, mass = m.denoise(
        torch.full_like(x, m.cfg.mask_id), x.new_full(x.shape[:2], 4), rot, plan, bank
    )
    gathered = torch.empty_like(h0)
    gathered[:, :, :1] = h0[:, :, :1]
    for start in range(1, 32, width):
        count = min(width, 32 - start)
        gathered[:, :, start : start + count] = tile(m, x, rot, plan, bank, start, count)
    return h0, gathered, mass


@torch.no_grad()
def losses(m, seq, suffix=native.SUFFIX, *, width=8, head_off=False):
    """Private token metrics for parity checks. No access to any panel loader."""
    check(not head_off or getattr(m.cfg, "copy_dim", 0), "requires copy head")
    x, rot, plan, bank = prefix(m, seq, suffix)
    h0, gathered, mass = features(m, x, rot, plan, bank, width)
    out = {}
    for active in (True, False) if head_off else (True,):
        masked, _ = native._block_scores(m, h0, x, bank, copy=active)
        ce, correct = native._block_scores(m, gathered, x, bank, copy=active)
        out[active] = (masked, ce, correct)
    return out, mass


@torch.no_grad()
def score_suffix(m, seq, suffix=native.SUFFIX, *, width=8, head_off=False):
    """Same aggregate fields as the serial masked research scorer."""
    scored, mass = losses(m, seq, suffix, width=width, head_off=head_off)
    fields = dict(background=mass.mean().expand(len(seq)))
    for enabled, (masked, ce, correct) in scored.items():
        prefix_name = "" if enabled else "head_off_"
        metrics = dict(
            nll=ce.mean((1, 2)),
            first=ce[:, :, 0].mean(1),
            accuracy=correct.float().mean((1, 2)),
            first_accuracy=correct[:, :, 0].float().mean(1),
            masked=masked.mean((1, 2)),
        )
        fields.update({prefix_name + k: v for k, v in metrics.items()})
    data = torch.stack(list(fields.values()), 1)
    check(bool(torch.isfinite(data).all()), "nonfinite language metrics")
    return [dict(zip(fields, row, strict=True)) for row in data.tolist()]
