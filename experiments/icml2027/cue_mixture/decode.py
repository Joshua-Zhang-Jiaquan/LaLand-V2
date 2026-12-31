"""Independent generation for each alignment or mixture on a common prepared prefix."""

import torch
from torch.nn import functional as F

from data import check
from . import heads

MODES = ("actual", "intermediate", "posterior", "fixed")


@torch.inference_mode()
def generate(m, prepared, modes=MODES):
    """Return predictions only. No gold tokens, support coordinates or tasks enter."""
    check(
        not m.training and bool(modes) and set(modes) <= set(MODES),
        "unrecognized readout",
    )
    address = prepared[2][5]
    check(address.ids.shape == (1, 1, 32), "one prefix required")
    # Histories that remain identical share one decoder pass and one vocabulary
    # projection. No earlier atom of a different history influences the result.
    initial = torch.zeros(1, device=m.bos.device, dtype=torch.float32)
    paths = {name: ((), initial, ()) for name in modes}
    for slot in range(4):
        groups = {}
        for name, (history, odds, prob) in paths.items():
            groups.setdefault(history, []).append((name, odds, prob))
        for history, entries in groups.items():
            y = address.ids.new_full((1, 1, 32), m.cfg.mask_id)
            y[0, 0, :slot] = y.new_tensor(history)
            h, _, mass = m.denoise(y, y.new_ones((1, 1)), *prepared)
            check(torch.isfinite(mass).all(), "nonfinite mass")
            active, left, right = heads.channels(m, h, address, y)
            raw = F.log_softmax(m.logits(h[:, 0, slot]), dim=-1)
            a, b = heads.at(left, slot), heads.at(right, slot)
            for name, odds, confidence in entries:
                if name == "actual":
                    now = a
                elif name == "intermediate":
                    now = b
                else:
                    now = heads.mix(a, b, odds, active[:, 0], fixed=name == "fixed")
                token, logp = heads.choose(raw, address, now)
                check(
                    torch.isfinite(logp).all() and int(token) < m.cfg.text_vocab,
                    "invalid emission",
                )
                evidence = heads.observe(raw, address, token, a, b)
                # Update for the next position only. Each path follows its own token.
                updated = odds + (evidence[:, 1] - evidence[:, 0])
                confidence = confidence + (min(1.0, float(logp.exp())),)
                paths[name] = (history + (int(token),), updated, confidence)
    if {"posterior", "fixed"} <= set(paths):
        u, v = paths["posterior"], paths["fixed"]
        check(
            u[0][0] == v[0][0] and u[-1][0] == v[-1][0],
            "future-conditioned first emission",
        )
    return {
        name: dict(ids=list(history), confidence=p[0], probabilities=list(p))
        for name, (history, _, p) in paths.items()
    }


def observe(m, prepared, labels):
    """Teacher-force all 32 target slots together, with a single vocabulary projection."""
    rot, plan, bank = prepared
    h, _, mass = m.denoise(labels, labels.new_ones(labels.shape[:2]), rot, plan, bank)
    check(torch.isfinite(mass).all(), "nonfinite mass")
    flat = h.flatten(0, 2)
    targets = labels.flatten()
    # Same 64-position tiles as the 16K control. Training may supply the
    # existing projected CE vector directly to heads.teacher instead.
    ce = torch.cat(
        [
            F.cross_entropy(m.logits(hi), yi, reduction="none")
            for hi, yi in zip(flat.split(64), targets.split(64), strict=True)
        ]
    ).view_as(labels)
    return heads.teacher(m, h, bank[5], labels, ce)
