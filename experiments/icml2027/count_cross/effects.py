"""Paired state-decay and decoder-count effects on the same reciprocal histories."""

import numpy as np

from reader_transfer_131.effects import quant, summarize
from restart_audit import check

SHAPE = (36, 2, 2, 4, 2, 8, 32)
POLICIES = ("full", "half", "cross", "count")


def measure(raw):
    """Axes are pair, recipient, exchange, policy, pointer, block and slot."""
    check(
        type(raw) is np.ndarray and raw.shape == SHAPE and raw.dtype == np.float32
        and np.isfinite(raw).all() and raw.min() >= 0,
        "expected complete nonnegative FP32 losses",
    )
    scores = raw.astype(np.float64)
    result = {}
    for i, mode in enumerate(("live", "off")):
        # F and X use full state, C and H use half state. X and H reduce the count.
        fields = np.moveaxis(scores[:, :, :, :, i], 3, 0)
        f, h, x, c = fields
        count_full, count_half = f - x, c - h
        decay_full, decay_reduced = f - c, x - h
        interaction = count_half - count_full
        check(np.allclose(interaction, decay_reduced - decay_full, atol=1e-12, rtol=0),
              "inconsistent token interaction")
        identity = x[:, :, 1] - x[:, :, 0]
        identity_half = h[:, :, 1] - h[:, :, 0]
        effects = dict(
            count_full=count_full[:, :, 0], count_half=count_half[:, :, 0],
            decay_full=decay_full[:, :, 0], decay_reduced=decay_reduced[:, :, 0],
            interaction=interaction[:, :, 0], identity=identity,
            identity_half=identity_half, identity_gain=identity_half - identity,
        )
        for name, field in zip(POLICIES, fields, strict=True):
            effects[name] = field[:, :, 0]
            effects[name + "_exchanged"] = field[:, :, 1]
        for name, value in effects.items():
            result[mode, name] = quant(value.reshape(36, 2, 256))
    return result


def comparison(earlier, primary):
    """Use one shared stratified bootstrap of pairs for both steps and their change."""
    before, after = measure(earlier), measure(primary)
    result = dict(
        earlier=summarize(before),
        primary=summarize(after),
        change=summarize({k: after[k] - before[k] for k in before}),
    )

    def positive(name):
        return result["primary"]["all"]["live." + name]["ci95"][0] > 0

    result["criteria"] = dict(
        interaction=positive("interaction"),
        count_only=positive("count_full"),
        half_at_both=positive("decay_full") and positive("decay_reduced"),
    )
    return result
