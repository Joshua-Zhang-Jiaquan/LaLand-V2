"""Case-free F2 intervention on 40 constructed development rows.

Each stratum has ten adjacent reciprocal pairs. English precedes Chinese.
The caller authenticates the checkpoint, row order, forced addresses and
decoder instrumentation. These arrays do not encode repetition classes.
All positive gains mean lower NLL for the corresponding intervention.
The intervals describe these sampled pairs at one checkpoint only.
"""

import numpy as np

from .check import verify


def _effects(loss):
    # [recipient, channel, block, slot]. Within each pair of channels the
    # native probability precedes the score with direct copying disabled.
    x = loss.astype(np.float64).reshape(40, 18, 8, 32)
    terms = {}
    for i, readout in enumerate(("live", "off")):
        s, o, d = (x[:, j + i] for j in (0, 4, 11))
        f, g = (x[:, j + i] for j in (8, 15))
        hs, ho, hd = x[:, 2 + i] - s, x[:, 6 + i] - o, x[:, 13 + i] - d
        view = dict(
            short=s,
            full=o,
            donated=d,
            length=s - o,
            identity=d - o,
            forced_identity=g - f,
            address_original=f - o,
            address_donated=g - d,
            feedback_short=hs,
            feedback_full=ho,
            feedback_donated=hd,
            feedback_length=ho - hs,
            feedback_identity=ho - hd,
        )
        terms.update({readout + "_" + k: v for k, v in view.items()})
    terms["zero"] = x[:, 17] - x[:, 10]
    terms["linear"] = terms["off_forced_identity"] - terms["zero"]
    for k in ("length", "identity"):
        terms["pointer_" + k] = terms["live_" + k] - terms["off_" + k]
    return terms


def _intervals(terms):
    rng = np.random.default_rng(42)
    counts = np.zeros((10000, 20))
    for start in (0, 10):
        indices = rng.integers(10, size=(10000, 10)) + start
        np.add.at(counts, (np.arange(10000)[:, None], indices), 1)
    cells = np.stack(list(terms.values()), axis=-1).reshape(20, 2, 8, 32, len(terms))
    result = {}
    for name, slots in (("all", slice(None)), ("first", slice(1)), ("later", slice(1, None))):
        pair = cells[:, :, :, slots, :].mean((1, 2, 3))
        lo, hi = np.quantile((counts @ pair) / 20, [0.025, 0.975], axis=0)
        result[name] = {
            k: dict(
                mean=float(pair[:, j].mean()),
                ci95=[float(lo[j]), float(hi[j])],
                by_domain=dict(en=float(pair[:10, j].mean()), zh=float(pair[10:, j].mean())),
            )
            for j, k in enumerate(terms)
        }
    return result


def _subset(terms, mask):
    return dict(
        blocks=int(mask.sum()),
        means={k: float(v[mask].mean()) for k, v in terms.items()} if mask.any() else None,
    )


def summarize(loss, flags):
    """Use FP32 (40,18,256) NLLs and boolean (40,7,8) flags from the matched reader.

    The first and later slots are defined separately in each 32-token block.
    Native evidence requires both strict lower limits. The independent linear
    test also requires identical disabled losses and captured decoder inputs.
    """
    if not (
        isinstance(loss, np.ndarray)
        and loss.shape == (40, 18, 256)
        and loss.dtype == np.float32
        and np.isfinite(loss).all()
        and (loss >= 0).all()
        and isinstance(flags, np.ndarray)
        and flags.shape == (40, 7, 8)
        and flags.dtype == np.bool_
    ):
        raise ValueError("invalid loss or flag arrays")
    for j in (0, 3):
        if ((flags[:, j] | flags[:, j + 1]) & ~flags[:, j + 2]).any():
            raise ValueError("remote or buffer hit cannot preserve the translated pair")
    terms = _effects(loss)
    effects = _intervals(terms)
    routes = {
        group: {
            name: _subset(terms, flags[:, j + i])
            for i, name in enumerate(("exchanged", "buffer", "different"))
        }
        for group, j in (("original", 0), ("donated", 3))
    }
    delta = loss[:, 17] - loss[:, 10]
    exact = not (delta.any() or flags[:, 6].any())
    zero = dict(
        exact=exact,
        max_abs=float(np.abs(delta).max()),
        targets_different=int(np.count_nonzero(delta)),
        blocks_with_changed_input=int(flags[:, 6].sum()),
    )
    native = all(effects["all"][k]["ci95"][0] > 0 for k in ("live_length", "live_identity"))
    result = dict(
        parents=40,
        pairs=20,
        targets=10240,
        cluster_counts=dict(en=10, zh=10),
        missing=["math", "qa"],
        singleton_strata=[],
        draws=10000,
        seed=42,
        effects=effects,
        routes=routes,
        zero_control=zero,
        native_both_positive=native,
        linear_interpretable=exact,
        linear_positive=exact and effects["all"]["linear"]["ci95"][0] > 0,
    )
    verify(loss, flags, result)
    return result
