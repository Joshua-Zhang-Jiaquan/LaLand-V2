"""Score only paired causal interventions at a common history width."""

import numpy as np

from donor_65.aggregate import sign_sensitivity, split
from donor_65.members import LANGUAGES, require
from window_gain import fractions, summary


def reconstruction(scores, masks):
    """Preserve one probability vector for the entire 32-token block."""
    require(
        scores.shape[-2:] == (13, 256)
        and masks.shape == (*scores.shape[:-2], 2, 8)
        and masks.dtype == np.bool_
        and np.isfinite(scores).all()
        and (scores >= 0).all(),
        "misaligned predictions",
    )
    native = np.stack([scores[..., i : i + 2, :] for i in (3, 8)], -3)
    local = np.stack([scores[..., i : i + 2, :] for i in (5, 10)], -3)
    return np.where(np.repeat(masks, 32, -1)[..., None, :], local, native)


def effects(scores, masks):
    original = split(scores)
    gated = reconstruction(scores, masks)
    result = {}
    for channel, name in enumerate(("live", "off")):

        def take(first):
            return scores[:, first + channel]

        short = take(0)
        native, local = take(3), take(5)
        swapped, swapped_local = take(8), take(10)
        c, d = gated[:, :, channel].transpose(1, 0, 2)
        change = (d - c) - (swapped - native)
        require(
            np.allclose(change, (native - c) - (swapped - d), rtol=0, atol=1e-12),
            "interaction drift",
        )
        result[name] = dict(
            cued_nll=c,
            native_nll=native,
            short_nll=short,
            repair=native - c,
            short_minus_cued=short - c,
            local_minus_cued=local - c,
            donated_repair=swapped - d,
            donated_local_minus_cued=swapped_local - d,
            cued_identity=d - c,
            native_identity=swapped - native,
            identity_change=change,
        )
    require(
        np.allclose(
            original["identity_gain"],
            result["live"]["native_identity"],
            rtol=0,
            atol=1e-12,
        ),
        "sign mismatch",
    )
    return result


def aggregate(scores, decisions):
    # Pair member, history (original/donated), block, and redirect/suffix/extension.
    require(
        scores.shape == (40, 13, 256)
        and scores.dtype == np.float64
        and decisions.shape == (40, 2, 8, 3)
        and decisions.dtype == np.bool_,
        "wrong paired set",
    )
    redirect, suffix, extended = decisions.transpose(3, 0, 1, 2)
    require(not (redirect & (suffix | extended)).any(), "redirected a supported cue")
    groups = {}
    for i, name in enumerate(("original", "donated")):
        s, e, r = suffix[:, i], extended[:, i], redirect[:, i]
        groups[name] = dict(
            redirects=int(r.sum()),
            suffix_only=int((s & ~e).sum()),
            extension_only=int((e & ~s).sum()),
            both=int((e & s).sum()),
            local=int((~(s | e | r)).sum()),
        )
        require(sum(groups[name].values()) == 320, "incorrect bucket total")
    measures = effects(scores, redirect)
    rng = np.random.default_rng(42)
    weights = [fractions(10, rng) for _ in LANGUAGES]
    results = {}
    for mode, values in measures.items():
        data = {}
        for label, sl in (
            ("all", slice(None)),
            ("first", slice(1)),
            ("later", slice(1, None)),
        ):
            blocks = np.stack(list(values.values()), -1).reshape(2, 10, 2, 8, 32, -1)
            x = blocks[:, :, :, :, sl].mean((2, 3, 4))
            draws = sum(w @ part for w, part in zip(weights, x, strict=True)) / 2
            data[label] = {
                k: summary(x[:, :, i], draws[:, i], LANGUAGES)
                for i, k in enumerate(values)
            }
        results[mode] = data
    pair = measures["live"]["repair"].reshape(2, 10, 2, 256).mean((2, 3))
    return dict(
        rows=40,
        pairs=20,
        seed=42,
        bootstrap=10000,
        targets=10240,
        blocks=320,
        original_repair_sign=sign_sensitivity(pair),
        positive_pairs=int((pair > 0).sum()),
        negative_pairs=int((pair < 0).sum()),
        ties=int((pair == 0).sum()),
        decisions=groups,
        contrasts=results,
    )
