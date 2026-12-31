"""Shared copy readout on 20 pairs, reporting uncertainty at the pair level."""

import numpy as np

from donor_65.aggregate import sign_sensitivity
from donor_65.members import require, LANGUAGES
from window_gain import fractions, summary
from ..probability import trajectory


def compare(readers):
    static = readers["static"]
    reset = readers["reset"]
    return dict(
        cue_gain=readers["cued"] - static,
        native_gain=readers["native"] - static,
        crop_gain=readers["crop"] - static,
        alternate_gain=readers["alternate"] - static,
        within_block=static - reset,
        across_blocks=reset - readers["posterior"],
        reset_vs_cue=readers["cued"] - reset,
        reset_vs_crop=readers["crop"] - reset,
        full_vs_cue=readers["cued"] - readers["posterior"],
        deployment_difference=readers["deployed"] - readers["cued"],
    )


def series(rows):
    require(
        rows.shape == (40, 2, 8, 8, 32)
        and rows.dtype == np.float64
        and np.isfinite(rows).all()
        and rows.min() >= -1e-10,
        "reciprocal scores",
    )
    require(np.array_equal(rows[:, 0, 6:], rows[:, 1, 6:]), "changed crop")
    records = [trajectory(x[0], x[1])[0] for x in rows.reshape(80, 8, 8, 32)]
    values = {
        k: np.stack([v[k] for v in records]).reshape(40, 2, 8, 32) for k in records[0]
    }
    values.update(deployed=rows[:, :, 2], native=rows[:, :, 4], crop=rows[:, :, 6])
    require(
        np.array_equal(values["static"][..., 0], values["reset"][..., 0]),
        "reset changed first prediction",
    )
    inputs = []
    for world in (0, 1):
        model = {k: v[:, world] for k, v in values.items()}
        inputs.append(dict(**model, **compare(model)))
    a, b = inputs
    penalty = {k: b[k] - a[k] for k in values}
    penalty["gain_change"] = b["cue_gain"] - a["cue_gain"]
    require(
        np.allclose(
            penalty["gain_change"],
            penalty["cued"] - penalty["static"],
            rtol=0,
            atol=1e-12,
        ),
        "donation sign",
    )
    return dict(original=a, donated=b, penalty=penalty)


def aggregate(rows, redirect):
    require(
        redirect.shape == (40, 2, 8) and redirect.dtype == np.bool_,
        "redirect indicator",
    )
    require(
        np.array_equal(rows[:, :, 0][~redirect], rows[:, :, 1][~redirect]),
        "changed matching blocks",
    )
    instances = series(rows)
    rng = np.random.default_rng(42)
    weights = [fractions(10, rng) for _ in LANGUAGES]
    results = {}
    for kind, table in instances.items():
        slots = {}
        for scope, sl in (
            ("all", slice(None)),
            ("first", slice(1)),
            ("later", slice(1, None)),
        ):
            stacked = np.stack(list(table.values()), axis=-1).reshape(
                2, 10, 2, 8, 32, -1
            )
            effects = stacked[:, :, :, :, sl].mean((2, 3, 4))
            boot = sum(w @ x for w, x in zip(weights, effects, strict=True)) / 2
            by_name = {}
            for i, name in enumerate(table):
                x = effects[:, :, i]
                record = summary(x, boot[:, i], LANGUAGES)
                by_name[name] = dict(
                    **record,
                    positive=int((x > 1e-12).sum()),
                    negative=int((x < -1e-12).sum()),
                    tied=int((np.abs(x) <= 1e-12).sum()),
                )
            slots[scope] = by_name
        results[kind] = slots
    pairs = instances["original"]["cue_gain"].reshape(2, 10, 2, 8, 32).mean((2, 3, 4))
    good = lambda name: results["original"]["all"][name]["ci95"][0] > 0
    return dict(
        domains=list(LANGUAGES),
        seed=42,
        draws=10000,
        pairs=20,
        suffixes=40,
        targets=10240,
        primary_sign=sign_sensitivity(pairs),
        usage={
            k: dict(
                redirected=int(x.sum()),
                blocks=x.size,
                additional_pages_upper_bound=int(x.sum()) * 2,
                logical_extra_addresses=int(x.sum()) * 32,
                actual_extra_blocks=int(x.any(1).sum()) * 8,
            )
            for k, x in (("original", redirect[:, 0]), ("donated", redirect[:, 1]))
        },
        development=dict(
            primary=good("cue_gain"),
            repair=all(good(k) for k in ("cue_gain", "crop_gain", "native_gain")),
            local=good("within_block"),
            persistent=good("across_blocks"),
        ),
        results=results,
    )
