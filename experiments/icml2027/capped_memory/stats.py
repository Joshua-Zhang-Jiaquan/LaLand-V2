"""Paired length-cap checks. Positive effects mean lower loss with the named change."""

import numpy as np
from donor_65.aggregate import sign_sensitivity
from donor_65.members import require, LANGUAGES
from window_gain import fractions, summary

POLICIES = ("native", "cue")
RULES = ("baseline", "capped", "recent")


def validate(x, shape):
    require(
        x.shape == shape
        and x.dtype == np.float64
        and np.isfinite(x).all()
        and x.min() >= 0,
        "invalid NLL array",
    )


def contrasts(x, medium, short):
    # Rows, original/donation, routing, background, pointer mode, target.
    validate(x, (40, 2, 2, 3, 2, 256))
    validate(medium, (40, 2, 256))
    validate(short, (40, 256))
    out = {}
    for i, p in enumerate(POLICIES):
        for c, label in enumerate(("live", "off")):
            own, swap = x[:, :, i, :, c].transpose(1, 2, 0, 3)
            gain = own[0] - own[1]
            other = swap[0] - swap[1]
            values = dict(
                capped_gain=gain,
                donated_gain=other,
                gain_change=other - gain,
                remote_contribution=own[2] - own[1],
                recent_gain=own[0] - own[2],
                donated_remote_contribution=swap[2] - swap[1],
                remote_by_history=(own[2] - own[1]) - (swap[2] - swap[1]),
            )
            if c == 0:
                values.update(loss16=medium[:, i], loss4=short)
            for j, name in enumerate(RULES):
                values[name + "_loss"] = own[j]
                values[name + "_swap"] = swap[j] - own[j]
                if c == 0:
                    values[name + "_over16"] = medium[:, i] - own[j]
                    values[name + "_over4"] = short - own[j]
            require(
                np.allclose(
                    values["gain_change"],
                    values["baseline_swap"] - values["capped_swap"],
                    rtol=0,
                    atol=1e-12,
                ),
                "identity interaction",
            )
            out[p + "_" + label] = values
    return out


def aggregate(x, medium, short):
    categories = contrasts(x, medium, short)
    rng = np.random.default_rng(42)
    w = [fractions(10, rng) for _ in LANGUAGES]
    scores = {}
    for group, records in categories.items():
        measures = (
            np.stack(list(records.values()), axis=-1)
            .reshape(2, 10, 2, 256, -1)
            .mean((2, 3))
        )
        boot = sum(p @ z for p, z in zip(w, measures, strict=True)) * 0.5
        values = {}
        for k, name in enumerate(records):
            v = measures[:, :, k]
            values[name] = dict(
                **summary(v, boot[:, k], LANGUAGES),
                positive=int((v > 1e-12).sum()),
                negative=int((v < -1e-12).sum()),
                tied=int((np.abs(v) <= 1e-12).sum()),
            )
        scores[group] = values
    positive = lambda k: scores["cue_live"][k]["ci95"][0] > 0
    primary = categories["cue_live"]["capped_gain"].reshape(2, 10, 512).mean(2)
    return dict(
        scores=scores,
        primary="cue_live.capped_gain",
        sign=sign_sensitivity(primary),
        decision=dict(
            primary=positive("capped_gain"),
            long=all(
                positive(k) for k in ("capped_gain", "capped_over16", "capped_swap")
            ),
            older_contribution=positive("remote_contribution"),
        ),
        seed=42,
        draws=10000,
        targets=10240,
        pairs=20,
        domains=list(LANGUAGES),
    )
