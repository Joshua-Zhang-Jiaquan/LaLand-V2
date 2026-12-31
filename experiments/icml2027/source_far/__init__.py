"""Paired mechanism checks that preserve all 16K of local context."""

import numpy as np

from donor_65.members import require
from source_65 import analysis

BOUND = 0.00002
N = analysis.N


def effects(raw):
    require(
        raw.shape == (N, 26, 256) and np.isfinite(raw).all() and (raw >= 0).all(),
        "bad losses",
    )
    s, so, sz, l, lo, cued, co, cz, dl, dlo, dc, dco, dcz = (
        raw[:, :13].astype(np.float64, copy=False).transpose(1, 0, 2)
    )
    swapped = dco - co
    zero = dcz - cz
    values = dict(
        isolated=swapped - zero,
        forced_pointer_off=swapped,
        forced_zero=zero,
        native_identity=dl - l,
        native_identity_off=dlo - lo,
        forced_identity=dc - cued,
        native_gain=s - l,
        native_gain_off=so - lo,
        forced_gain=s - cued,
        forced_gain_off=so - co,
        forced_gain_zero=sz - cz,
        original_linear_gain=(so - co) - (sz - cz),
        donated_linear_gain=(so - dco) - (sz - dcz),
    )
    require(
        np.allclose(
            values["isolated"],
            values["original_linear_gain"] - values["donated_linear_gain"],
            rtol=0,
            atol=1e-12,
        ),
        "incorrect interaction orientation",
    )
    # Columns 13 through 18 are the one-read counterparts to 16K, 65K, and swapped 65K.
    for name, i, j, k in (("live", 0, 3, 8), ("off", 1, 4, 9)):
        start = 13 + i
        short, full, given = (raw[:, n].astype(np.float64) for n in (i, j, k))
        first, second, third = (
            raw[:, n].astype(np.float64) for n in (start, start + 2, start + 4)
        )
        a, b, c = first - short, second - full, third - given
        values.update(
            {
                name + "_" + key: v
                for key, v in dict(
                    feedback_short=a,
                    feedback_full=b,
                    feedback_donated=c,
                    feedback_context=b - a,
                    feedback_identity=b - c,
                    one_context=first - second,
                    one_identity=third - second,
                ).items()
            }
        )
        require(
            np.allclose(b - a, (short - full) - (first - second), rtol=0, atol=1e-12)
            and np.allclose(
                b - c, (given - full) - (third - second), rtol=0, atol=1e-12
            ),
            "feedback interaction sign drift",
        )
    guard, go, locked, loff, disabled, first_full, first_off = (
        raw[:, 19:26].astype(np.float64, copy=False).transpose(1, 0, 2)
    )
    values.update(
        buffered_isolated=(loff - co) - (disabled - cz),
        buffered_forced_pointer_off=loff - co,
        buffered_forced_zero=disabled - cz,
        buffered_native_identity=guard - l,
        buffered_native_identity_off=go - lo,
        buffered_forced_identity=locked - cued,
        buffered_live_feedback_donated=first_full - guard,
        buffered_off_feedback_donated=first_off - go,
        buffered_live_feedback_identity=(guard - l) - (first_full - raw[:, 15]),
        buffered_off_feedback_identity=(go - lo) - (first_off - raw[:, 16]),
    )
    return values


def stats(values, labels, occurrences):
    groups = analysis.checked_layout(labels)
    overall = analysis.summarize({"paired": values}, groups, analysis.weights(groups))[
        "paired"
    ]
    mask = np.asarray([[entry[0] == "absent" for entry in doc] for doc in occurrences])
    require(
        mask.shape == (N, 8) and int(mask.sum()) == 869,
        "different continuation partition",
    )
    literal_absent = dict(
        blocks=int(mask.sum()),
        parents=int(mask.any(1).sum()),
        means={k: float(v.reshape(N, 8, 32)[mask].mean()) for k, v in values.items()},
    )
    return dict(contrasts=overall, no_full_repeat=literal_absent)


def isolation(raw, flags):
    require(
        flags.shape == (N, 3, 8) and flags.dtype == np.bool_, "wrong boundary records"
    )
    risk, changed, buffered = flags.transpose(1, 0, 2)

    def scope(index, diff):
        delta = np.abs(raw[:, index] - raw[:, 7]).reshape(N, 8, 32).max(-1)
        touched = delta > 0
        return dict(
            bank_mismatches=int(diff.sum()),
            loss_mismatches=int(touched.sum()),
            affected=int((touched | diff).sum()),
            outside_buffer=int(((touched | diff) & ~risk).sum()),
            max_abs=float(delta.max()),
        )

    a = scope(12, changed)
    b = scope(23, buffered)
    return dict(
        risk_blocks=int(risk.sum()),
        risk_parents=int(risk.any(1).sum()),
        ordinary=a,
        buffered=b,
        blocks=N * 8,
        threshold=BOUND,
        original_numerical_check=a["max_abs"] <= BOUND,
        confined_to_boundary=a["outside_buffer"] == 0,
        original_isolated=a["affected"] == 0,
        buffered_isolated=b["affected"] == 0,
    )


def summarize(raw, flags, labels, occurrences):
    values = effects(raw)
    return dict(
        **stats(values, labels, occurrences),
        isolation=isolation(raw, flags),
        paired_clusters=N // 2,
        parents=N,
        targets=N * 256,
        seed=42,
        draws=10000,
    )


def progression(start, start_flags, end, end_flags, labels, occurrences):
    a, b = effects(start), effects(end)
    checks = [
        isolation(x, flags) for x, flags in ((start, start_flags), (end, end_flags))
    ]
    require(
        np.array_equal(start_flags[:, 0], end_flags[:, 0]),
        "different sparse addresses at the edge",
    )
    return dict(
        **stats({k: b[k] - a[k] for k in a}, labels, occurrences),
        original_checks=all(y["original_isolated"] for y in checks),
        buffered_checks=all(y["buffered_isolated"] for y in checks),
    )
