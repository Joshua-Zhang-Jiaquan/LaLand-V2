"""All contrasts pair the same reciprocal examples. Positive gains reduce NLL."""

import numpy as np

from donor_65.members import require
from window_gain import fractions
from .inputs import BINS
from .roster import DOMAINS

N = 110
READERS = ("F2", "F1")
CONDITIONS = (
    "short",
    "mid",
    "long",
    "local",
    "cued",
    "swap",
    "swap_local",
    "swap_cued",
)
KINDS = ("live", "off")
LOSSES = set(CONDITIONS)
SIZES = (32, 14, 32, 32)


def contrast(x):
    require(
        x.shape == (N, 8, 2, 256) and np.isfinite(x).all() and (x >= 0).all(),
        "bad scores",
    )
    result = {}
    for i, mode in enumerate(KINDS):
        raw = {k: x[:, j, i] for j, k in enumerate(CONDITIONS)}
        s, m, l, c, g, d, b, h = (raw[k] for k in CONDITIONS)
        result[mode] = dict(
            **raw,
            gain_4=s - l,
            gain_16=m - l,
            identity=d - l,
            local_gain=s - c,
            address=c - l,
            repair=l - g,
            cued_gain_4=s - g,
            cued_gain_16=m - g,
            cued_identity=h - g,
            local_identity=b - c,
            donated_repair=d - h,
        )
    return result


def comparison(left, right):
    require(set(left) == set(right) == set(KINDS), "missing modes")
    result = {}
    for mode in KINDS:
        a, b = left[mode], right[mode]
        require(set(a) == set(b), "different metrics")
        result[mode] = {k: (b[k] - a[k] if k in LOSSES else a[k] - b[k]) for k in a}
    return result


def checked_layout(labels):
    require(
        labels == [d for d, n in zip(DOMAINS, SIZES, strict=True) for _ in range(n)],
        "unmatched domain order",
    )
    return [(d, n // 2) for d, n in zip(DOMAINS, SIZES, strict=True)]


def weights(layout):
    require(
        layout == list(zip(DOMAINS, (16, 7, 16, 16), strict=True)),
        "invalid cluster layout",
    )
    rng = np.random.default_rng(42)
    return np.concatenate([fractions(p, rng) * (2 * p / N) for _, p in layout], axis=1)


def summarize(data, layout, matrix):
    result = {}
    for mode, values in data.items():
        entries = {}
        for which, sl in (
            ("all", slice(None)),
            ("first", slice(1)),
            ("later", slice(1, None)),
        ):
            block = np.stack(list(values.values()), axis=-1).reshape(
                N // 2, 2, 8, 32, -1
            )
            x = block[:, :, :, sl].mean((1, 2, 3))
            boot = matrix @ x
            lo, hi = np.quantile(boot, (0.025, 0.975), axis=0)
            start = 0
            means = {}
            for d, n in layout:
                means[d] = x[start : start + n].mean(0)
                start += n
            require(start == len(x), "missing pairs")
            entries[which] = {
                k: dict(
                    mean=float(x[:, j].mean()),
                    ci95=[float(lo[j]), float(hi[j])],
                    by_domain={d: float(v[j]) for d, v in means.items()},
                )
                for j, k in enumerate(values)
            }
        result[mode] = entries
    return result


def repeats(terms, occurrences):
    require(
        len(occurrences) == N and all(len(doc) == 8 for doc in occurrences),
        "wrong overlap scope",
    )
    slots = np.array([[v[0] for v in doc] for doc in occurrences])
    require(set(slots.flatten()) <= set(BINS), "unrecognized occurrence")
    out = {}
    for bucket in BINS:
        mask = slots == bucket
        if not mask.any():
            continue
        out[bucket] = dict(
            blocks=int(mask.sum()),
            parents=int(mask.any(1).sum()),
            means={
                k: float(x.reshape(N, 8, 32)[mask].mean())
                for k, x in terms["live"].items()
                if k
                in (
                    "gain_4",
                    "gain_16",
                    "identity",
                    "repair",
                    "cued_gain_4",
                    "cued_gain_16",
                    "cued_identity",
                )
            },
        )
    require(sum(v["blocks"] for v in out.values()) == N * 8, "lost blocks")
    return out


def panel(scores, labels, occurrences):
    require(set(scores) == set(READERS), "unmatched readers")
    layout = checked_layout(labels)
    draws = weights(layout)
    data = {k: contrast(scores[k]) for k in READERS}
    data["F2_vs_F1"] = comparison(data["F2"], data["F1"])
    return dict(
        pairs=N // 2,
        parents=N,
        domains=dict(zip(DOMAINS, SIZES, strict=True)),
        targets=N * 256,
        seed=42,
        draws=10000,
        readers={k: summarize(v, layout, draws) for k, v in data.items()},
        repetition={k: repeats(data[k], occurrences) for k in READERS},
    )
