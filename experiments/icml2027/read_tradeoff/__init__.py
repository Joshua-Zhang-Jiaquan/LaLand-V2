"""A paired compute comparison on the existing subset intervention."""

import numpy as np

from suffix_cache import oracle
from suffix_cache.engine import N, check, collect, score

NEURAL = ("16", "65")
CACHE = ("none", "16", "65")
ROUNDS = ("one", "two")
WIDTHS = (16384, 65536)


def reweight(ids, scores):
    """Each posterior is restarted and scored once against a separate oracle."""
    n = len(ids)
    check(ids.shape == (n, 65536) and n > 0 and ids.dtype.kind in "iu", "wrong history")
    check(
        scores.shape == (n, 2, 8, 2, N) and scores.dtype == np.float64,
        "wrong query scores",
    )
    data = {}
    for i, w in enumerate(NEURAL):
        for j, r in enumerate(ROUNDS):
            key = w + "_" + r
            data[key + "_none"] = scores[:, i, j * 7, 0, :]
            for c in CACHE[1:]:
                data[key + "_" + c] = np.empty((n, N), dtype=np.float64)
    worst = gap = 0.0
    for i, seq in enumerate(ids):
        for c, width in zip(CACHE[1:], WIDTHS, strict=True):
            crop = seq[-width:]
            posts = collect(crop)
            independent = [oracle._scan(crop[:t]) for t in range(width - N, width)]
            check(independent == posts, "wrong postings")
            for w in NEURAL:
                for r in ROUNDS:
                    key = w + "_" + r
                    raw = data[key + "_none"][i]
                    value, err = score(raw, crop[-N:], posts)
                    ref = oracle._losses(raw, independent, crop[-N:])
                    check(
                        np.allclose(value, ref, rtol=0, atol=1e-10),
                        "posterior mismatch",
                    )
                    worst = max(worst, float(np.abs(value - ref).max()))
                    gap = max(gap, float(abs(err)))
                    data[key + "_" + c][i] = value[2]
    return data, dict(
        prefix_scans=2 * n * N,
        posterior_scores=8 * n * N,
        max_abs_error=worst,
        mixture_residual=gap,
    )


def contrast(data):
    keys = {f"{w}_{r}_{c}" for w in NEURAL for r in ROUNDS for c in CACHE}
    check(set(data) == keys, "wrong comparison grid")
    n = len(data["16_one_65"])
    check(
        n > 0
        and all(
            x.shape == (n, N)
            and x.dtype == np.float64
            and np.isfinite(x).all()
            and (x >= 0).all()
            for x in data.values()
        ),
        "unpaired input",
    )
    reduced = data["16_one_65"]
    full = data["65_two_65"]
    out = dict(
        regret=reduced - full,
        cache_gain=data["16_one_16"] - reduced,
        advantage_vs_plain=data["65_two_none"] - reduced,
    )
    for c in ("65", "none"):
        for w in NEURAL:
            out[f"second_{w}_{c}"] = data[f"{w}_one_{c}"] - data[f"{w}_two_{c}"]
        for r in ROUNDS:
            out[f"context_{r}_{c}"] = data[f"16_{r}_{c}"] - data[f"65_{r}_{c}"]
    for w, r in (("16", "two"), ("65", "one")):
        check(
            np.allclose(
                out["regret"],
                out["second_" + w + "_65"] + out["context_" + r + "_65"],
                atol=1e-12,
                rtol=0,
            ),
            "nonadditive regret",
        )
    return out
