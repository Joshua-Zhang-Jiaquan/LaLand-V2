"""Check the three primary comparisons using direct sampling and sorted ranks."""

import math
import numpy as np


def verify(loss, flags, report):
    # Keep two intervention directions together. Generate domains sequentially
    # in the shared stream, without constructing a table of multiplicities.
    rng = np.random.Generator(np.random.PCG64(42))
    en, zh = rng.integers(0, 10, (2, 10000, 10))
    sampled = np.concatenate([en, zh + 10], axis=1)
    raw = loss.astype(np.float64)
    length = raw[:, 0] - raw[:, 4]
    identity = raw[:, 11] - raw[:, 4]
    linear = (raw[:, 16] - raw[:, 17]) - (raw[:, 9] - raw[:, 10])
    estimates = {"live_length": length, "live_identity": identity, "linear": linear}
    passes = {}
    for stage, slots in (("all", slice(None)), ("first", slice(1)), ("later", slice(1, None))):
        for key, values in estimates.items():
            rows = values.reshape(20, 2, 8, 32)[:, :, :, slots]
            pair = np.array([math.fsum(row.ravel()) / row.size for row in rows])
            ranks = np.sort(pair[sampled].mean(1))
            lower = 0.025 * ranks[249] + 0.975 * ranks[250]
            upper = 0.975 * ranks[9749] + 0.025 * ranks[9750]
            want = [pair.mean(), lower, upper, pair[:10].mean(), pair[10:].mean()]
            cell = report["effects"][stage][key]
            got = [cell["mean"], *cell["ci95"], cell["by_domain"]["en"], cell["by_domain"]["zh"]]
            if not np.allclose(want, got, rtol=1e-12, atol=2e-12):
                raise ValueError("paired interval mismatch")
            if stage == "all":
                passes[key] = bool(lower > 0)
                if (cell["ci95"][0] > 0) != passes[key]:
                    raise ValueError("ambiguous lower limit")
    exact = np.array_equal(loss[:, 10], loss[:, 17]) and not flags[:, 6].any()
    if (
        report["native_both_positive"] is not (passes["live_length"] and passes["live_identity"])
        or report["linear_interpretable"] is not exact
        or report["linear_positive"] is not (exact and passes["linear"])
    ):
        raise ValueError("incorrect eligibility")
