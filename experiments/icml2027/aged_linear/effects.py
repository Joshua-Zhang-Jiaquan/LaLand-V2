"""Paired gains from one scalar change to the old linear accumulator."""

from math import isclose
import numpy as np

from reader_transfer_131.effects import quant, summarize
from restart_audit import check
from .records import SHAPE

POLICIES = ("full", "half", "reset", "count")
PRIMARY = ("vs_full", "vs_reset", "identity", "vs_short", "vs_global")
CROSS = {
    "short": "short", "global": "full", "global_identity": "identity",
    "full_identity": "forced_identity", "full_minus_global": "address_original",
    "full_swapped_minus_global_swapped": "address_donated",
}


def measure(raw, sources):
    for a, dims in ((raw, (36, *SHAPE)), (sources, (36, 2, 18, 8, 32))):
        check(a.shape == dims and a.dtype == np.float32 and np.isfinite(a).all()
              and a.min() >= 0, "incomplete panel")
    for j, k in enumerate((8, 15)):
        check(np.array_equal(raw[:, :, j, 0], sources[:, :, k:k+2]),
              "recent-page likelihood mismatch")
    check(np.array_equal(raw[:, :, 0, 2], raw[:, :, 1, 2]), "reset changed")
    ref = sources.astype(np.float64)
    scores = raw.astype(np.float64)
    results = {}
    for i, name in enumerate(("live", "off")):
        full, half, reset, ctrl = np.moveaxis(scores[:, :, 0, :, i], 2, 0)
        exchanged = np.moveaxis(scores[:, :, 1, :, i], 2, 0)
        short, glob, swap = (ref[:, :, i + k] for k in (0, 4, 11))
        all_values = {
            "short": short, "global": glob, "global_identity": swap - glob,
            "full_minus_global": full - glob,
            "full_swapped_minus_global_swapped": exchanged[0] - swap,
            "vs_full": full - half, "vs_reset": reset - half,
            "identity": exchanged[1] - half, "vs_short": short - half,
            "vs_global": glob - half, "vs_count": ctrl - half,
            "state_only": full - ctrl, "reset_minus_short": reset - short,
            "reset_minus_full": reset - full,
        }
        for k, label in enumerate(POLICIES):
            value = scores[:, :, 0, k, i]
            all_values[label] = value
            all_values[label + "_exchanged"] = exchanged[k]
            if label != "half":
                all_values[label + "_identity"] = exchanged[k] - value
        for label, val in all_values.items():
            results[name, label] = quant(val.reshape(36, 2, 256))
        check(np.allclose(results[name, "vs_full"],
                          results[name, "state_only"] + results[name, "vs_count"],
                          atol=1e-12, rtol=0), "unbalanced decomposition")
    return results


def crosscheck(result, historical):
    def values(r):
        return [r["mean"], *r["ci95"], r["by_domain"]["en"], r["by_domain"]["math"]]
    count = 0
    for region in ("all", "first", "later"):
        for mode in ("live", "off"):
            for name, source in CROSS.items():
                actual = result[region][mode + "." + name]
                frozen = historical[region][mode + "_" + source]
                check(all(isclose(u, v, abs_tol=1e-12, rel_tol=0)
                          for u, v in zip(values(actual), values(frozen), strict=True)),
                      "control or bootstrap changed")
                count += 1
    return count


def comparison(first, final):
    check(first.keys() == final.keys(), "incompatible endpoints")
    result = dict(earlier=summarize(first), primary=summarize(final),
                  change=summarize({k: final[k] - first[k] for k in first}))
    flags = {k: result["primary"]["all"]["live." + k]["ci95"][0] > 0 for k in PRIMARY}
    result["criteria"] = dict(positive=flags, conjunction=all(flags.values()))
    return result
