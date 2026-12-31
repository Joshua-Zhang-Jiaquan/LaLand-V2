"""Separate contrasts reconstructed from the 18 observed intervention channels."""

import math
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def contrasts(raw):
    # Order follows measurement calls. Each pair of channels is live then pointer off.
    v = np.moveaxis(raw, 2, 0)
    scores = {}
    for i, name in enumerate(("live", "off")):
        s, s1, o, o1, f, d, d1, g = (v[j + i] for j in (0, 2, 4, 6, 8, 11, 13, 15))
        terms = dict(
            short=s,
            full=o,
            donated=d,
            length=s - o,
            identity=d - o,
            forced_identity=g - f,
            address_original=f - o,
            address_donated=g - d,
            feedback_short=s1 - s,
            feedback_full=o1 - o,
            feedback_donated=d1 - d,
            feedback_length=(s - o) - (s1 - o1),
            feedback_identity=(d - o) - (d1 - o1),
        )
        scores.update({name + "_" + k: t for k, t in terms.items()})
    scores.update(
        zero=v[17] - v[10],
        linear=(v[16] - v[17]) - (v[9] - v[10]),
        pointer_length=(v[0] - v[1]) - (v[4] - v[5]),
        pointer_identity=(v[11] - v[12]) - (v[4] - v[5]),
    )
    return scores


def table(scores):
    # Resample reciprocal pairs directly, drawing English before math. The
    # destination index inside each sampled pair always retains both directions.
    rng = np.random.Generator(np.random.PCG64(42))
    draws = np.column_stack(
        (rng.integers(3, size=(10000, 3)), 3 + rng.integers(33, size=(10000, 33)))
    )
    result = {}
    for stage, slots in (
        ("all", slice(None)),
        ("first", slice(1)),
        ("later", slice(1, None)),
    ):
        result[stage] = {}
        for name, x in scores.items():
            doc = x[..., slots].mean(axis=(-2, -1))
            pair = (doc[:, 0] + doc[:, 1]) * 0.5
            means = np.sort(pair[draws].mean(axis=1))
            # Linear interpolation at indices .025 and .975 times 9999.
            bounds = [
                means[249] * 0.025 + means[250] * 0.975,
                means[9749] * 0.975 + means[9750] * 0.025,
            ]
            result[stage][name] = dict(
                mean=float(pair.mean()),
                ci95=list(map(float, bounds)),
                by_domain=dict(en=float(pair[:3].mean()), math=float(pair[3:].mean())),
            )
    return result


def endpoint(raw, flags):
    scores = contrasts(raw.astype(np.float64, copy=False))
    routes = {}
    for name, start, channel in (("original", 0, 4), ("donated", 3, 11)):
        a, b, changed = np.moveaxis(flags[:, :, start : start + 3], 2, 0)
        require(not ((a | b) & ~changed).any(), "inconsistent route flags")
        for i in (channel, channel + 1):
            require(
                np.array_equal(raw[:, :, i][~changed], raw[:, :, i + 4][~changed]),
                "unchanged addresses changed forced losses",
            )
        routes[name] = {}
        for kind, keep in (("exchanged", a), ("buffer", b), ("different", changed)):
            means = (
                {k: float(x[keep].mean()) for k, x in scores.items()}
                if keep.any()
                else None
            )
            routes[name][kind] = dict(blocks=int(keep.sum()), means=means)
    z = scores["zero"]
    exact = not (z.any() or flags[:, :, 6].any())
    zero = dict(
        exact=exact,
        max_abs=float(np.abs(z).max().astype(np.float32)),
        targets_different=int(np.count_nonzero(z)),
        blocks_with_changed_input=int(flags[:, :, 6].sum()),
    )
    t = table(scores)
    return (
        dict(
            parents=72,
            pairs=36,
            targets=18432,
            cluster_counts={"en": 3, "math": 33},
            missing=["zh", "qa"],
            singleton_strata=[],
            seed=42,
            draws=10000,
            effects=t,
            routes=routes,
            zero_control=zero,
            linear_interpretable=exact,
            native_both_positive=all(
                t["all"][k]["ci95"][0] > 0 for k in ("live_identity", "live_length")
            ),
        ),
        scores,
    )


def difference(a, b, controls):
    return dict(
        effects=table({k: b[k] - a[k] for k in a}),
        controls=controls,
        linear_interpretable=all(c["exact"] for c in controls),
        pairs=36,
        draws=10000,
        seed=42,
    )


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def repeats(all_scores, parts):
    # The archive lacks the repetition masks. Only the published input counts
    # and the partition identity are independently checkable without text.
    counts = {"no_full_match": 564, "neither": 537, "repeated": 39}
    require(type(parts) is dict and parts.keys() == counts.keys(), "repetition group")
    for name, n in counts.items():
        item = parts[name]
        require(
            type(item) is dict
            and set(item) == {"blocks", "means"}
            and type(item["blocks"]) is int
            and item["blocks"] == n
            and type(item["means"]) is dict
            and item["means"].keys() == all_scores.keys()
            and all(map(number, item["means"].values())),
            "repetition metadata",
        )
    for key, cell in all_scores.items():
        weighted = (
            sum(parts[m]["means"][key] * counts[m] for m in ("neither", "repeated"))
            / 576
        )
        compare(cell["mean"], weighted)


def compare(expected, actual):
    if type(expected) is dict:
        require(type(actual) is dict, "expected object")
        if "effects" in expected:
            require("repetition" in actual, "missing repetition")
            repeats(expected["effects"]["all"], actual["repetition"])
            actual = {k: v for k, v in actual.items() if k != "repetition"}
        require(expected.keys() == actual.keys(), "incorrect fields")
        for k, v in expected.items():
            compare(v, actual[k])
    elif type(expected) is list:
        require(
            type(actual) is list and len(actual) == len(expected), "incorrect array"
        )
        for x, y in zip(expected, actual, strict=True):
            compare(x, y)
    elif type(expected) is float:
        require(
            number(actual)
            and math.isclose(expected, actual, abs_tol=2e-12, rel_tol=1e-12),
            "numerical disagreement",
        )
    else:
        require(
            type(actual) is type(expected) and actual == expected, "incorrect value"
        )
