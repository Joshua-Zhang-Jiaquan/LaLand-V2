"""Matched contrasts over complete reciprocal pairs with realized domain weights."""

import numpy as np

from suffix_verify.causal import marginal, require
from suffix_verify.report import compare

LAYOUT = [("en", 16), ("zh", 7), ("math", 16), ("qa", 16)]
WIDTHS = ("native16", "cued65")
GROUPS = {arm + "_" + read for read in WIDTHS for arm in ("F1", "F2")}


def effects(base, caches, older):
    require(base.shape == older.shape == (110, 256) and older.dtype == np.bool_, "bad base or mask")
    terms = {"base": base}
    for crop, (active, sparse) in caches.items():
        losses = marginal(base, active, sparse)
        for rule, v in zip(("fixed", "static", "posterior"), losses, strict=True):
            terms[rule + "_" + crop] = v
    for rule in ("fixed", "static", "posterior"):
        prefix = rule + "_"
        short, mid, full, donor = (terms[prefix + w] for w in ("4", "16", "65", "donor"))
        terms[prefix + "to16"] = short - mid
        terms[prefix + "length"] = mid - full
        terms[prefix + "gain"] = base - full
        terms[prefix + "swap"] = donor - full
    advantage = terms["fixed_65"] - terms["posterior_65"]
    delta = terms["posterior_length"]
    terms.update(
        over_fixed=advantage, over_static=terms["static_65"] - terms["posterior_65"],
        extra=advantage - (terms["fixed_16"] - terms["posterior_16"]),
        older_correct=delta * older, remaining=delta * ~older,
    )
    require(np.allclose(terms["extra"], delta - terms["fixed_length"], rtol=0, atol=1e-12)
            and np.array_equal(terms["older_correct"] + terms["remaining"], delta),
            "interaction or contribution errors")
    return terms


def between(first, second):
    gap = first["posterior_65"] - second["posterior_65"]
    baseline = first["base"] - second["base"]
    return dict(
        base_F1_minus_F2=baseline, posterior_F1_minus_F2=gap,
        gain_F2_minus_F1=gap - baseline,
        length_F2_minus_F1=gap - (first["posterior_16"] - second["posterior_16"]),
    )


def sampling():
    rng = np.random.Generator(np.random.PCG64(42))
    domains, arrays = {}, []
    cursor = 0
    for name, size in LAYOUT:
        domains[name] = slice(cursor, cursor + size)
        arrays.append(cursor + rng.integers(size, size=(10000, size)))
        cursor += size
    return domains, np.hstack(arrays)


def pairs(tokens):
    # Reduce the two target documents together only after selecting block slots.
    paired = tokens.reshape(55, 2, 8, 32)
    first = paired[..., 0].mean((1, 2))
    later = paired[..., 1:].mean((1, 2, 3))
    return {"first": first, "later": later, "all": (first + 31 * later) / 32}


def interval(x, domains, idx):
    draws = x[idx].mean(1)
    return dict(
        mean=float(x.mean()), ci95=np.percentile(draws, (2.5, 97.5)).tolist(),
        by_domain={key: float(x[sl].mean()) for key, sl in domains.items()},
    )


def signs(x):
    return int((x > 1e-12).sum()), int((x < -1e-12).sum()), int((np.abs(x) <= 1e-12).sum())


def sensitivity(x, domains):
    plus, minus, ties = signs(x)
    drop = [float(np.delete(x, i).mean()) for i in range(len(x))]
    return dict(
        positives=plus, negatives=minus, ties=ties,
        mean=float(x.mean()), median=float(np.median(x)),
        omit_pair=[min(drop), max(drop)],
        omit_domain={key: float(np.delete(x, sl).mean()) for key, sl in domains.items()},
    )


def gates(all_slots):
    passed = {k for k, v in all_slots.items() if v["ci95"][0] > 0}
    return dict(
        length="posterior_length" in passed,
        older={"posterior_length", "posterior_gain", "posterior_swap"} <= passed,
        iteration={"over_fixed", "extra"} <= passed,
    )


def verify(report, base, cache, older):
    require(base.keys() == GROUPS, "mismatched readers")
    domains, idx = sampling()
    terms = {name: effects(b, cache, older) for name, b in base.items()}
    for width in WIDTHS:
        terms["paired_" + width] = between(terms["F1_" + width], terms["F2_" + width])
    all_scores, directions, tests, robustness = {}, {}, {}, {}
    for name, values in terms.items():
        tables = {part: {} for part in ("all", "first", "later")}
        directions[name] = {}
        for key, tokens in values.items():
            units = pairs(tokens)
            directions[name][key] = signs(units["all"])
            for part, x in units.items():
                tables[part][key] = interval(x, domains, idx)
            if key == "posterior_length":
                robustness[name] = sensitivity(units["all"], domains)
        if name in GROUPS:
            tests[name] = gates(tables["all"])
        all_scores[name] = tables
    compare(all_scores, report["scores"])
    compare(robustness, report["sensitivity"])
    compare(tests, report["gates"])
    return directions
