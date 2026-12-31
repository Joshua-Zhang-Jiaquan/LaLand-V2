"""Matched ordinary language effects on the 256-row, four-domain development panel."""

import math
import numpy as np

from window_gain import ARMS, PAIRS, STRATA, DRAWS, cases, require
from window_gain.progression import effects as reference


def _row_values(panel):
    require(isinstance(panel, (list, tuple)) and len(panel) == 256, "expected 256 ordinary rows")
    values = np.empty((3, 256, 2), dtype=np.float64)
    for i, row in enumerate(panel):
        require(
            isinstance(row, dict)
            and all(type(row.get(k)) is int for k in ("span", "tokens", "bytes", "id"))
            and {"domain", "source", "suffix", "short", "long"} <= row.keys(),
            "incomplete row",
        )
        for j, key in enumerate(("short", "long")):
            fields = row[key]
            require(
                isinstance(fields, dict) and {"nll", "first"} <= fields.keys(), "incomplete scores"
            )
            for name in ("nll", "first", "accuracy", "first_accuracy", "background"):
                if name in fields:
                    v = fields[name]
                    require(
                        isinstance(v, (float, int, np.floating, np.integer))
                        and not isinstance(v, bool)
                        and math.isfinite(v)
                        and v >= 0
                        and (not name.endswith("accuracy") or v <= 1),
                        "invalid score",
                    )
            total, first = float(fields["nll"]), float(fields["first"])
            later = (32 * total - first) / 31
            require(math.isfinite(later) and later >= 0, "inconsistent first and all positions")
            values[:, i, j] = (total, first, later)
    return cases(panel, "rows", 16384), values


def _contrasts(current, old):
    # Preserve the progression signs. Lower loss and larger context gain are better.
    out = {}
    for arm in current:
        small, large = current[arm].T
        prior_small, prior_large = old[arm].T
        out[arm + "_4K"] = small
        out[arm + "_16K"] = large
        out[arm + "_context"] = small - large
        out[arm + "_since_profile"] = prior_large - large
        out[arm + "_4K_since_profile"] = prior_small - small
        out[arm + "_context_change"] = (small - large) - (prior_small - prior_large)
        out[arm + "_anchor_4K"] = prior_small
        out[arm + "_anchor_16K"] = prior_large
        out[arm + "_anchor_context"] = prior_small - prior_large
    for left, right in PAIRS:
        if left not in current or right not in current:
            continue
        key = left + "_vs_" + right
        out[key] = out[right + "_16K"] - out[left + "_16K"]
        out[key + "_context"] = out[left + "_context"] - out[right + "_context"]
        out[key + "_anchor"] = out[right + "_anchor_16K"] - out[left + "_anchor_16K"]
        out[key + "_anchor_context"] = (
            out[left + "_anchor_context"] - out[right + "_anchor_context"]
        )
        out[key + "_change"] = out[key] - out[key + "_anchor"]
        out[key + "_context_change"] = out[key + "_context"] - out[key + "_anchor_context"]
    return out


def _summaries(values):
    # Recreate the seeded document draws, keeping all arms, widths, endpoints
    # and slot subsets together. Bincount reconstructs each draw independently.
    rng = np.random.Generator(np.random.PCG64(42))
    x = np.stack(list(values.values()), axis=1)
    boot = np.zeros((DRAWS, len(values)))
    by_group = {}
    for i, domain in enumerate(STRATA):
        block = x[64 * i : 64 * (i + 1)]
        by_group[domain] = block.mean(0)
        draw = rng.integers(64, size=(DRAWS, 64))
        draw += 64 * np.arange(DRAWS)[:, None]
        counts = np.bincount(draw.ravel(), minlength=DRAWS * 64).reshape(DRAWS, 64)
        boot += counts @ block
    require(np.isfinite(boot).all() and np.isfinite(x.mean(0)).all(), "nonfinite bootstrap")
    lo, hi = np.percentile(boot / 256, [2.5, 97.5], axis=0)
    return {
        key: dict(
            mean=float(vals.mean()),
            ci95=[float(lo[j]), float(hi[j])],
            by_domain={d: float(b[j]) for d, b in by_group.items()},
        )
        for j, (key, vals) in enumerate(values.items())
    }


def _crosscheck(rows, anchor, computed):
    prior = reference({k: (None, anchor[k], rows[k]) for k in ARMS})
    require(len(prior) == 18 and prior.keys() <= computed.keys(), "progression schema drift")

    def numbers(v):
        return [v["mean"], *v["ci95"], *(v["by_domain"][d] for d in STRATA)]

    for k, cell in prior.items():
        require(
            np.allclose(numbers(cell), numbers(computed[k]), atol=2e-12, rtol=1e-12),
            "ordinary progression mismatch",
        )
    return len(prior)


def summarize(rows, anchor):
    """Compute signed pair differences and changes. Return aggregates only.

    The caller checks equal training exposure at each endpoint. Only the
    ordinary 16,384-token span and matched suffix inventory enter this API.
    """
    require(
        type(rows) is dict
        and type(anchor) is dict
        and rows.keys() == anchor.keys()
        and set(rows) in ({"F1", "F2"}, {"H1", "H2"}, set(ARMS)),
        "unmatched arm cohort",
    )
    arms = [a for a in ARMS if a in rows]
    pins = set()
    panels = []
    for source in (rows, anchor):
        panel = {}
        for a in arms:
            pin, panel[a] = _row_values(source[a])
            pins.add(pin)
        panels.append(panel)
    require(len(pins) == 1, "case inventory changed")
    effects = {}
    for i, name in enumerate(("all", "first", "later")):
        vectors = _contrasts(*({a: v[i] for a, v in p.items()} for p in panels))
        effects[name] = _summaries(vectors)
    matches = _crosscheck(rows, anchor, effects["all"]) if len(arms) == 4 else 0
    return dict(
        arms=arms,
        split="development",
        cases=pins.pop(),
        documents=256,
        suffix=256,
        scoring_width=16384,
        short_width=4096,
        seed=42,
        draws=DRAWS,
        targets=dict(all=65536, first=2048, later=63488),
        progression_checked=matches,
        effects=effects,
    )
