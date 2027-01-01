"""All targets, including inactive ones, contribute to every reported contrast."""

from math import exp

import numpy as np

from confirmation_training.binding import bind
from copy_path import analysis as parent, require
from window_gain import DRAWS, STRATA, fractions

from . import LIMIT_NLL, State
from .reference import reference

CONTROLS = ("base", "uniform", "exchange")
NAMES = (*CONTROLS, "repair")
VIEWS = ("intact", "exchanged")
TOL = 2e-10
FIELDS = ("armed", "windows", "active", "post_update", "hypotheses", "covered",
          "distribution_changed", "wins_base", "losses_base", "wins_uniform", "losses_uniform")
# Preserve the original bootstrap, influence checks, orientations and tie rule.
_section = bind(parent._section, NAMES=NAMES, CANDIDATE="repair", CONTROLS=CONTROLS)


def _changed(a, b):
    return any(x != y or abs(exp(w) - exp(v)) > parent.EPS
               for (x, w), (y, v) in zip(a.log_atoms, b.log_atoms, strict=True))


def episode(observed, base, rows, opening):
    """Replay two policies on one opening and check against separate path products."""
    require(len(observed) == len(base) == len(rows) == 256, "incomplete trajectory")
    active, fixed = State(), State("uniform")
    out = np.empty((2, 256), dtype=np.float64)
    mask = np.zeros(256, dtype=bool)
    counts = dict.fromkeys(FIELDS, 0)
    for i, row in enumerate(rows):
        a, u = active.predict(row, opening), fixed.predict(row, opening)
        require(a.votes == u.votes and active.starts == fixed.starts
                and active.depth == fixed.depth, "differing restart support")
        first = active.depth == 0
        if first:
            require(a.log_atoms == u.log_atoms, "different first prediction")
        # The target and its intact base score enter only after both predictions.
        y, b = observed[i], base[i]
        loss, active = a.observe(y, b)
        alt, fixed = u.observe(y, b)
        out[:, i] = loss, alt
        counts["armed"] += int(bool(row and active.starts))
        if not a.votes:
            require(loss == alt == b, "repair leaked into an inactive site")
            continue
        mask[i] = True
        counts["windows"] += int(first)
        counts["active"] += 1
        counts["post_update"] += int(not first)
        counts["hypotheses"] += len(a.votes)
        counts["covered"] += int(y in a.votes)
        counts["distribution_changed"] += int(_changed(a, u))
        for key, ref in (("base", b), ("uniform", alt)):
            counts["wins_" + key] += int(ref - loss > parent.EPS)
            counts["losses_" + key] += int(loss - ref > parent.EPS)
    direct = np.asarray(reference(observed, base, rows, opening))
    error = float(np.max(np.abs(out - direct)))
    require(error < TOL and np.all(out - base <= LIMIT_NLL + TOL), "repair audit failed")
    return out, mask, counts, error


def score(observed, base, rows, openings):
    """Use intact B in both replays, with independent row and source histories."""
    intact, ia, ic, ie = episode(observed, base, rows[0], openings[0])
    exchanged, ea, ec, ee = episode(observed, base, rows[1], openings[1])
    loss = np.stack((base, intact[1], exchanged[0], intact[0]))
    return loss, (ic, ec), int((ia & ea).sum()), max(ie, ee)


def activity(group):
    counts = {"joint_active": sum(item[2] for item in group)}
    for j, name in enumerate(VIEWS):
        docs = [item[1][j] for item in group]
        stats = {k: sum(r[k] for r in docs) for k in FIELDS}
        for k in ("active", "covered", "post_update", "distribution_changed"):
            stats[k + "_histories"] = sum(r[k] > 0 for r in docs)
            stats[k + "_pairs"] = sum(a[k] + b[k] > 0 for a, b in zip(docs[::2], docs[1::2]))
        counts[name] = stats
    return counts


def _level(row):
    return [row["mean"], *row["ci95"], *[row["by_domain"][d] for d in STRATA[:2]]]


def summarize(items, previous):
    """Keep reciprocal recipients together in all contrasts and slot summaries."""
    require(len(items) == 40 and STRATA[:2] == ("english", "chinese") and DRAWS == 10000,
            "missing matched recipients")
    x = np.stack([r[0] for r in items])
    require(x.dtype == np.float64 and x.shape == (40, 4, 256) and np.isfinite(x).all()
            and x.min() >= 0 and np.all(x[:, 1:] - x[:, :1] <= LIMIT_NLL + TOL)
            and all(0 <= r[3] < TOL for r in items), "bad scores")
    panel = x.reshape(2, 10, 2, 4, 8, 32)
    rng = np.random.Generator(np.random.PCG64(42))
    weights = [fractions(10, rng) for _ in range(2)]
    results = {}
    for k, slots in (("all", slice(None)), ("first", slice(1)), ("later", slice(1, None))):
        section = _section(panel[..., slots].mean(axis=(2, 4, 5)), weights)
        old = previous["results"][k]["levels"]["keyed"]
        new = section["levels"]["base"]
        require(np.allclose(_level(old), _level(new), rtol=0, atol=TOL), "B changed")
        results[k] = section
    contrasts = results["all"]["contrasts"]
    wins = [k for k in CONTROLS if contrasts[k]["band95"][0] > 0]
    return dict(results=results, criteria=dict(positive_lower=wins, all_three=len(wins) == 3),
                bootstrap=dict(seed=42, draws=DRAWS, clusters=20, per_language=10),
                activity=dict(all=activity(items), english=activity(items[:20]),
                              chinese=activity(items[20:])),
                max_error=max(r[3] for r in items),
                max_excess={k: float(np.max(x[:, i] - x[:, 0]))
                            for i, k in enumerate(NAMES) if i})
