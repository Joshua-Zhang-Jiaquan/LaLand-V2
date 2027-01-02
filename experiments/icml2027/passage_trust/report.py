"""Paired comparisons of guarded passage retrieval on two development panels."""

from confirmation_training.binding import bind
from crossed_history.report import _table
from passage_read import report as base
from region_trust.report import _parts, _scope
from vote_state import DRAWS, SCOPES, SEED, stats

__all__ = ("LEVELS", "DIFFS", "decisions", "summarize", "validate", "render")

LEVELS = ("guard", "safe", "rotate", "donor", "recent", "exchange", "native",
          "flat", "read", "plain", "all", "prefix", "prior")
DIFFS = tuple((name, "guard") for name in LEVELS[1:])


def decisions(effects):
    """Use unrounded estimates. Shield and budget are separate diagnostics."""
    def clears(name, limit=0.):
        e = effects[name]
        return e["scale"] > 0. and e["band"][0] > limit and e["trimmed"] > limit

    association = (all(clears(k) for k in ("safe", "rotate", "donor"))
                   and effects["safe"]["mean"] >= .002)
    distance = clears("recent") and clears("exchange")
    retain = clears("read", -.002) and clears("flat", -.002)
    return dict(association=association, distance=distance, retain=retain,
                advance=association and distance and retain,
                shield=clears("plain"), budget=clears("all"))


# Bind the same twelve columns at both reduction stages. Each panel has one
# shared set of draws and its own maximum standardized deviation.
_contrasts = bind(base._contrasts, DIFFS=DIFFS, decisions=decisions,
                  _draws=bind(stats._draws, DIFFS=DIFFS))
_validate = bind(base.validate, LEVELS=LEVELS, DIFFS=DIFFS, decisions=decisions)
_summarize = bind(base.summarize, LEVELS=LEVELS, DIFFS=DIFFS,
                  _contrasts=_contrasts, validate=_validate)


def summarize(panel, rows):
    """Reduce thirteen losses per history, with adjacent partners in each domain.

    The caller authenticates history order and checks the retrieval and stopping rules.
    """
    return _summarize(panel, rows)


def validate(panel, s):
    """Check levels, paired signs, trimming, family limits and decision consistency."""
    return _validate(panel, s)


def render(panel, s):
    """Render only aggregate development estimates in the registered order."""
    validate(panel, s)
    n, groups = _scope(panel)
    effects = s["effects"]

    def contrast(name):
        return f"{name} − guard" + (" †" if effects[name]["scale"] == 0. else "")

    def span(bounds):
        return f"[{bounds[0]:+.7f}, {bounds[1]:+.7f}]"

    lines = [
        f"# Guarded passage reads on {panel} histories", "",
        f"The {2*n} histories of {SCOPES[panel][0]:,} tokens form {n} reciprocal pairs, "
        f"{n // len(groups)} per domain. F2 at step 11,778 uses a 4K neural window for "
        "the final 256 predictions. Each gain averages both directions of a pair. "
        "Positive gains in nats per target favor `guard`.", "",
        "`guard` mixes an equal-weight passage histogram into the native part of `safe` "
        "and preserves the sparse increments. If the worst-case cumulative excess loss "
        "relative to `safe` would exceed log 2, it uses `safe` for that prediction and "
        "the rest of the suffix.", "",
        "`rotate` shifts values by half the opening blocks. `donor` takes the retrieval "
        "opening from the partner. `exchange` also changes the opening used by `safe`. "
        "Each runs its own guard. `recent` uses the cropped calibrated reader and "
        "`native` uses the base model.", "",
        "The earlier readers `read` and `flat` use retrieval scores and equal weights, "
        "respectively. `plain` applies the same stop rule while mixing the whole distribution. "
        "`all` preserves the sparse increments without stopping. `prefix` limits that policy "
        "to the first 41 predictions. `prior` runs throughout and raises the prior probability "
        "of a zero rate from 1/4 to 1/2.", "",
        "## Development decisions", "",
        "A robust gain requires a positive joint lower limit and a positive trimmed gain. "
        "Decisions use unrounded estimates. A dagger marks a zero-scale comparison, "
        "which cannot pass an interval check.", "",
    ]
    rules = (
        ("association", "Robust gains over `safe`, `rotate` and `donor`, mean over `safe` ≥ 0.002"),
        ("distance", "Robust gains over `recent` and `exchange`"),
        ("retain", "Joint lower limit and trimmed gain both > −0.002 against `read` and `flat`"),
        ("advance", "Association, distance and retention all pass"),
        ("shield", "Robust gain over `plain`, diagnostic only"),
        ("budget", "Robust gain over `all`, diagnostic only"),
    )
    _table(lines, ("Criterion", "Requirement", "Result"),
           ((k.title(), rule, "Passed" if s["decisions"][k] else "Did not pass") for k, rule in rules))
    lines.extend(["## Paired loss differences", "",
                  f"All 12 contrasts share {DRAWS:,} draws of pairs within each domain "
                  f"(PCG64 seed {SEED}). The panel’s joint limits use the 97.5th percentile "
                  f"of the maximum absolute standardized deviation, {s['critical']:.7f}. "
                  "Pointwise limits use the 2.5th and 97.5th percentiles.", "",
                  "Wins and losses refer to `guard`. Absolute gains at most 10⁻¹² count as ties. "
                  "Trimming drops the three largest positive pair gains or all positive "
                  "pairs if fewer than three.", ""])
    rows = []
    for name, _ in DIFFS:
        e = effects[name]
        signs = f'{e["better"]} / {e["worse"]} / {e["ties"]}'
        rows.append((contrast(name), f'{e["mean"]:+.7f}', span(e["band"]), span(e["pointwise"]),
                     signs, e["removed"], f'{e["trimmed"]:+.7f}'))
    _table(lines, ("Left − right", "Gain", "Joint 97.5%", "Pointwise 95%", "Wins / losses / ties",
                   "Removed", "Trimmed gain"), rows)
    labels = tuple(k.title() if k != "qa" else "QA" for k in groups)
    lines.extend(["## Paired gains by domain", ""])
    _table(lines, ("Left − right", *labels),
           ((contrast(a), *(f'{effects[a]["by_domain"][k]:+.7f}' for k in groups)) for a, _ in DIFFS))
    lines.extend(["## Negative log likelihood in nats per target", ""])
    _table(lines, ("Reader", "Overall", *labels),
           ((p, *(f"{v:.7f}" for v in _parts(s["levels"][p], groups))) for p in LEVELS))
    lines.extend(["These panels reuse development histories. They cannot establish gains on "
                  "an independent population.", ""])
    return "\n".join(lines)
