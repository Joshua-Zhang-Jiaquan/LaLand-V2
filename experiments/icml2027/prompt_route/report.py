"""Conditional paired comparisons for choosing one page from the prompt."""

from confirmation_training.binding import bind
from crossed_history.report import _table
from interrupted import report as base
from short_report_262 import require
from vote_state import DRAWS, SEED, stats

__all__ = ("LEVELS", "DIFFS", "decisions", "summarize", "validate", "render")

LEVELS = ("prompt", "recent", "removed", "exchange", "rotate", "wrong", "flat",
          "selected", "fixed", "posterior", "global", "alone", "native")
DIFFS = tuple((name, "prompt") for name in LEVELS[1:])
_MARGIN = .005


def decisions(splits):
    """Use unrounded results in both splits. Weighting and updating are diagnostics."""
    require(len(splits) == 2, "expected two split summaries")

    def clears(name, floor=0.):
        for part in splits:
            e = part["effects"][name]
            if not (e["scale"] > 0. and e["band"][0] > floor and e["trimmed"] > floor):
                return False
        return True

    distance = all(map(clears, ("recent", "removed", "exchange")))
    binding = distance and clears("rotate") and clears("wrong")
    retention = clears("posterior", -_MARGIN)
    return dict(distance=distance, binding=binding, retention=retention,
                advance=binding and retention and clears("global"),
                weighting=clears("flat"), update=clears("fixed") and clears("selected"))


# The earlier report already preserves adjacent partners, domain order and
# overlap counts. Bind the new family at each use, including the shape of the
# resampling matrices. Leave the earlier report and its module globals intact.
_contrasts = bind(base._contrasts, DIFFS=DIFFS, _draws=bind(stats._draws, DIFFS=DIFFS))
_part = bind(base._summarize, LEVELS=LEVELS, DIFFS=DIFFS, _contrasts=_contrasts)
_verify = bind(base._verify_part, LEVELS=LEVELS, DIFFS=DIFFS)
_validate = bind(base.validate, _verify_part=_verify, decisions=decisions)
_reduce = bind(base.summarize, LEVELS=LEVELS, _summarize=_part,
               decisions=decisions, validate=_validate)
_domain_tables = bind(base._domain_tables, LEVELS=LEVELS, DIFFS=DIFFS)


def summarize(losses, splits, flags):
    """Reduce 240 by 13 FP64 mean losses in the original interrupted history order.

    Each split label and overlap flag applies to both directions of one pair.
    The caller verifies recipient identities, assignments and filler provenance.
    """
    return _reduce(losses, splits, flags)


def validate(s):
    """Reconcile pooled levels, split contrasts, overlap sensitivity and decisions."""
    return _validate(s)


def _split_table(out, part):
    rows = []
    for name, _ in DIFFS:
        e = part["effects"][name]
        label = name + " − prompt" + (" †" if e["scale"] == 0. else "")
        rows.append((label, base._gain(e["mean"]), base._interval(e["band"]),
                     base._interval(e["pointwise"]), base._counts(e), e["removed"],
                     base._gain(e["trimmed"]), base._gain(e["unflagged"])))
    _table(out, ("Contrast", "Gain", "Joint 97.5%", "Pointwise 95%", "Wins / losses / ties",
                 "Removed", "Trimmed gain", "Unflagged"), rows)


def render(s):
    """Show both conditional families and descriptive pooled results in Markdown."""
    validate(s)
    out = [
        "# Choosing one page from the prompt", "",
        "Each of 240 development histories has an original page and 22 same-domain "
        "distractors of 12,288 tokens each. The final 4,096 tokens bring this constructed "
        "history to 286,720 lexical positions. F2 at step 11,778 uses the same 4K neural "
        "window throughout. All readers score the final 256 supplied tokens. Gains are "
        "comparator minus prompt loss in nats per target. Positive gains favor prompt.", "",
        "Prompt chooses once using only the 3,840 accepted prompt tokens. It compares "
        "binary token presence by cosine similarity with inverse frequency weights. "
        "A zero maximum or any tie for first place falls back to calibrated recent. "
        "Otherwise prompt gives equal prior weight to recent and a calibrated reader "
        "combining the chosen page with recent text. Each observed target updates the "
        "Bayesian mixture for the next prediction.", "",
        "Removed leaves an empty synopsis in the original slot and chooses again. "
        "Exchange substitutes the reciprocal partner’s page and chooses again. Rotate "
        "shifts only the original page’s successors by half a page, preserving its keys. "
        "Wrong advances the chosen index by 11 modulo 23. Flat uses unweighted cosine. "
        "Selected uses the chosen expert alone. Fixed keeps the outer weights at 1/2.", "",
        "Posterior starts with weight 1/2 on recent and 1/46 on each of the 23 page "
        "experts. Global keeps the latest four matches in a merged index. Alone uses "
        "the original page expert. Native uses the frozen neural forecast.", "",
        "## Development decisions", "",
        "A gain requires positive bootstrap scale, a positive joint lower limit and a "
        "positive trimmed mean in both splits. Retention requires positive scale and "
        f"both estimates strictly above −{_MARGIN:.3f} against posterior in each split. "
        "All checks use unrounded values. Weighting and update are separate diagnostics.", "",
    ]
    rules = (("distance", "Gains over recent, removed and exchange"),
             ("binding", "Distance and gains over rotate and wrong"),
             ("retention", "Posterior comparison clears the retention margin"),
             ("advance", "Binding, retention and a gain over global"),
             ("weighting", "Gain over flat"),
             ("update", "Gains over fixed and selected"))
    _table(out, ("Criterion", "Requirements in both splits", "Result"),
           ((name.title(), rule, "Passed" if s["decisions"][name] else "Did not pass")
            for name, rule in rules))
    out.extend([
        "The splits condition on the frozen donor bank and do not provide independent "
        "replications. Each split has 15 reciprocal pairs per domain. We average the two "
        f"directions before resampling. All {len(DIFFS)} comparisons share {DRAWS:,} draws "
        f"of pairs within domains (PCG64 seed {SEED}). Joint limits use the 97.5th "
        "percentile of the maximum absolute standardized deviation within each split. "
        "Pointwise limits use the 2.5th and 97.5th percentiles. A dagger marks zero scale.", "",
        "Absolute pair gains at most 10⁻¹² count as ties. Trimming drops up to three "
        "pairs with the largest positive gains. The unflagged mean separately averages "
        "all pairs without filler overlap equally, with no trimming. A dash means none "
        "remain. This sensitivity check does not enter the decisions.", "",
    ])
    for part in s["splits"]:
        out.extend([f'## Split {part["split"]}', "",
                    f'The critical value is {part["critical"]:.7f}. '
                    f'{part["flagged"]} of 60 pairs overlap fillers.', ""])
        _split_table(out, part)
        _domain_tables(out, part)
    out.extend(["## All 240 histories, descriptive only", "",
                f'{s["flagged"]} of 120 pairs overlap fillers. These pooled estimates do '
                "not enter any decision.", ""])
    rows = []
    for name, _ in DIFFS:
        e = s["effects"][name]
        rows.append((name, base._gain(e["mean"]), base._counts(e), base._gain(e["unflagged"])))
    _table(out, ("Comparator", "Gain", "Wins / losses / ties", "Unflagged"), rows)
    _domain_tables(out, s)
    out.extend(["These constructed histories cannot establish performance on natural long "
                "documents, neural memory at this length or a speedup.", ""])
    return "\n".join(out)
