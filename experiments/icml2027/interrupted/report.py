"""Split-conditional paired inference for constructed interruptions."""

from math import fsum

import numpy as np

from confirmation_training.binding import bind
from crossed_history.report import _table
from passage_read import report as passage
from region_trust.report import _parts, _signs
from short_report_262 import at_most, count, interval, keys, near, number, require
from vote_state import DOMAINS, DRAWS, SEED, stats

__all__ = ("LEVELS", "DIFFS", "decisions", "summarize", "validate", "render")

LEVELS = ("posterior", "recent", "removed", "exchange", "rotate", "pooled", "fixed",
          "global", "alone", "native")
DIFFS = tuple((left, "posterior") for left in LEVELS[1:])
_SIGNS = ("better", "worse", "ties")
_FIELDS = ("mean", "by_domain", "unflagged", *_SIGNS)
_LIMITS = ("scale", "band", "pointwise", "removed", "trimmed")


def decisions(splits):
    """Require each successive comparison to clear both conditional families."""
    def positive(key):
        for split in splits:
            e = split["effects"][key]
            if not (e["scale"] > 0. and e["band"][0] > 0. and e["trimmed"] > 0.):
                return False
        return True

    require(len(splits) == 2, "expected two split summaries")
    distance = all(map(positive, ("recent", "removed", "exchange")))
    mechanism = distance and positive("rotate") and positive("pooled")
    return dict(distance=distance, mechanism=mechanism, advance=mechanism and positive("global"))


# The earlier paired reducer uses the same strata and quantile. It makes one
# frequency and one direct-index reduction. Only the joint result across
# both splits can support a decision, so suppress the earlier per-panel rule.
_contrasts = bind(passage._contrasts, DIFFS=DIFFS, _draws=bind(stats._draws, DIFFS=DIFFS),
                  decisions=lambda _: {})


def _summarize(x, flags, split=None):
    levels = {name: stats._level(x[:, j].copy(), DOMAINS) for j, name in enumerate(LEVELS)}
    delta = x[:, 1:] - x[:, :1]
    pairs = delta.reshape(-1, 2, len(DIFFS)).mean(axis=1)
    if split is None:
        effects = {}
        for j, (key, _) in enumerate(DIFFS):
            v = pairs[:, j]
            good, bad = int(np.sum(v > 1.e-12)), int(np.sum(v < -1.e-12))
            effects[key] = dict(stats._level(v, DOMAINS), better=good, worse=bad,
                                ties=len(v) - good - bad)
        s = dict(effects=effects)
    else:
        s = _contrasts(delta, DOMAINS)
        del s["decisions"]
        s["split"] = split
    retained = pairs[~flags]
    for j, (name, _) in enumerate(DIFFS):
        s["effects"][name]["unflagged"] = float(retained[:, j].mean()) if len(retained) else None
    return dict(s, levels=levels, flagged=int(flags.sum()))


def summarize(losses, splits, flags):
    """Reduce ten FP64 mean losses per recipient in contiguous domain blocks.

    Both tuples index adjacent reciprocal pairs. Filtering preserves the original
    order inside each domain. The caller authenticates that order and the fillers.
    """
    require(type(losses) is np.ndarray and losses.shape == (240, len(LEVELS))
            and losses.dtype == np.float64 and np.isfinite(losses).all()
            and losses.min() >= 0. and losses.max() <= 1.e40, "invalid history losses")
    require(type(splits) is tuple and len(splits) == 120
            and all(type(x) is int and x in (0, 1) for x in splits), "invalid pair splits")
    require(type(flags) is tuple and len(flags) == 120 and all(type(x) is bool for x in flags),
            "invalid overlap indicators")
    labels, overlaps = np.asarray(splits), np.asarray(flags)
    require((labels.reshape(4, 30).sum(1) == 15).all(), "wrong split counts within a domain")
    parts = []
    for i in (0, 1):
        keep = labels == i
        parts.append(_summarize(losses[np.repeat(keep, 2)], overlaps[keep], i))
    whole = _summarize(losses, overlaps)
    return validate(dict(whole, splits=parts, decisions=decisions(parts)))


def _verify_part(s, split=None):
    """Validate the split-specific bands and the common descriptive statistics."""
    n = 120 if split is None else 60
    common = ("levels", "effects", "flagged")
    if split is None:
        keys(s, (*common, "splits", "decisions"))
    else:
        keys(s, (*common, "split", "critical", "resample_error"))
        require(count(s["split"], 1) == split, "changed split order")
        require(number(s["resample_error"], 0.) < 1.e-12, "bootstrap reductions disagree")
        critical = number(s["critical"], 0.)
    flagged = count(s["flagged"], n)
    keys(s["levels"], LEVELS)
    values = {}
    for name, level in s["levels"].items():
        keys(level, ("mean", "by_domain"))
        values[name] = _parts(level, DOMAINS, 0.)

    effects = s["effects"]
    keys(effects, LEVELS[1:])
    for a, b in DIFFS:
        e = effects[a]
        keys(e, _FIELDS if split is None else (*_FIELDS, *_LIMITS))
        for left, right, gain in zip(values[a], values[b], _parts(e, DOMAINS), strict=True):
            require(near(left - right, gain), "incorrect loss contrast")
        require(sum(count(e[k], n) for k in _SIGNS) == n, "incorrect pair count")
        kept = n - flagged
        if kept:
            u = number(e["unflagged"])
            # The retained pairs cannot contribute more than all nonnegative
            # comparator losses, or less than minus all posterior losses.
            at_most(kept * u, n * values[a][0])
            at_most(-kept * u, n * values[b][0])
            # Averaging many exact ties can round a few ulps outside the threshold.
            limit = 1.e-12 + 1.e-24
            require((flagged or near(u, e["mean"])) and (e["better"] or u <= limit)
                    and (e["worse"] or u >= -limit), "invalid unflagged mean")
        else:
            require(e["unflagged"] is None, "expected an empty overlap sensitivity")
        if split is None:
            continue
        _signs(e, n, values[a][0])
        scale, mu = number(e["scale"], 0.), e["mean"]
        radius = critical * scale
        require((scale == 0. or scale > 1.e-15)
                and interval(e["band"]) == [mu - radius, mu + radius], "incorrect joint limits")
        lo, hi = interval(e["pointwise"])
        at_most(mu - radius, lo)
        at_most(hi, mu + radius)
    if split is not None:
        require((critical > 0.) == any(row["scale"] > 0. for row in effects.values()),
                "invalid critical value")


def validate(s):
    """Return s after reconciling the 120 pairs, both splits and all three decisions."""
    _verify_part(s)
    parts = s["splits"]
    require(type(parts) is list and len(parts) == 2, "missing paired split")
    for i, part in enumerate(parts):
        _verify_part(part, i)
    require(s["flagged"] == sum(p["flagged"] for p in parts), "incorrect flagged count")
    for field in ("levels", "effects"):
        for name, row in s[field].items():
            a, b = (p[field][name] for p in parts)
            for overall, x, y in zip(*(_parts(r, DOMAINS) for r in (row, a, b)), strict=True):
                require(near(overall, (x + y) / 2.), "split means disagree")
            if field == "effects":
                require(all(row[k] == a[k] + b[k] for k in _SIGNS), "split signs disagree")
                remaining = 120 - s["flagged"]
                if remaining:
                    total = fsum((60 - p["flagged"]) * p[field][name]["unflagged"]
                                 for p in parts if p["flagged"] < 60)
                    require(near(total / remaining, row["unflagged"]), "sensitivity means disagree")
    expected = decisions(parts)
    keys(s["decisions"], expected)
    require(all(s["decisions"][k] is v for k, v in expected.items()), "incorrect decisions")
    return s


def _gain(value):
    return "—" if value is None else f"{value:+.7f}"


def _interval(pair):
    return f"[{_gain(pair[0])}, {_gain(pair[1])}]"


def _counts(e):
    return f'{e["better"]} / {e["worse"]} / {e["ties"]}'


def _domain_tables(out, part):
    labels = ("English", "Chinese", "Math", "QA")
    out.extend(["### Gain by domain", ""])
    _table(out, ("Comparator", *labels),
           ((k, *(_gain(part["effects"][k]["by_domain"][d]) for d in DOMAINS)) for k, _ in DIFFS))
    out.extend(["### Mean negative log likelihood", ""])
    _table(out, ("Reader", "Overall", *labels),
           ((k, *(f"{v:.7f}" for v in _parts(part["levels"][k], DOMAINS))) for k in LEVELS))


def render(s):
    """Render split-specific uncertainty, controls and descriptive pooled means."""
    validate(s)
    out = [
        "# Reading across a constructed interruption", "",
        "Each of 240 ordinary development histories supplies one opening of 12,288 tokens. "
        "We insert 22 same-domain distractors of that length before the final 4,096 tokens, "
        "giving 286,720 lexical positions. F2 at step 11,778 keeps the same 4K neural window. "
        "All readers score the final 256 supplied tokens. Gains are comparator minus posterior "
        "loss in nats per target. Positive gains favor the posterior.", "",
        "The posterior starts with weight 1/2 on the calibrated recent reader and 1/46 on "
        "each of 23 calibrated readers that combine one opening with the recent text. "
        "Each observed target updates the weights for the next prediction. Removed replaces "
        "the first expert with a duplicate of the recent reader. Exchange gives the first "
        "expert the partner’s opening. Rotate shifts the first "
        "opening’s values. Pooled first averages the 23 experts uniformly, then adapts one "
        "weight against recent. Fixed leaves the outer weights unchanged. Global keeps the "
        "latest four matches in a merged index. Alone uses only the first expert. Native "
        "uses the frozen neural forecast.", "",
        "## Development decisions", "",
        "Each required gain must have positive bootstrap scale, a strictly positive joint "
        "lower limit and a positive trimmed mean in both splits. We use unrounded values. "
        "Fixed, alone and native are diagnostic. The estimates condition on the frozen "
        "donor bank. The splits do not provide independent replications.", "",
    ]
    rules = (("distance", "Gains over recent, removed and exchange"),
             ("mechanism", "Distance and gains over rotate and pooled"),
             ("advance", "Mechanism and a gain over global"))
    _table(out, ("Criterion", "Requirements in both splits", "Result"),
           ((name.title(), rule, "Passed" if s["decisions"][name] else "Did not pass")
            for name, rule in rules))
    out.extend([
        "Each split contains 60 reciprocal pairs, 15 per domain. Both directions of a pair "
        f"are averaged before resampling. All nine contrasts share {DRAWS:,} draws of pairs "
        f"within domains (PCG64 seed {SEED}). The joint limits use the 97.5th percentile of the "
        "maximum absolute standardized deviation within each split. Pointwise limits use "
        "the 2.5th and 97.5th percentiles. A dagger marks zero scale.", "",
        "Absolute gains at most 10⁻¹² count as ties. Trimming drops up to three pairs with "
        "the largest positive gains in each comparison. The unflagged column separately "
        "averages all pairs without filler overlap, with equal pair weights and no trimming. "
        "A dash means none remain. This sensitivity check does not affect decisions.", "",
    ])
    for p in s["splits"]:
        out.extend([f'## Split {p["split"]}', "",
                    f'The critical value is {p["critical"]:.7f}. '
                    f'{p["flagged"]} of 60 pairs overlap fillers.', ""])
        rows = []
        for key, _ in DIFFS:
            e = p["effects"][key]
            label = key + " − posterior" + (" †" if e["scale"] == 0. else "")
            rows.append((label, _gain(e["mean"]), _interval(e["band"]), _interval(e["pointwise"]),
                         _counts(e), e["removed"], _gain(e["trimmed"]), _gain(e["unflagged"])))
        _table(out, ("Contrast", "Gain", "Joint 97.5%", "Pointwise 95%", "Wins / losses / ties",
                     "Removed", "Trimmed gain", "Unflagged"), rows)
        _domain_tables(out, p)
    out.extend(["## All 240 histories, descriptive only", "",
                f'{s["flagged"]} of 120 pairs overlap fillers. These pooled numbers do not '
                "enter any decision.", ""])
    rows = []
    for key, _ in DIFFS:
        e = s["effects"][key]
        rows.append((key, _gain(e["mean"]), _counts(e), _gain(e["unflagged"])))
    _table(out, ("Comparator", "Gain", "Wins / losses / ties", "Unflagged"), rows)
    _domain_tables(out, s)
    out.extend(["These constructed histories cannot establish performance on natural long "
                "documents, neural memory at this length or a speedup.", ""])
    return "\n".join(out)
