"""Post-hoc decomposition of comparator minus posterior loss on repeated runs."""

from math import fsum

import numpy as np

from crossed_history.report import _table
from region_trust.report import _parts
from short_report_262 import at_most, count, keys, near, number, require
from vote_state import DOMAINS, stats

__all__ = ("PATHS", "LABELS", "summarize", "validate", "render")

PATHS = ("recent", "removed", "exchange", "rotate", "pooled", "fixed", "alone")
LABELS = (0, 1, 2, 5, 17, 32)
_NAMES = ("0", "1", "2–4", "5–16", "17–31", "≥32")
_SIGNS = ("better", "ties", "worse")
_TIE = 1.e-12


def _mean(v):
    return float(v.mean()) if v.size else None


def _part(gains, labels, split=None):
    pairs = gains.mean(axis=2).reshape(-1, 2, len(PATHS)).mean(axis=1)
    overlap = (labels == LABELS[-1]).any(axis=1)
    keep = ~overlap.reshape(-1, 2).any(axis=1)
    masks = [labels == k for k in LABELS]
    counts = [int(m.sum()) for m in masks]
    blocks = keep.reshape(len(DOMAINS), -1)
    retained = dict(zip(DOMAINS, blocks.sum(axis=1).tolist(), strict=True))
    effects = {}
    for j, name in enumerate(PATHS):
        v = pairs[:, j]
        positive = v[v > _TIE]
        bad = int(np.sum(v < -_TIE))
        bins = []
        for mask, n in zip(masks, counts, strict=True):
            total = float(gains[:, j][mask].sum())
            bins.append(dict(mean=total/n if n else None, contribution=total/labels.size))
        by_domain = {d: _mean(values[m]) for d, values, m in
                     zip(DOMAINS, v.reshape(blocks.shape), blocks, strict=True)}
        equal = fsum(by_domain.values())/len(DOMAINS) if all(retained.values()) else None
        effects[name] = dict(
            stats._level(v, DOMAINS), better=len(positive), ties=len(v)-len(positive)-bad, worse=bad,
            median=float(np.median(v)), top3=fsum(np.sort(positive)[-3:])/len(v), bins=bins,
            remaining=_mean(v[keep]), remaining_by_domain=by_domain, equal_domain=equal,
        )
    out = dict(counts=counts, overlap_histories=int(overlap.sum()), overlap_pairs=int((~keep).sum()),
               retained=retained, effects=effects)
    if split is not None:
        out["split"] = split
    return out


def summarize(gains, labels, splits):
    """Return pooled aggregates and two split summaries in original pair order.

    Counts and each effect's bins follow LABELS. The caller verifies the history
    identities and derives labels from the opening and the scored suffix.
    """
    require(type(gains) is np.ndarray and gains.shape == (240, len(PATHS), 256)
            and gains.dtype == np.float64 and np.isfinite(gains).all()
            and gains.min() >= -1.e40 and gains.max() <= 1.e40, "invalid token gains")
    require(type(labels) is np.ndarray and labels.shape == (240, 256)
            and labels.dtype == np.uint8 and np.isin(labels, LABELS).all(), "invalid run labels")
    require(type(splits) is tuple and len(splits) == 120
            and all(type(k) is int and k in (0, 1) for k in splits), "invalid pair assignments")
    index = np.asarray(splits)
    require((index.reshape(4, 30).sum(axis=1) == 15).all(), "unbalanced domain splits")
    histories = np.repeat(index, 2)
    parts = [_part(gains[histories == k], labels[histories == k], k) for k in (0, 1)]
    return validate(dict(_part(gains, labels), splits=parts))


def _check_pairs(e, n):
    mean, *domains = _parts(e, DOMAINS)
    good, ties, bad = (count(e[k], n) for k in _SIGNS)
    median, top = number(e["median"]), number(e["top3"], 0.)
    require(good + ties + bad == n, "incorrect pair count")
    # Allow for averaging exact ties at the boundary.
    lo, hi = _TIE - 1.e-24, _TIE + 1.e-24
    for sign, seen in ((1, good), (-1, bad)):
        require(sum(sign * x > hi for x in domains) <= seen, "signs contradict domains")
        require((seen <= n//2 or sign*median >= lo) and (seen >= n//2 or sign*median <= hi),
                "signs contradict median")
    take = min(good, 3)
    require(top >= take*lo/n if good else top == 0., "incorrect positive contribution")
    if good:
        # The best three average at least as much as all positive pairs,
        # and at least as much as any entire domain of 15 or 30 pairs.
        at_most((mean - hi)*take/good, top)
        at_most(3*max(domains)/n, top)
    if not bad:
        at_most(top, mean + hi)


def _check_bins(e, counts):
    bins = e["bins"]
    require(type(bins) is list and len(bins) == len(LABELS), "wrong bin count")
    for b, size in zip(bins, counts, strict=True):
        keys(b, ("mean", "contribution"))
        term = number(b["contribution"])
        if size:
            require(near(term, number(b["mean"])*size/sum(counts)), "bin contribution disagrees")
        else:
            require(b["mean"] is None and term == 0., "invalid empty bin")
    require(near(fsum(b["contribution"] for b in bins), e["mean"]), "bins do not sum to gain")


def _weighted(value, counts, means):
    total = sum(counts)
    if total:
        expected = fsum(c*m for c, m in zip(counts, means, strict=True) if c) / total
        require(near(number(value), expected), "inconsistent retained mean")
    else:
        require(value is None, "expected an empty retained mean")


def _check_part(s, split=None):
    fields = ("counts", "overlap_histories", "overlap_pairs", "retained", "effects")
    keys(s, (*fields, "splits" if split is None else "split"))
    n = 120 if split is None else 60
    if split is not None:
        require(count(s["split"], 1) == split, "wrong split order")
    counts = s["counts"]
    require(type(counts) is list and len(counts) == len(LABELS)
            and sum(count(c, n*512) for c in counts) == n*512, "invalid position counts")
    p = count(s["overlap_pairs"], n)
    h = count(s["overlap_histories"], 2*p)
    require(p <= h <= counts[-1] <= 256*h, "inconsistent long overlaps")
    keys(s["retained"], DOMAINS)
    retained = [count(s["retained"][d], n//4) for d in DOMAINS]
    require(sum(retained) == n - p, "wrong remaining pair counts")
    keys(s["effects"], PATHS)
    for e in s["effects"].values():
        keys(e, ("mean", "by_domain", *_SIGNS, "median", "top3", "bins", "remaining",
                 "remaining_by_domain", "equal_domain"))
        _check_pairs(e, n)
        _check_bins(e, counts)
        by_domain = e["remaining_by_domain"]
        keys(by_domain, DOMAINS)
        for d, size in zip(DOMAINS, retained, strict=True):
            u = by_domain[d]
            if size:
                number(u)
                require((size < n//4 or near(u, e["by_domain"][d]))
                        and (e["better"] or u <= _TIE + 1.e-24)
                        and (e["worse"] or u >= -_TIE - 1.e-24), "impossible retained mean")
            else:
                require(u is None, "expected an empty domain")
        means = [by_domain[d] for d in DOMAINS]
        _weighted(e["remaining"], retained, means)
        if all(retained):
            require(near(number(e["equal_domain"]), fsum(means)/4), "incorrect equal-domain mean")
        else:
            require(e["equal_domain"] is None, "missing domain in equal-domain mean")


def validate(s):
    """Reconcile counts, signed gains and pair sensitivities across both splits."""
    _check_part(s)
    parts = s["splits"]
    require(type(parts) is list and len(parts) == 2, "expected two splits")
    for i, part in enumerate(parts):
        _check_part(part, i)
    for field in ("overlap_histories", "overlap_pairs"):
        require(s[field] == sum(p[field] for p in parts), "split overlaps disagree")
    for i, total in enumerate(s["counts"]):
        require(total == sum(p["counts"][i] for p in parts), "split bins disagree")
    for d in DOMAINS:
        require(s["retained"][d] == sum(p["retained"][d] for p in parts), "split counts disagree")
    for name, row in s["effects"].items():
        a, b = (p["effects"][name] for p in parts)
        require(all(row[k] == a[k] + b[k] for k in _SIGNS), "split signs disagree")
        at_most(min(a["median"], b["median"]), row["median"])
        at_most(row["median"], max(a["median"], b["median"]))
        # The pooled top three include at least as much gain as either
        # split's best three and at most the sum from both sets.
        at_most(max(a["top3"], b["top3"]), 2*row["top3"])
        at_most(2*row["top3"], a["top3"] + b["top3"])
        if row["better"] <= 3:
            require(near(2*row["top3"], a["top3"] + b["top3"]), "lost positive pair gain")
        for d in DOMAINS:
            require(near(row["by_domain"][d], (a["by_domain"][d] + b["by_domain"][d])/2),
                    "split domain gains disagree")
            _weighted(row["remaining_by_domain"][d], [p["retained"][d] for p in parts],
                      [e["remaining_by_domain"][d] for e in (a, b)])
        for z, x, y in zip(row["bins"], a["bins"], b["bins"], strict=True):
            require(near(z["contribution"], (x["contribution"] + y["contribution"])/2),
                    "split contributions disagree")
    return s


def _gain(value):
    return "—" if value is None else f"{value:+.7f}"


def _tables(out, part, title):
    retained = part["retained"]
    n = sum(retained.values()) + part["overlap_pairs"]
    out.extend([
        title, "",
        f'{part["overlap_histories"]} of {2*n} histories contain a match of at least 32 tokens. '
        f'This excludes {part["overlap_pairs"]} of {n} pairs. We retain '
        f'{retained["english"]} English, {retained["chinese"]} Chinese, '
        f'{retained["math"]} math and {retained["qa"]} QA pairs.', "",
    ])
    rows = []
    for k in PATHS:
        e = part["effects"][k]
        signs = " / ".join(str(e[j]) for j in _SIGNS)
        rows.append((k, _gain(e["mean"]), _gain(e["median"]), signs, _gain(e["top3"]),
                     _gain(e["remaining"]), _gain(e["equal_domain"])))
    _table(out, ("Comparator", "Gain", "Pair median", "Positive / tied / negative",
                 "Top three", "Remaining pairs", "Equal domains"), rows)
    for heading, key in (("Mean gain within each bin", "mean"),
                         ("Contribution to overall gain", "contribution")):
        out.extend(["### " + heading, ""])
        rows = [(k, *(_gain(b[key]) for b in part["effects"][k]["bins"])) for k in PATHS]
        if key == "mean":
            rows.insert(0, ("Targets", *(f"{v:,}" for v in part["counts"])))
        _table(out, ("Comparator", *_NAMES), rows)


def render(s):
    """Render descriptive repeat bins, paired signs and exclusion sensitivities."""
    validate(s)
    out = [
        "# Repeated text across a constructed interruption", "",
        "This post-hoc analysis leaves the original interruption decisions unchanged. "
        "In each of 240 development histories, 22 same-domain distractors separate the "
        "opening from the final 4,096 tokens seen by F2 at step 11,778. The two splits "
        "condition on the frozen donor bank and do not provide independent replications. "
        "Gains are comparator minus posterior loss in nats per target. Positive values "
        "favor the posterior.", "",
        "Each of the 256 scored positions belongs to one bin, based on the longest run "
        "through that position shared with the original 12,288-token opening. Runs stay "
        "inside the scored suffix. Zero means the token never occurs in the opening. "
        "These disjoint bins use observed targets and can include later tokens. They serve "
        "only to describe the scores after prediction. Each contribution divides the bin’s "
        "total gain by all scored positions, so each row sums to the overall gain before "
        "rounding. An empty bin contributes zero.", "",
        "We average both directions of each reciprocal pair. Absolute gains at most 10⁻¹² "
        "count as ties. The “Top three” column gives the sum of the three largest positive "
        "pair gains divided by the full pair count. If fewer pairs gain, we use all "
        "positive pairs. The exclusion check removes both partners "
        "when either has a match of at least 32 tokens. The first sensitivity mean weights "
        "each surviving pair equally. The second weights domains equally and requires at "
        "least one surviving pair in every domain. A dash indicates an undefined mean.", "",
    ]
    _tables(out, s, "## All 240 histories")
    for part in s["splits"]:
        _tables(out, part, f'## Split {part["split"]}')
    return "\n".join(out)
