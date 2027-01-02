"""Aggregate-only development comparisons for the recurrent reranker."""

from hashlib import sha256
import json
from math import isclose, isfinite

import numpy as np

from width_trial import _bootstrap, _check, _DOMAINS, _DRAWS, _keys, _matrix, _SEED

__all__ = ["summarize", "render"]
_ARMS = tuple("SRXOFUAB")
_PAIRS = ("SO", "SF", "SU", "OF", "OU", "FU", "AU", "BU", "RU", "XU")
_PRIORITY = ("S->U", "O->U", "F->U", "B->U", "A->U")
_META = dict(documents=64, targets=16384, seed=_SEED, draws=_DRAWS)
_COUNTS = ("wins", "ties", "losses")
_VERSION = "MAIN-COMPETITION"


def _panel(values, dtype):
    _keys(values, _ARMS)
    _check(not any(np.ma.isMaskedArray(values[a]) for a in _ARMS), "incomplete panel")
    return {a: np.ascontiguousarray(_matrix(values[a], dtype)) for a in _ARMS}


def _level(loss, hit):
    return dict(documents=len(loss), targets=int(loss.size), nll=float(loss.mean()),
                hits=int(hit.sum()), hit_rate=float(hit.mean()))


def _counts(doc, changes):
    result = dict(wins=int((doc > 0).sum()), ties=int((doc == 0).sum()),
                  losses=int((doc < 0).sum()))
    if changes is not None:
        result["transitions"] = dict(gains=int((changes > 0).sum()),
                                     losses=int((changes < 0).sum()))
    return result


def _family(values, *, hits):
    # Subtract before averaging so each displacement refers to the same target.
    diffs = [np.subtract(values[b], values[a], dtype=np.int8) if hits
             else values[a] - values[b] for a, b in _PAIRS]
    docs = np.column_stack([v.mean(axis=1) for v in diffs])
    critical, rows = _bootstrap(docs, len(_PAIRS))
    for (a, b), doc, changes, row in zip(_PAIRS, docs.T, diffs, rows, strict=True):
        row.update(left=a, right=b, label=f"{a}->{b}", **_counts(doc, changes if hits else None))
        row["by_domain"] = {d: _counts(doc[i::4], changes[i::4] if hits else None)
                            for i, d in enumerate(_DOMAINS)}
    return dict(**_META, critical=critical, effects=rows)


def _decide(loss, hit):
    material = {
        x["label"]: (not x["descriptive"] and x["mean"] >= .01 and x["simultaneous"][0] > 0
                     and (y["descriptive"] or y["simultaneous"][1] >= 0))
        for x, y in zip(loss["effects"], hit["effects"], strict=True)
    }
    decisions = dict(refresh_priority=all(material[p] for p in _PRIORITY),
                     one_step_fallback=material["S->O"], fixed_pool_over_S=material["S->F"],
                     refresh_over_R=material["R->U"])
    return material, decisions


def _digest(summary):
    """Detect accidental changes including edits to pointwise limits. Keep the pin separately."""
    body = {k: v for k, v in summary.items() if k != "sha256"}
    return sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def summarize(loss, hit):
    """Reduce aligned (64, 256) FP64 nats and Boolean hits for S, R, X, O, F, U, A, B.

    Rows cycle through English, Chinese, math and QA. The caller verifies document and
    target alignment across arms before reduction. No identifiers or individual rows survive.
    """
    nll, top = _panel(loss, np.float64), _panel(hit, np.bool_)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            readers = {}
            for k in _ARMS:
                row = _level(nll[k], top[k])
                row["domains"] = {d: _level(nll[k][i::4], top[k][i::4])
                                  for i, d in enumerate(_DOMAINS)}
                readers[k] = row
            # Each metric uses the same paired draws and its own ten-contrast maximum.
            losses, hits = _family(nll, hits=False), _family(top, hits=True)
    except FloatingPointError as error:
        raise ValueError("unrepresentable aggregate") from error
    material, decisions = _decide(losses, hits)
    result = dict(protocol=_VERSION, readers=readers, loss=losses, hit=hits,
                  material=material, decisions=decisions)
    result["sha256"] = _digest(result)
    _validate(result)
    return result


def _count(x, maximum):
    _check(type(x) is int and 0 <= x <= maximum, "invalid count")
    return x


def _number(x):
    return type(x) is float and isfinite(x)


def _validate_levels(readers):
    _keys(readers, _ARMS)
    for row in readers.values():
        _keys(row["domains"], _DOMAINS)
        for d in (None, *_DOMAINS):
            v, n = (row, 64) if d is None else (row["domains"][d], 16)
            keys = ("documents", "targets", "nll", "hits", "hit_rate")
            _keys(v, (*keys, "domains") if d is None else keys)
            _check(v["documents"] == n and v["targets"] == 256*n and _number(v["nll"])
                   and v["nll"] >= 0 and _number(v["hit_rate"])
                   and _count(v["hits"], 256*n) == v["hit_rate"] * (256*n),
                   "invalid reader result")
        parts = row["domains"].values()
        _check(sum(v["hits"] for v in parts) == row["hits"]
               and isclose(sum(v["nll"]/4 for v in parts), row["nll"], rel_tol=2e-13,
                           abs_tol=1e-14), "unbalanced domains")


def _validate_pair(row, before, after, hits):
    _keys(row["domains"], _DOMAINS)
    _keys(row["by_domain"], _DOMAINS)
    for d in (None, *_DOMAINS):
        u, v = (before, after) if d is None else (before["domains"][d], after["domains"][d])
        mean = row["mean"] if d is None else row["domains"][d]
        counts = row if d is None else row["by_domain"][d]
        n = u["documents"]
        _check(_number(mean) and sum(_count(counts[k], n) for k in _COUNTS) == n,
               "invalid document votes")
        if d is not None:
            _keys(counts, (*_COUNTS, "transitions") if hits else _COUNTS)
        _check((mean <= 0 or counts["wins"]) and (mean >= 0 or counts["losses"]),
               "mean direction contradicts the votes")
        if hits:
            turns = counts["transitions"]
            _keys(turns, ("gains", "losses"))
            gain = _count(turns["gains"], u["targets"] - u["hits"])
            lost = _count(turns["losses"], u["hits"])
            _check(gain - lost == v["hits"] - u["hits"] == mean*u["targets"]
                   and gain >= counts["wins"] and lost >= counts["losses"],
                   "inconsistent hit transitions")
        else:
            scale = max(1., u["nll"], v["nll"])
            _check(abs(mean - (u["nll"] - v["nll"])) <= 2e-13*scale,
                   "inconsistent loss gain")
    parts = row["by_domain"].values()
    _check(all(row[k] == sum(p[k] for p in parts) for k in _COUNTS), "document totals disagree")
    if hits:
        _check(all(row["transitions"][k] == sum(p["transitions"][k] for p in parts)
                   for k in ("gains", "losses")), "transition totals disagree")


def _validate_family(family, readers, *, hits):
    _keys(family, (*_META, "effects", "critical"))
    effects, critical = family["effects"], family["critical"]
    _check(all(type(family[k]) is int and family[k] == v for k, v in _META.items())
           and type(effects) is list and len(effects) == len(_PAIRS), "wrong family")
    fixed = all(r["descriptive"] for r in effects)
    _check(critical is None if fixed else _number(critical) and critical >= 0,
           "invalid critical value")
    for (a, b), r in zip(_PAIRS, effects, strict=True):
        keys = ("left", "right", "label", "mean", "domains", "sd", "pointwise", "simultaneous",
                "descriptive", "by_domain", *_COUNTS)
        _keys(r, (*keys, "transitions") if hits else keys)
        _check((r["left"], r["right"], r["label"]) == (a, b, f"{a}->{b}"), "wrong contrast")
        _check(_number(r["sd"]) and r["sd"] >= 0 and r["descriptive"] is (r["sd"] == 0),
               "invalid descriptive status")
        _validate_pair(r, readers[a], readers[b], hits)
        for field in ("simultaneous", "pointwise"):
            pair = r[field]
            _check(type(pair) is list and len(pair) == 2 and all(map(_number, pair))
                   and pair[0] <= pair[1], "invalid interval")
        half = 0. if r["descriptive"] else critical*r["sd"]
        # A numerically unresolved SD can also mark a contrast descriptive.
        _check(r["simultaneous"] == [r["mean"] - half, r["mean"] + half],
               "inconsistent interval")


def _validate(summary):
    _keys(summary, ("protocol", "sha256", "readers", "loss", "hit", "material", "decisions"))
    _check(summary["protocol"] == _VERSION and summary["sha256"] == _digest(summary),
           "aggregate digest changed")
    _validate_levels(summary["readers"])
    for k in ("loss", "hit"):
        _validate_family(summary[k], summary["readers"], hits=k == "hit")
    for name, expected in zip(("material", "decisions"), _decide(summary["loss"], summary["hit"])):
        _keys(summary[name], expected)
        _check(all(summary[name][k] is v for k, v in expected.items()), "incorrect decision")


def _wl(r):
    return " / ".join(str(r[k]) for k in _COUNTS)


def _turns(r):
    t = r["transitions"]
    return f'{t["gains"]:,} / {t["losses"]:,}'


def _table(out, columns, rows):
    for r in (columns, ["---"] * len(columns), *rows):
        out.append("| " + " | ".join(map(str, r)) + " |")
    out.append("")


def render(summary):
    """Validate and render only aggregate fields. A self-digest cannot verify data provenance."""
    try:
        _validate(summary)
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("malformed aggregate") from error
    out = [
        "# MAIN-COMPETITION recurrent reranker", "",
        "Every arm scores 256 targets on each of 64 development documents. Each of the "
        "four domains contributes 16 documents and 4,096 targets to the 16,384-target total.", "",
        "S uses the earlier bounded search with 64 postings. R uses the earlier corrected "
        "search with 96 postings. X is the full contextual reader. O reranks once. F reranks "
        "twice in a fixed pool. U refreshes the pool for its second update. A uses U's weights "
        "for one step. B uses U's weights and keeps the first pool at the second update.", "",
        "## Reader levels", "",
        "Loss is in nats per target. Hit rates and hit changes use fractions. Each domain "
        "cell gives the loss, hit count and hit rate.", "",
    ]

    def level(r):
        return f'{r["nll"]:.6f} / {r["hits"]:,} / {r["hit_rate"]:.6f}'

    _table(out, ("Arm", "NLL", "Hits", "Hit rate", *_DOMAINS), (
        (a, f'{r["nll"]:.6f}', f'{r["hits"]:,}', f'{r["hit_rate"]:.6f}',
         *(level(r["domains"][d]) for d in _DOMAINS))
        for a in _ARMS for r in [summary["readers"][a]]))
    out.extend([
        "## Paired gains", "",
        "Positive values favor the second arm. Loss gain subtracts the second loss from the "
        "first. Hit gain subtracts the first hit fraction from the second. Wins, ties and "
        "losses compare document means. Hit gains and losses count individual target changes.", "",
        "Each family of ten contrasts uses the same 20,000 paired document draws within "
        "domains with PCG64 seed 177313. Each metric has its own simultaneous 95% band. "
        "Contrasts fixed within every domain are descriptive.", "",
    ])
    for name, heading in (("loss", "Loss in nats"), ("hit", "Hit fraction")):
        family = summary[name]
        critical = family["critical"]
        cv = "undefined because all contrasts are descriptive" if critical is None else f"{critical:.6f}"
        out.extend([f"### {heading}", "", f"The simultaneous critical value is {cv}.", ""])
        extra = ("Hit gains / losses",) if name == "hit" else ("Material gain",)
        rows = []
        for r in family["effects"]:
            lo, hi = r["simultaneous"]
            band = "Descriptive" if r["descriptive"] else f"[{lo:+.6f}, {hi:+.6f}]"
            detail = _turns(r) if name == "hit" else (
                "yes" if summary["material"][r["label"]] else "no")
            rows.append((r["label"], f'{r["mean"]:+.6f}', band, _wl(r), detail,
                         *(f'{r["domains"][d]:+.6f}' for d in _DOMAINS)))
        _table(out, ("Pair", "Mean", "Simultaneous 95%", "Wins / ties / losses", *extra,
                     *_DOMAINS), rows)
    out.extend([
        "## Development decisions", "",
        "A material gain requires a mean loss reduction of at least 0.01 nat, an informative "
        "loss contrast with a simultaneous lower limit above zero, and no resolved hit harm. "
        "A hit upper limit below zero blocks the gain unless the hit contrast is descriptive. "
        "Descriptive results alone cannot establish a benefit. Decisions use unrounded values.", "",
    ])
    rules = (("refresh_priority", "Prioritize refresh", ", ".join(_PRIORITY)),
             ("one_step_fallback", "One-step fallback eligible", "S->O"),
             ("fixed_pool_over_S", "Fixed pool over S", "S->F"),
             ("refresh_over_R", "Refresh over R", "R->U"))
    _table(out, ("Decision", "Required material gains", "Met"), (
        (title, pairs, "yes" if summary["decisions"][k] else "no") for k, title, pairs in rules))
    out.append("The intervals describe document variation on this development panel. "
               "This screen cannot establish equivalence, generalization across training seeds "
               "or a serving cost advantage.")
    return "\n".join(out) + "\n"
