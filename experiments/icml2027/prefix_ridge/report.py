"""Aggregate-only statistics for the MAIN-PREFIX-RIDGE development study."""

from math import fsum, isclose

import numpy as np

from competition_report import (
    _count, _counts, _digest, _level, _number, _table, _turns, _validate_pair, _wl,
)
from width_trial import _bootstrap, _check, _DOMAINS, _DRAWS, _keys, _matrix, _SEED

__all__ = ["ARMS", "PAIRS", "summarize", "validate", "render"]

ARMS = tuple("ODKTEAPX")
PAIRS = ("OD", "OK", "OT", "OE", "DK", "DT", "DE", "KT", "AT", "PT", "TE", "XT")
_META = dict(documents=64, targets=64 * 256, seed=_SEED, draws=_DRAWS)
_RULES = {"T": ("O->T", "D->T", "K->T", "A->T"), "K": ("O->K", "D->K")}
_VERSION = "MAIN-PREFIX-RIDGE"


def _panel(panel, dtype):
    _keys(panel, ARMS)
    _check(not any(np.ma.isMaskedArray(panel[a]) for a in ARMS), "masked input")
    return {a: np.ascontiguousarray(_matrix(panel[a], dtype)) for a in ARMS}


def _family(panel, *, hit):
    # Positive gains favor the right arm. Difference each pair on the same
    # target before computing document means. Signed bytes preserve regressions.
    changes = [np.subtract(panel[b], panel[a], dtype=np.int8) if hit else panel[a] - panel[b]
               for a, b in PAIRS]
    docs = np.column_stack([x.mean(axis=1) for x in changes])
    critical, effects = _bootstrap(docs, len(PAIRS))
    for (a, b), targets, doc, row in zip(PAIRS, changes, docs.T, effects, strict=True):
        row.update(left=a, right=b, label=f"{a}->{b}", **_counts(doc, targets if hit else None))
        row["by_domain"] = {d: _counts(doc[i::4], targets[i::4] if hit else None)
                            for i, d in enumerate(_DOMAINS)}
    return dict(**_META, critical=critical, effects=effects)


def _decide(loss, hit):
    material = {
        nll["label"]: (not nll["descriptive"] and nll["mean"] >= .01
                       and nll["simultaneous"][0] > 0
                       and (top["descriptive"] or top["simultaneous"][1] >= 0))
        for nll, top in zip(loss["effects"], hit["effects"], strict=True)
    }
    priority = next((arm for arm, pairs in _RULES.items() if all(material[p] for p in pairs)), "O")
    return material, dict(priority=priority, extra_memory_history=material["P->T"])


def summarize(loss, hit):
    """Reduce aligned (64, 256) FP64 NLL and Boolean top-1 matrices keyed by ARMS.

    Documents repeat in English, Chinese, math, QA order. The caller verifies
    common history and target identities. No observations or IDs are retained.
    """
    nll, top = _panel(loss, np.float64), _panel(hit, np.bool_)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            readers = {}
            for arm in ARMS:
                row = _level(nll[arm], top[arm])
                row["domains"] = {d: _level(nll[arm][i::4], top[arm][i::4])
                                  for i, d in enumerate(_DOMAINS)}
                readers[arm] = row
            losses, hits = _family(nll, hit=False), _family(top, hit=True)
    except FloatingPointError as exc:
        raise ValueError("unrepresentable aggregate") from exc
    material, decisions = _decide(losses, hits)
    result = dict(protocol=_VERSION, readers=readers, loss=losses, hit=hits,
                  material=material, decisions=decisions)
    result["sha256"] = _digest(result)
    validate(result)
    return result


def _levels(readers):
    _keys(readers, ARMS)
    for row in readers.values():
        _keys(row["domains"], _DOMAINS)
        for d in (None, *_DOMAINS):
            v, docs = (row, 64) if d is None else (row["domains"][d], 16)
            keys = ("documents", "targets", "nll", "hits", "hit_rate")
            _keys(v, (*keys, "domains") if d is None else keys)
            n = docs * 256
            _check(_count(v["documents"], docs) == docs and _count(v["targets"], n) == n
                   and _number(v["nll"]) and v["nll"] >= 0 and _number(v["hit_rate"])
                   and _count(v["hits"], n) == v["hit_rate"] * n, "invalid reader level")
        parts = row["domains"].values()
        _check(sum(x["hits"] for x in parts) == row["hits"]
               and isclose(fsum(x["nll"] / 4 for x in parts), row["nll"],
                           rel_tol=2e-13, abs_tol=1e-14), "unbalanced reader domains")


def _bands(family, readers, *, hit):
    _keys(family, (*_META, "critical", "effects"))
    rows, critical = family["effects"], family["critical"]
    _check(all(type(family[k]) is int and family[k] == v for k, v in _META.items())
           and type(rows) is list and len(rows) == len(PAIRS), "invalid bootstrap family")
    fixed = all(row["descriptive"] for row in rows)
    _check(critical is None if fixed else _number(critical) and critical >= 0,
           "invalid simultaneous critical value")
    for (a, b), row in zip(PAIRS, rows, strict=True):
        fields = ("left", "right", "label", "mean", "domains", "sd", "pointwise",
                  "simultaneous", "descriptive", "by_domain", "wins", "ties", "losses")
        _keys(row, (*fields, "transitions") if hit else fields)
        _check((row["left"], row["right"], row["label"]) == (a, b, f"{a}->{b}"),
               "incorrect contrast order or orientation")
        _check(_number(row["sd"]) and row["sd"] >= 0
               and row["descriptive"] is (row["sd"] == 0), "invalid bootstrap variability")
        _validate_pair(row, readers[a], readers[b], hit)
        domain_mean = fsum(v / 4 for v in row["domains"].values())
        scale = 1. if hit else max(1., readers[a]["nll"], readers[b]["nll"])
        _check(abs(domain_mean - row["mean"]) <= 2e-13 * scale, "unbalanced paired means")
        if hit:
            # Each winning document nets 1..256 additional hits, each loss -256..-1.
            for votes in (row, *row["by_domain"].values()):
                net = votes["transitions"]["gains"] - votes["transitions"]["losses"]
                wins, losses = votes["wins"], votes["losses"]
                _check(wins - 256 * losses <= net <= 256 * wins - losses,
                       "infeasible hit change")
        for key in ("pointwise", "simultaneous"):
            limits = row[key]
            _check(type(limits) is list and len(limits) == 2 and all(map(_number, limits))
                   and limits[0] <= limits[1], "invalid interval")
        if row["descriptive"]:
            _check(all(abs(bound - row["mean"]) <= 2e-13 * scale for bound in row["pointwise"]),
                   "inconsistent fixed percentiles")
        if hit:
            _check(-1 <= row["pointwise"][0] <= row["pointwise"][1] <= 1,
                   "infeasible hit percentiles")
        half = 0. if row["descriptive"] else critical * row["sd"]
        _check(row["simultaneous"] == [row["mean"] - half, row["mean"] + half],
               "inconsistent simultaneous interval")


def validate(summary):
    """Check aggregates and their digest. An external pin must authenticate provenance."""
    try:
        _keys(summary, ("protocol", "sha256", "readers", "loss", "hit", "material", "decisions"))
        _check(summary["protocol"] == _VERSION and summary["sha256"] == _digest(summary),
               "incorrect protocol or changed summary")
        _levels(summary["readers"])
        for k in ("loss", "hit"):
            _bands(summary[k], summary["readers"], hit=k == "hit")
        material, decisions = _decide(summary["loss"], summary["hit"])
        _keys(summary["material"], material)
        _check(all(summary["material"][k] is v for k, v in material.items()), "incorrect gains")
        recorded = summary["decisions"]
        _keys(recorded, decisions)
        _check(recorded["priority"] == decisions["priority"]
               and recorded["extra_memory_history"] is decisions["extra_memory_history"],
               "incorrect priority or history flag")
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed prefix ridge aggregate") from exc


def render(summary):
    """Render validated public levels, paired estimates and decisions in Markdown."""
    validate(summary)
    out = [
        "# MAIN-PREFIX-RIDGE development comparison", "",
        "Each reader scores the same 256 targets in each of 64 histories. Each of four domains "
        "contributes 16 histories and 4,096 targets to the 16,384-target total.", "",
        "O is the frozen one-update scorer. D calibrates the existing features. K and T use "
        "one and two conjugate gradient steps for the new linear memory. E uses an exact solve. "
        "A uses T's weights with one step. P uses T's weights with only the final 4,096 "
        "positions in the new memory. P retains the full neural history and original S search. "
        "X is the full contextual reader.", "",
        "## Reader levels", "",
        "Each domain cell gives NLL in nats per target, correct top-1 predictions and hit "
        "fraction.", "",
    ]

    def level(r):
        return f'{r["nll"]:.6f} / {r["hits"]:,} / {r["hit_rate"]:.6f}'

    _table(out, ("Arm", "NLL", "Hits", "Hit fraction", *_DOMAINS), (
        (a, f'{r["nll"]:.6f}', f'{r["hits"]:,}', f'{r["hit_rate"]:.6f}',
         *(level(r["domains"][d]) for d in _DOMAINS))
        for a in ARMS for r in [summary["readers"][a]]))
    out.extend([
        "## Paired gains", "",
        "Positive values favor the second arm. Loss gains subtract its NLL from the first "
        "arm's NLL. Hit gains subtract the first hit fraction from the second. Wins, ties "
        "and losses compare document means. Rescues and regressions count individual targets.", "",
        "Each metric has its own simultaneous 95% band across all twelve contrasts. The same "
        "20,000 paired draws resample documents within each domain with PCG64 seed 177313. "
        "Contrasts with zero bootstrap variation are descriptive.", "",
    ])
    for key, heading in (("loss", "Loss in nats"), ("hit", "Hit fraction")):
        family = summary[key]
        critical = family["critical"]
        cv = ("undefined because all contrasts are descriptive" if critical is None
              else f"{critical:.6f}")
        out.extend([f"### {heading}", "", f"The simultaneous critical value is {cv}.", ""])
        extra = "Rescues / regressions" if key == "hit" else "Material gain"
        rows = []
        for row in family["effects"]:
            lo, hi = row["simultaneous"]
            band = "Descriptive" if row["descriptive"] else f"[{lo:+.6f}, {hi:+.6f}]"
            detail = _turns(row) if key == "hit" else (
                "yes" if summary["material"][row["label"]] else "no")
            rows.append((row["label"], f'{row["mean"]:+.6f}', band, _wl(row), detail,
                         *(f'{row["domains"][d]:+.6f}' for d in _DOMAINS)))
        _table(out, ("Pair", "Mean", "Simultaneous 95%", "Wins / ties / losses", extra,
                     *_DOMAINS), rows)
    decisions = summary["decisions"]
    history = "met" if decisions["extra_memory_history"] else "did not meet"
    out.extend([
        "## Development decisions", "",
        "A material gain requires a nonconstant loss contrast with a mean decrease of at "
        "least 0.01 nats and a simultaneous lower bound above zero. A nonconstant hit "
        "contrast with an upper bound below zero blocks a gain. Decisions use unrounded values.",
        "",
        "Prioritize T if O->T, D->T, K->T and A->T are all material. Otherwise prioritize K "
        "if O->K and D->K are both material. Otherwise retain O. The separate P->T flag uses "
        "the same rule. O->D is a calibration check. D->E, O->E, T->E and X->T are exploratory.",
        "",
        f"Development priority is **{decisions['priority']}**. Extra memory history "
        f"**{history}** the P->T criterion.", "",
        "These intervals describe variation across these development histories. P->T cannot "
        "identify which distant evidence was used. The panel cannot establish performance "
        "across training seeds or a serving cost advantage.",
    ])
    return "\n".join(out) + "\n"
