"""Authenticate the two public parents and render the matched descriptive comparison."""

from argparse import ArgumentParser
from math import log
from pathlib import Path

from calibrated_cache.schema import AUDITS
from ordinary_backoff import SOURCES, TOL, check, wire
from single_backoff import READERS
from single_backoff.table import fields, level, limits, near, number

from . import EFFECTS, PARTS, POLICIES, canonical, header, parents, required


def _value(q, domain=None):
    return q["mean"] if domain is None else q["by_domain"][domain]


def _cells(cells, a, c):
    fields(cells, PARTS)
    original = a["cells"]["adaptive16"]["levels"]
    for part, cell in cells.items():
        fields(cell, (*POLICIES, "n", "by_domain"))
        fields(cell["by_domain"], SOURCES)
        check(type(cell["n"]) is int and cell["n"] == sum(cell["by_domain"].values()),
              "wrong partition size")
        for d, n in cell["by_domain"].items():
            expected = 15360 if part == "all" else a["votes"][part]["by_domain"][d]
            check(type(n) is int and n == expected, "different support")
        for policy in POLICIES:
            fields(cell[policy], READERS)
            for reader, q in cell[policy].items():
                fields(q, ("mean", "by_domain"))
                level(q)
                check(min(q["by_domain"].values()) >= 0, "negative NLL")
                for d in SOURCES:
                    check(cell["by_domain"][d] or _value(q, d) == 0., "nonempty missing stratum")
                if part == "all":
                    if policy == "adaptive":
                        for d in SOURCES:
                            near(_value(q, d), _value(original[reader], d))
                    if policy == "calibrated" and reader == "L":
                        for d in SOURCES:
                            near(_value(q, d), _value(c["levels"]["calibrated16"], d))
                elif policy == "adaptive":
                    near(q["mean"], a["votes"][part]["levels"][reader])
    check(cells["vote"]["n"] == c["views"]["intact"]["cost"]["supported"],
          "different calibration support")
    for d in SOURCES:
        for policy in POLICIES:
            for r in READERS:
                near(_value(cells["all"][policy][r], d),
                     sum(_value(cells[k][policy][r], d) for k in PARTS[1:]))
        for part, suffix in (("vote", "supported"), ("other", "unsupported")):
            cell = cells[part]
            q = c["views"]["intact"]["contributions"]["adaptive_" + suffix]
            near(_value(q, d), _value(cell["adaptive"]["L"], d)
                 - _value(cell["calibrated"]["L"], d))


def _effects(z):
    cells, effects = z["cells"], z["effects"]
    critical = number(z["critical"])
    check(critical >= 0, "negative critical value")
    fields(effects, EFFECTS)
    scales = []
    for name, split in effects.items():
        fields(split, PARTS)
        for part, q in split.items():
            fields(q, ("mean", "by_domain", "positive", "negative", "ties", "scale", "ci95", "band95"))
            level(q)
            counts = [q[k] for k in ("positive", "negative", "ties")]
            check(all(type(n) is int and n >= 0 for n in counts) and sum(counts) == 120,
                  "wrong sign counts")
            limits(q["ci95"])
            limits(q["band95"])
            scale = number(q["scale"])
            check(scale == 0. or scale > 1e-15, "wrong joint scale")
            scales.append(scale)
            for i, sign in enumerate((-1, 1)):
                near(q["band95"][i], q["mean"] + sign * critical * scale)
                if scale == 0.:
                    near(q["ci95"][i], q["mean"])
            for d in SOURCES:
                cal, old = cells[part]["calibrated"], cells[part]["adaptive"]
                o, b, live = (_value(cal[k], d) for k in READERS)
                gap = _value(old["O"], d) - _value(old["B"], d)
                near(_value(q, d), {"equal_reads": o-b, "extra_read": b-live,
                                    "change": (o-b)-gap}[name])
        for d in SOURCES:
            near(_value(split["all"], d), _value(split["vote"], d) + _value(split["other"], d))
    check(any(scales) or critical == 0., "unexpected critical value")
    fields(z["relative"], EFFECTS[:2])
    for name, den in zip(EFFECTS[:2], ("O", "L"), strict=True):
        r = z["relative"][name]
        fields(r, ("percent", "percent_ci95"))
        base = cells["all"]["calibrated"][den]["mean"]
        if base > 0:
            near(r["percent"], 100 * effects[name]["all"]["mean"] / base)
            limits(r["percent_ci95"])
        else:
            check(r["percent"] is r["percent_ci95"] is None, "zero denominator")


def reconcile(z, a, c):
    """Internal consistency with two already authenticated parent dictionaries."""
    meta = header(a, c)
    fields(z, (*meta, "cells", "effects", "critical", "relative", "audit"))
    check(wire({k:z[k] for k in meta}) == wire(meta), "different readers or code")
    _cells(z["cells"], a, c)
    _effects(z)
    fields(z["audit"], READERS)
    for r, q in z["audit"].items():
        fields(q, AUDITS)
        for key, bound in zip(AUDITS, (0., log(4), log(4), log(16), log(16)), strict=True):
            check(0 <= number(q[key]) <= bound + TOL, "prefix audit failed")
        check(max(q["exact_excess"], q["short_excess"], q["native_excess"]) <= q["pair_excess"] + TOL,
              "inconsistent regret maxima")
    check(wire(z["audit"]["L"]) == wire(c["views"]["intact"]["audit"]), "changed F2 checks")
    return z


def verify(z, **paths):
    return reconcile(z, *parents(**paths))


def _interval(values, places=7):
    if values is None:
        return "undefined"
    lo, hi = values
    return f"[{lo:+.{places}f}, {hi:+.{places}f}]"


def render(z, **paths):
    a, c = parents(**paths)
    reconcile(z, a, c)
    lines = [
        "# Single-read prediction with calibrated sparse history", "",
        "[Protocol](DESIGN.md) · [Reproduction](README.md)", "",
        "These 61,440 targets come from 240 familiar development documents at step 11,778 "
        "and seed 42. O is F1, B uses the first F2 query and L uses both F2 queries. "
        "All use the trained pointer, 4K neural input and the same intact 16K sparse index.", "",
        "## Loss in nats per target", "",
        "| Policy | Reader | Overall | English | Chinese | Math | QA |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    def columns(q):
        return " | ".join(f"{_value(q, d):.7f}" for d in (None, *SOURCES))
    for policy in POLICIES:
        for r in READERS:
            q = z["cells"]["all"][policy][r]
            lines.append(f"| {policy.title()} | {r} | {columns(q)} |")
    old = a["cells"]["adaptive16"]["effects"]["equal_reads"]
    lines.extend([
        "", "## Matched changes", "",
        f"The adaptive O − B gap was {old['mean']:+.7f} nats per target "
        f"(pointwise 95% {_interval(old['ci95'])}). Positive O − B favors F2 at equal reads. "
        "Positive B − L is the cost of removing the second query. A positive gap change "
        "means calibration widened O − B relative to the adaptive predictor.", "",
        "| Calibrated contrast | Targets | Difference | Joint 95% | Pointwise 95% | Pairs + / − / = |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    names = dict(equal_reads="O − B", extra_read="B − L", change="Gap change")
    groups = dict(all="All", vote="Vote", other="No vote")
    for k in EFFECTS:
        for g in PARTS:
            q = z["effects"][k][g]
            signs = " / ".join(str(q[t]) for t in ("positive", "negative", "ties"))
            lines.append(f"| {names[k]}, {groups[g]} | {z['cells'][g]['n']:,} | {q['mean']:+.7f} | "
                         f"{_interval(q['band95'])} | {_interval(q['ci95'])} | {signs} |")
    lines.extend([
        "", "Vote and no-vote rows divide by all targets, so their contributions add to each effect. "
        "Vote status uses the observed ID. Each domain gets equal weight.", "",
        "| Difference | Overall | English | Chinese | Math | QA |", "|---|---:|---:|---:|---:|---:|",
        f"| Adaptive O − B | {columns(old)} |",
    ])
    for k in EFFECTS:
        for g in PARTS:
            lines.append(f"| {names[k]}, {groups[g]} | {columns(z['effects'][k][g])} |")
    lines.extend(["", "| Relative loss change | Percent | Pointwise 95% |", "|---|---:|---:|"])
    for k, den in zip(EFFECTS[:2], ("O", "L"), strict=True):
        r = z["relative"][k]
        point = "undefined" if r["percent"] is None else f"{r['percent']:+.6f}"
        lines.append(f"| ({names[k]}) / {den} | {point} | {_interval(r['percent_ci95'], 6)} |")
    lines.extend([
        "", f"The joint critical value was {z['critical']:.6f} across nine absolute quantities. "
        "All intervals use 10,000 common bootstrap draws of 30 whole pairs per domain. "
        "Zero-width bands carry no directional interpretation.", "",
        "The archived adaptive comparison and intact calibrated F2 aggregates were replayed. "
        "The original calibration aggregate cannot authenticate individual token values. "
        "These descriptive estimates cannot establish training causality, generalization or speed.", "",
        f"Adaptive SHA-256 `{z['backoff']}`", "", f"Calibration SHA-256 `{z['calibrated']}`", "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False, description=__doc__)
    required(p)
    p.add_argument("result", type=Path)
    p.add_argument("--sha256", required=True)
    args = vars(p.parse_args())
    value = canonical(args.pop("result"), args.pop("sha256"))
    print(render(value, **args), end="")
