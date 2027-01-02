"""Check and print one signed public comparison with no numerical dependencies."""

import argparse
from hashlib import sha256
import json
from math import fsum, log
from pathlib import Path

from short_report_262 import count, interval, keys, near, number, require

from . import ARMS, DIFFS, GATES, LEVELS, SCOPES, TOL, VIEWS, decisions, header, parent, wire


def _parts(row, groups, floor=-1.e40):
    keys(row["by_domain"], groups)
    total = number(row["mean"], floor)
    parts = [number(row["by_domain"][k], floor) for k in groups]
    require(near(total, fsum(parts) / len(groups)), "unbalanced domains")
    return [total, *parts]


def _original(panel):
    if panel == "ordinary":
        old = parent("calibrated_cache")["levels"]
        return {"keep": old["calibrated16"], "exchange_keep": old["calibrated_exchange"],
                "native": old["native4"], "recent": old["calibrated4"]}
    old = parent("archive_calibration")["levels"]
    fixed = parent("remote_abstain")
    return {"keep": old["intact"], "exchange_keep": old["exchange"],
            "native": old["native"], "recent": old["recent"],
            "return": fixed["levels"]["both_abstain"]}


def _work(panel, name, data, n):
    keys(data, ("audit", "max_atoms", "gates"))
    count(data["max_atoms"], 12)
    a = data["audit"]
    limits = dict(pooled_excess=2, split_excess=4, meta_excess=3, pair_excess=12,
                  mass_error=1, rate_error=1, loss_error=1)
    keys(a, limits)
    for k, limit in limits.items():
        require(number(a[k], 0.) <= log(limit) + TOL, "failed numerical audit")
    keys(data["gates"], GATES)
    used = 0
    for g, x in data["gates"].items():
        keys(x, ("active", "eligible", "votes", "mean_retain"))
        used += count(x["active"], n)
        m = count(x["eligible"], x["active"])
        require(count(x["votes"], m * (4 if g == "exact" else 12)) >= m,
                "impossible posting counts")
        values = x["mean_retain"]
        keys(values, ARMS)
        if m:
            require(all(number(v, 0.) <= 1. for v in values.values())
                    and [values[k] for k in ARMS[:3]] == [1., 0., .5],
                    "inconsistent retained fractions")
        else:
            require(all(v is None for v in values.values()), "no eligible observations")
        if panel == "packed" and name == "intact":
            old = parent("remote_abstain")["activity"][g]
            require((x["active"], m, x["votes"]) ==
                    (old["active"], old["eligible"], old["votes"]), "different distant votes")
    require(used <= n, "overlapping gates")


def reconcile(d):
    panel = d["panel"]
    expected = header(panel)
    keys(d, (*expected, "levels", "effects", "views", "harm", "critical",
             "resample_error", "decisions"))
    require(wire({k: d[k] for k in expected}) == wire(expected), "different study")
    require(number(d["resample_error"], 0.) <= 1.e-12, "bootstrap check failed")
    names = expected["domains"]
    keys(d["levels"], LEVELS)
    values = {}
    for k, item in d["levels"].items():
        keys(item, ("mean", "by_domain"))
        values[k] = _parts(item, names, 0.)
    for k, old in _original(panel).items():
        require(all(near(a, b) for a, b in zip(values[k], _parts(old, names), strict=True)),
                "reference trajectory changed")
    keys(d["views"], VIEWS)
    for name in VIEWS:
        _work(panel, name, d["views"][name], d["targets"])
    n = d["pairs"]
    keys(d["harm"], ("keep", "return", "exchange_keep", "exchange_return"))
    for k, x in d["harm"].items():
        keys(x, ("worst", "worse", "mean_positive"))
        w = number(x["worst"], 0.)
        avg = number(x["mean_positive"], 0.)
        bad = count(x["worse"], 2 * n)
        require(w <= log(12.) / 256 + TOL and w / (2*n) <= avg + TOL
                and avg <= w * bad / (2*n) + TOL and (bad > 0) == (w > 1.e-12),
                "inconsistent maximum harm")
        target = "exchange_safe" if k.startswith("exchange_") else "safe"
        require(values[target][0] - values[k][0] <= avg + TOL, "harm below excess")
    critical = number(d["critical"], 0.)
    keys(d["effects"], [k for k, _ in DIFFS])
    for k, dest in DIFFS:
        eff = d["effects"][k]
        keys(eff, ("mean", "by_domain", "better", "worse", "ties", "scale", "band",
                   "pointwise", "removed", "trimmed"))
        for a, b, v in zip(values[k], values[dest], _parts(eff, names), strict=True):
            require(near(a - b, v), "different paired effect")
        mu = eff["mean"]
        a, b, c = (count(eff[key], n) for key in ("better", "worse", "ties"))
        require(a + b + c == n and (a or mu <= 1.e-12) and (b or mu >= -1.e-12),
                "bad paired signs")
        removed = count(eff["removed"], 3)
        after = number(eff["trimmed"])
        require(removed == min(a, 3) and after <= mu + TOL
                and (removed or near(after, mu)), "wrong sensitivity")
        sd = number(eff["scale"], 0.)
        r = critical * sd
        require(interval(eff["band"]) == [mu - r, mu + r]
                and (sd == 0. or (sd > 1.e-15 and critical > 0.)), "wrong bounds")
        point = interval(eff["pointwise"])
        if not sd:
            require(all(near(x, mu) for x in point), "constant effect drift")
    require(wire(d["decisions"]) == wire(decisions(d["effects"])), "wrong decisions")
    return d


def render(d, digest):
    reconcile(d)
    require(sha256(wire(d)).hexdigest() == digest, "unverified result")
    def span(x):
        return f"[{x[0]:+.7f}, {x[1]:+.7f}]"

    def show(x):
        return "—" if x is None else f"{x:.5f}"

    def passed(key):
        return "passed" if d["decisions"][key] else "did not pass"

    names = d["domains"]
    lines = [
        f"# Online trust on {d['panel']} histories",
        "",
        f"The adaptive trust criterion **{passed('trust')}**. "
        f"The additional-history criterion **{passed('history')}**.",
        "",
        f"F2 step 11,778, 4K neural window, {d['width']:,} positions per sequence. "
        f"All {d['targets']:,} development predictions contribute. Distant occurrences "
        f"precede the first scored word by at least {d['minimum_lag']:,} positions.",
        "",
        "## Paired loss differences",
        "",
        "Positive means less loss for the right-hand policy. Each panel uses the maximum "
        "standardized error across ten effects at the 97.5th percentile to allow for two "
        "panels. Pointwise intervals and the mean after removing up to three positive pairs "
        "are descriptive.",
        "",
        "Left minus right | Nats | Joint band | Pairs + / − / tie | Trimmed | Pointwise 95%",
        "---|---:|---:|---:|---:|---:",
    ]
    for k, dest in DIFFS:
        e = d["effects"][k]
        lines.append(f"| {k} − {dest} | {e['mean']:+.7f} | {span(e['band'])} | "
                     f"{e['better']} / {e['worse']} / {e['ties']} | {e['trimmed']:+.7f} | "
                     f"{span(e['pointwise'])} |")
    lines += [
        "",
        f"PCG64 seed 42, 10,000 paired draws within domain, {d['pairs']} reciprocal pairs. "
        f"Common critical value {d['critical']:.6f}. Zero-scale effects remain unresolved.",
        "",
        "## Negative log likelihood",
        "",
        "Policy | Overall | " + " | ".join(name.title() for name in names),
        "---" + "|---:" * (len(names)+1),
    ]
    for path in LEVELS:
        fields = _parts(d["levels"][path], names)
        lines.append("| " + path + " | " + " | ".join(f"{x:.7f}" for x in fields) + " |")
    lines += [
        "", "## Largest cost of using safe", "",
        "These values use the mean loss per document across 256 predictions. The average "
        "positive excess assigns zero when safe is better.", "",
        "Reference | Worse documents | Worst excess | Mean positive excess", "---|---:|---:|---:",
    ]
    for k, x in sorted(d["harm"].items()):
        lines.append(f"| {k} | {x['worse']} | {x['worst']:.7f} | {x['mean_positive']:.7f} |")
    lines += [
        "", "## Average share of distant probability retained on eligible steps", "",
        "View | Gate | Active | Eligible | Distant votes | Pooled | Split | Switch | Safe",
        "---|---|---:|---:|---:|---:|---:|---:|---:",
    ]
    for name in VIEWS:
        for gate in GATES:
            x = d["views"][name]["gates"][gate]
            means = [show(x["mean_retain"][k]) for k in ARMS[3:]]
            lines.append(f"| {name} | {gate} | {x['active']} | {x['eligible']} | {x['votes']} | "
                         + " | ".join(means) + " |")
    lines += [
        "", "## Maximum errors and cumulative prefix excesses in nats", "",
        "Audit | Intact | Exchange", "---|---:|---:",
    ]
    for k in sorted(d["views"]["intact"]["audit"]):
        lines.append("| " + k + " | " + " | ".join(
            f"{d['views'][v]['audit'][k]:.8g}" for v in VIEWS) + " |")
    lines += [
        "", "The probability and rate errors are absolute differences. Prefix excesses "
        "start at reset. The study reuses one seed and familiar development sources. "
        "A positive score cannot establish a gain on independent text, native long-range "
        "attention or deployment speed.", "",
        "[Protocol and prefix guarantees](DESIGN.md) · [Implementation](README.md)", "",
        f"Aggregate SHA-256 `{digest}`", "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    blob = args.file.read_bytes()
    require(sha256(blob).hexdigest() == args.sha256, "mismatched external result digest")
    print(render(json.loads(blob), args.sha256), end="")
