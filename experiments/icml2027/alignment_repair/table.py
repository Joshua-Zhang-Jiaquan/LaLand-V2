"""Verify a witnessed public alignment aggregate and render its paired comparisons."""

from argparse import ArgumentParser
from math import log
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from copy_path import table as keyed
from short_report_262 import (GROUPS, SLOTS, at_most, count, estimate, interval, keys,
                              near, number, require, values)
from short_report_262.__main__ import LABELS, fmt, interval as bounds, row
from short_report_262.evidence import digest, exact, file_hash, hashes, pin, read

DESIGN = "48d79404d37cf450dddc7840db49a514c94ae9c7114e95f1abd87dca6e5e8172"
IMPLEMENTATION = "f7a0ca9475c78907b345af24ec2bdbd4897611eb75929c2603715be895994507"
PARENT = "7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b"
CONTROL = {"base": "Keyed baseline", "uniform": "Uniform starts", "exchange": "Exchanged opening"}
VIEWS = ("intact", "exchanged")
METRICS = ("active", "covered", "post_update", "distribution_changed")
LIMIT = log(32/31)


def _parent():
    files = ["alignment_repair/" + k for k in ("__init__", "run", "analysis", "reference")]
    files += ["confirmation_training/binding", "copy_path/table"]
    require(file_hash(HERE / "DESIGN.md") == DESIGN
            and digest(hashes(files) + [keyed.implementation()]) == IMPLEMENTATION,
            "registration or implementation changed")
    previous = keyed.verify(HERE.parent / "copy_path/trained-11778.json", PARENT)
    short = read(HERE.parent / "short_endpoint/trained-11778.json", previous["parent"])
    return previous, short["results"]["counts"]


def _counts(x, histories):
    fields = {k + suffix for k in METRICS for suffix in ("", "_histories", "_pairs")}
    keys(x, fields | {"armed", "windows", "hypotheses", "wins_base", "losses_base",
                      "wins_uniform", "losses_uniform"})
    for k, v in x.items():
        count(v, histories * 256 * (12 if k == "hypotheses" else 1))
    armed, windows, active, votes = (x[k] for k in ("armed", "windows", "active", "hypotheses"))
    require(windows <= armed and active + armed <= histories*256
            and windows <= active <= 4*windows and x["post_update"] == active - windows
            and 3*active <= votes <= 12*active and votes % 3 == 0
            and x["active_histories"] <= windows, "impossible window inventory")
    for k in METRICS:
        h, p = x[k+"_histories"], x[k+"_pairs"]
        require(p <= histories//2 and p <= h <= 2*p and h <= x[k] <= 204*h,
                "inconsistent pair or history support")
    for suffix in ("", "_histories", "_pairs"):
        ac, cv, post, diff = (x[k+suffix] for k in METRICS)
        require(diff <= post <= ac and cv <= ac and diff <= (1 if suffix else 3)*cv,
                "inconsistent update support")
    require(x["wins_base"] <= x["covered"] and x["losses_base"] >= active-x["covered"]
            and x["wins_base"]+x["losses_base"] <= active
            and x["wins_uniform"]+x["losses_uniform"] <= min(x["covered"], x["post_update"]),
            "inadmissible token wins")


def _activity(groups, maxima, previous, counts):
    keys(groups, ("all", *GROUPS))
    for group, views in groups.items():
        n = 40 if group == "all" else 20
        keys(views, ("joint_active", *VIEWS))
        for k in VIEWS:
            _counts(views[k], n)
        x, y = views["intact"], views["exchanged"]
        count(views["joint_active"], min(x["active"], y["active"]))
        hits = previous["activity"][group]["match"]
        require(x["active"] <= 256*n - hits and x["armed"] <= hits
                and x["armed"] <= counts[group]["any_remote"] - counts[group]["true_remote"],
                "more repairs than eligible remote positions")
    pooled = groups["all"]
    require(pooled["joint_active"] == sum(groups[d]["joint_active"] for d in GROUPS),
            "activation overlap by language")
    for view in VIEWS:
        require(all(v == sum(groups[d][view][k] for d in GROUPS)
                    for k, v in pooled[view].items()), "activity by language")
    keys(maxima, ("repair", "uniform", "exchange"))
    for key, worst in maxima.items():
        x = pooled["exchanged" if key == "exchange" else "intact"]
        require(number(worst, 0) <= LIMIT + 2e-10, "per-token bound")
        if not x["active"]:
            require(worst == 0, "inactive policy differs")
        if x["active"] > x["covered"]:
            require(abs(worst - LIMIT) < 2e-10, "missing penalty for unsupported target")
        if key != "uniform":
            require((worst > keyed.EPS) == (x["losses_base"] > 0), "incorrect loss count")


def _section(section, old, groups, maxima):
    keys(section, ("levels", "contrasts", "radius"))
    paths, effects = section["levels"], section["contrasts"]
    keys(paths, (*CONTROL, "repair"))
    keys(effects, CONTROL)
    radius = number(section["radius"], 0)
    base, repair = paths["base"], paths["repair"]
    for level in paths.values():
        estimate(level)
    require(all(abs(a-b) <= 2e-10 for a, b in zip((*values(old), *old["ci95"]),
                (*values(base), *base["ci95"]), strict=True)), "keyed baseline changed")
    for k, maximum in maxima.items():
        level = paths[k]
        view = "exchanged" if k == "exchange" else "intact"
        for g, v, b in zip(("all", *GROUPS), values(level), values(base), strict=True):
            at_most(v, b + maximum)
            if not groups[g][view]["active"]:
                require(near(v, b), "inactive view changed predictions")
        for v, b in zip(level["ci95"], base["ci95"], strict=True):
            at_most(v, b + maximum)
    x, y = (groups["all"][v] for v in VIEWS)
    ceiling = 0.
    for k, e in effects.items():
        keys(e, ("mean", "by_domain", "ci95", "band95", "median", "trimmed",
                 "excluded", "better", "worse", "tied"))
        m, lo, hi = estimate({f:e[f] for f in ("mean", "by_domain", "ci95")}, signed=True)
        ref = paths[k]
        require(all(near(d, a-b) for d, a, b in zip(values(e), values(ref), values(repair), strict=True)),
                "direction or language means")
        band = interval(e["band95"])
        require(band == [m-radius, m+radius] and lo <= band[1]+2e-12 and hi >= band[0]-2e-12,
                "invalid simultaneous band")
        keyed._signs(e, ref, repair)
        ceiling = max(ceiling, 10*ref["mean"]-m, 10*repair["mean"]+m)
        if k == "base":
            at_most(-min(lo, e["median"], e["trimmed"]), maxima["repair"])
        if k == "exchange":
            support = x["active_pairs"] + y["active_pairs"]
        else:
            support = (x["active_pairs"] if k == "base"
                       else min(x["post_update_pairs"], x["covered_pairs"]))
            require(e["better"] <= x["wins_"+k] and e["worse"] <= x["losses_"+k],
                    "more signed pairs than token changes")
        require(20-e["tied"] <= support, "more affected pairs than support")
        if not support:
            require(ref == repair and lo == m == hi == 0, "effect without support")
    at_most(radius, ceiling if x["active"] + y["active"] else 0)


def verify(path, expected):
    require(pin(expected), "supply a witnessed SHA-256")
    data = read(Path(path), expected)
    digest(data)  # Reject nonfinite numbers anywhere.
    parent, counts = _parent()
    meta = dict(version="alignment-repair-v1", design=DESIGN, implementation=IMPLEMENTATION,
                parent=PARENT, step=11778, arm="F2", positions=10**10, seed=42, split="development",
                population="constructed", select=False, width=524288, opening=258048,
                pairs=20, targets=10240, numpy=parent["numpy"])
    keys(data, (*meta, "bootstrap", "criteria", "results", "activity", "max_error", "max_excess"))
    exact(data, meta)
    require(digest(data["bootstrap"]) == digest(parent["bootstrap"])
            and number(data["max_error"], 0) < 2e-10, "draws or numerical audit")
    _activity(data["activity"], data["max_excess"], parent, counts)
    results = data["results"]
    keys(results, SLOTS)
    for slot in SLOTS:
        _section(results[slot], parent["results"][slot]["levels"]["keyed"],
                 data["activity"], data["max_excess"])
    for kind in ("levels", "contrasts"):
        for name in results["all"][kind]:
            bins = [values(results[s][kind][name]) for s in SLOTS]
            require(all(near(z, (a+31*b)/32) for z,a,b in zip(*bins, strict=True)),
                    "inconsistent first and later slots")
    passed = [k for k in CONTROL if results["all"]["contrasts"][k]["band95"][0] > 0]
    require(digest(data["criteria"]) == digest(dict(positive_lower=passed, all_three=len(passed)==3)),
            "incorrect joint decision")
    return data


def render(path, expected):
    data = verify(path, expected)
    results, decision = data["results"], data["criteria"]
    primary = results["all"]
    n = len(decision["positive_lower"])
    status = "met" if decision["all_three"] else "unmet"
    lines = [
        "# Can a distant continuation resume after a mismatch?", "",
        "[Design](DESIGN.md) · [Keyed prediction](../copy_path/PRIMARY.md) · [Replay](README.md)", "",
        f"The joint criterion was **{status}**. Strictly positive simultaneous lower bounds "
        f"favored repair in {n} of 3 comparisons. The intact repair scored "
        f"{primary['levels']['repair']['mean']:.7f} nats per target.", "",
        "F2 at 10B positions, seed 42. Each policy retains the same keyed baseline with a 4K "
        "neural window and a 524K continuation index. After an incorrect distant match, repair "
        "tracks three shifts per eligible position for up to four empty lookups. Uniform fixes "
        "their weights. Exchange changes the first 258,048 IDs for repair alone, changing both "
        "the opportunities and the candidate tokens.", "",
        "## All 10,240 targets", "",
        "Gain is control minus intact repair NLL. Positive gains favor repair. The joint criterion "
        "requires all three lower bounds above zero. Counts give positive, negative and tied pairs "
        "with tolerance 1e-12. The last column omits up to three largest positive pairs.", "",
        row("Control", "NLL", "Gain", "Paired 95%", "Joint 95%", "Repair loss", "+ / − / =", "Median", "Omitted", "Remaining"),
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for k, label in CONTROL.items():
        x = primary["contrasts"][k]
        lo, hi = x["band95"]
        verdict = "lower" if lo > 0 else "higher" if hi < 0 else "unresolved"
        lines.append(row(label, f"{primary['levels'][k]['mean']:.7f}", fmt(x["mean"]), bounds(x["ci95"]),
                         bounds(x["band95"]), verdict, f"{x['better']} / {x['worse']} / {x['tied']}",
                         fmt(x["median"]), x["excluded"], fmt(x["trimmed"])))
    lines += ["", "## Descriptive gains", "",
              row("Control", "English", "Chinese", LABELS["first"], LABELS["later"]),
              "|---|---:|---:|---:|---:|"]
    for k, label in CONTROL.items():
        en, zh = values(primary["contrasts"][k])[1:]
        lines.append(row(label, fmt(en), fmt(zh),
                         *(fmt(results[s]["contrasts"][k]["mean"]) for s in ("first", "later"))))
    lines += ["", "## Activation and support", "",
              "Armed counts eligible mismatches. Windows start at a subsequent miss. Covered "
              "counts active sites with the target among the votes. Changed compares pooled "
              "probability mass against uniform. Wins and losses compare token NLLs in each "
              "view, with tolerance 1e-12.", "",
              row("Language", "View", "Armed", "Windows", "Active", "After update", "Votes", "Covered",
                  "Changed", "Active histories / pairs", "W / L vs base", "W / L vs uniform"),
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in ("all", *GROUPS):
        for view in VIEWS:
            x = data["activity"][g][view]
            lines.append(row(g.title(), view, x["armed"], x["windows"], x["active"], x["post_update"],
                             x["hypotheses"], x["covered"], x["distribution_changed"],
                             f"{x['active_histories']} / {x['active_pairs']}",
                             f"{x['wins_base']} / {x['losses_base']}",
                             f"{x['wins_uniform']} / {x['losses_uniform']}"))
    a = data["activity"]
    lines += ["", f"Both views activated on {a['all']['joint_active']} targets "
              f"({a['english']['joint_active']} English and {a['chinese']['joint_active']} Chinese). "
              f"The largest absolute difference from the product calculation was {data['max_error']:.3g} nats.",
              "", "A single active prediction can add at most log(32/31) nats over the baseline. "
              "The observed maximum excesses in nats were " + ", ".join(
                  f"{k} {data['max_excess'][k]:.7g}" for k in ("repair", "uniform", "exchange")) + ". "
              "These one-step penalties can accumulate.",
              "", "Each of 10,000 draws resamples ten reciprocal pairs per language and retains both "
              "recipients. The simultaneous radius uses the 95th percentile of the maximum absolute "
              "centered error across the three comparisons. These 40 packed development histories informed "
              "the design. The intervals exclude seed variation and panel reuse. The experiment concerns "
              "causal copying and cannot establish distant reasoning or generalization.", "",
              f"Aggregate SHA-256 `{expected}`"]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(render(args.path, args.sha256))
