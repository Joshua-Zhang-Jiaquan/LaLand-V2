"""Check the published summaries and render tables without numerical dependencies."""
import argparse
import math
from pathlib import Path

from . import (ATOL, CONTROLS, DESIGN, GROUPS, LANG, NAMES, PREVIOUS, VIEWS,
               decisions, load, parent, require)


def _num(v):
    return type(v) is float and math.isfinite(v)


def _pair(v):
    return type(v) is list and len(v) == 2 and all(_num(x) for x in v) and v[0] <= v[1]


def verify(x):
    old = parent()
    require(set(x) == {"parent", "design", "oracle_max", "seed", "histories", "selection",
                       "targets", "bins", "loss", "contrasts", "decisions", "regret"}
            and x["parent"] == PREVIOUS and x["design"] == DESIGN and not x["selection"]
            and x["seed"] == old["seed"] == 42 and x["histories"] == old["pairs"] * 2 == 40
            and x["targets"] == old["targets"] == 10240
            and _num(x["oracle_max"]) and 0 <= x["oracle_max"] <= ATOL, "panel")
    loss, stats = x["loss"], x["contrasts"]
    require(set(loss) == {"final", *CONTROLS} and set(stats) == set(CONTROLS)
            and all(_num(v) and v >= 0 for v in loss.values()), "loss inventory")
    require(set(x["regret"]) == set(x["bins"]) == set(VIEWS), "view inventory")
    for key in VIEWS:
        b = x["bins"][key]
        require(len(b) == 4 and all(type(z) is int and z >= 0 for z in b)
                and sum(b) == x["targets"], "regime totals")
        q = x["regret"][key]
        require(set(q) == {*NAMES[:3], "neural"}, "excess inventory")
        for name, z in q.items():
            cap = math.log(2 if name == "neural" else 27/5)
            require(set(z) == {"regressions", "end", "largest"}
                    and type(z["regressions"]) is int and 0 <= z["regressions"] <= 40
                    and _num(z["largest"]) and _num(z["end"])
                    and z["end"] <= z["largest"] <= cap + ATOL
                    and (z["end"] > ATOL) == (z["regressions"] > 0),
                    "invalid regret witness")
            if key == VIEWS[0]:
                base = loss[name if name != "neural" else "neural_short"]
                require((loss["final"]-base)*256 <= z["end"] + ATOL, "excess below mean")
    radii = {}
    for key in CONTROLS:
        row = stats[key]
        require(set(row) == {"positive", "negative", "tied", "removed", "bands", "by_domain",
                             "mean", "median", "trimmed", "ci95"}
                and _pair(row["ci95"]) and set(row["by_domain"]) == set(LANG)
                and all(_num(v) for v in row["by_domain"].values()), "bad comparison")
        require(all(type(row[k]) is int and row[k] >= 0
                    for k in ("positive", "negative", "tied", "removed"))
                and row["positive"] + row["negative"] + row["tied"] == 20
                and row["removed"] == min(3, row["positive"]), "bad pair statistics")
        m = row["mean"]
        require(all(_num(v) for v in (m, row["median"], row["trimmed"]))
                and abs(m-loss[key]+loss["final"]) <= 1e-11
                and abs(m-sum(row["by_domain"].values())/2) <= 1e-11
                and row["trimmed"] <= m+1e-12, "inconsistent comparison")
        require(set(row["bands"]) == {k for k,g in GROUPS.items() if key in g},
                "band inventory")
        for band, span in row["bands"].items():
            require(_pair(span) and abs(sum(span)/2-m) <= 1e-12, "incorrect center")
            h = span[1]-m
            require(abs(radii.setdefault(band, h)-h) <= 1e-12, "band widths")
    require(radii["joint"]+1e-12 >= max(radii.values()) and x["decisions"] == decisions(stats)
            and all(type(v) is bool for v in x["decisions"].values()), "changed decision")
    return x


def interval(x):
    return f"[{x[0]:+.6f}, {x[1]:+.6f}]"


def render(x):
    verify(x)
    fmt = lambda b: "passed" if b else "failed"
    verdict = x["decisions"]
    rows = ["# Three horizons from one continuation lookup", "",
            "[Registration](DESIGN.md) · [Aggregate](result.json) · [Methods](README.md)", "",
            f"The final mixture scored **{x['loss']['final']:.6f} nats per target**. "
            f"The distant-content test {fmt(verdict['distance'])}. "
            f"The adaptation test {fmt(verdict['adaptation'])}. "
            f"The combined test {fmt(verdict['joint'])}.", "",
            "Positive gains favor the final mixture on the intact 4K neural base. "
            "Each control uses the same 256 targets on each of 40 constructed development histories. "
            "The two neural controls have no additional continuation index.", "",
            "| Reference | NLL | Gain | Paired 95% | Family 95% | Joint 95% |",
            "|---|---:|---:|---:|---:|---:|"]
    for name in CONTROLS:
        c = x["contrasts"][name]
        family = next((interval(v) for k, v in c["bands"].items() if k != "joint"), "—")
        joint = interval(c["bands"]["joint"]) if "joint" in c["bands"] else "—"
        rows.append(f"| {name} | {x['loss'][name]:.6f} | {c['mean']:+.6f} | "
                    f"{interval(c['ci95'])} | {family} | {joint} |")
    rows.extend(["", "## Sensitivity by reciprocal pair", "",
                 "Each pair contributes both directions. The final column omits up to three "
                 "of the largest positive pair effects. Language means receive equal weight.", "",
                 "| Reference | English | Chinese | + / − / tie | Median | Removed | Remaining mean |",
                 "|---|---:|---:|---:|---:|---:|---:|"])
    for name in CONTROLS:
        c = x["contrasts"][name]
        e, z = (c["by_domain"][k] for k in LANG)
        rows.append(f"| {name} | {e:+.6f} | {z:+.6f} | {c['positive']} / {c['negative']} / "
                    f"{c['tied']} | {c['median']:+.6f} | {c['removed']} | {c['trimmed']:+.6f} |")
    rows.extend(["", "## Worst cumulative loss increase", "",
                 "For each history view, compare its own final mixture against each of its "
                 "three children and the 4K neural reader. Values are cumulative nats. "
                 "A positive increase favors the reference. Regressions count 256-target "
                 "suffixes with an increase above 2e-9 nats.", "",
                 "| History | Reference | Worst prefix | Worst complete suffix | Regressions /40 |",
                 "|---|---|---:|---:|---:|"])
    for k in VIEWS:
        for n in (*NAMES[:3], "neural"):
            r = x["regret"][k][n]
            rows.append(f"| {k} | {n} | {r['largest']:+.6f} | {r['end']:+.6f} | {r['regressions']} |")
    rows.extend(["", "## Longest match by lookup", "",
                 "| History | Empty | 4–7 | 8–15 | 16 |", "|---|---:|---:|---:|---:|"])
    rows.extend(f"| {v} | " + " | ".join(map(str, x["bins"][v])) + " |" for v in VIEWS)
    rows.extend(["", "The original neural and sparse results reproduced. The maximum absolute "
                 f"loss difference from an independent cumulative calculation was {x['oracle_max']:.3g} nats. "
                 "The same 20 pairs informed the design. The 10,000 stratified paired resamples "
                 "describe a single training seed on these histories."])
    return "\n".join(rows)


if __name__ == "__main__":
    args = argparse.ArgumentParser(allow_abbrev=False)
    args.add_argument("result", type=Path)
    args.add_argument("--sha256", required=True)
    opt = args.parse_args()
    print(render(load(opt.result, opt.sha256)))
