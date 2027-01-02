"""Validate and display the public anonymous projection without NumPy."""

from argparse import ArgumentParser
from math import fsum, isfinite
from pathlib import Path

from ordinary_backoff import LEVELS, SOURCES, TOL, check, read, wire

from . import EFFECTS, FIELDS, HISTORY, VIEWS, header, margins, parent


def fields(x, keys):
    check(type(x) is dict and set(x) == set(keys), "wrong aggregate fields")


def close(a, b):
    check(type(a) is float and isfinite(a) and abs(a-b) <= TOL, "unreconciled contribution")


def panel(p, old, domain, n):
    fields(p, ("levels", "slots", "support", "effects"))
    fields(p["levels"], LEVELS)
    fields(p["effects"], EFFECTS)
    fields(p["slots"], ("first", "other"))
    fields(p["support"], VIEWS)

    def expected(q):
        return q["mean"] if domain is None else q["by_domain"][domain]

    for k,x in p["levels"].items():
        close(x, expected(old["levels"][k]))
    for u in p["support"].values():
        fields(u, ("exact", "short", "covered"))
        check(all(type(v) is int and v >= 0 for v in u.values())
              and u["covered"] <= u["short"] <= n-u["exact"], "incorrect support")
    if domain is None:
        check(p["support"] == old["support"], "lookup totals differ from parent")
    for slot, contrasts in p["slots"].items():
        fields(contrasts, EFFECTS)
        for k,v in contrasts.items():
            close(v, expected(old["slots"][slot][k]) if k in old["slots"][slot] else v)

    def cell(c):
        fields(c, ("n", *FIELDS))
        check(type(c["n"]) is int and 0 <= c["n"] <= n
              and all(type(c[k]) is float and isfinite(c[k]) and (c["n"] or c[k] == 0.)
                      for k in FIELDS), "bad group")
        close(c["gain"], c["current"]+c["carried"])

    for name,(left,right) in EFFECTS.items():
        x = p["effects"][name]
        groups = margins(name)
        fields(x, (*groups, "total"))
        total = x["total"]
        cell(total)
        check(total["n"] == n, "incomplete margin")
        close(total["gain"], p["levels"][left]-p["levels"][right])
        if name in old["estimates"]:
            close(total["gain"], expected(old["estimates"][name]))
        close(total["gain"], (p["slots"]["first"][name]+31*p["slots"]["other"][name])/32)
        for k,names in groups.items():
            fields(x[k], names)
            for c in x[k].values():
                cell(c)
            check(sum(c["n"] for c in x[k].values()) == n, "missing targets")
            for f in FIELDS:
                close(total[f], fsum(c[f] for c in x[k].values()))
        v = p["support"]["local" if right=="adaptive4" else "intact"]
        lengths, dist = x["length"], x["distance"]
        short_votes = sum(lengths[q]["n"] for q in ("one","two","three"))
        check(x["gate"]["four"]["n"] == v["exact"] >= lengths["four_plus"]["n"]
              and x["gate"]["short"]["n"] == v["short"] and short_votes == v["covered"]
              and lengths["unsupported"]["n"] == dist["absent"]["n"]+dist["missed"]["n"],
              "different support partition")
        for f in FIELDS:
            close(lengths["unsupported"][f], dist["absent"][f]+dist["missed"][f])
        if right == "adaptive4":
            check(dist["earlier"]["n"] == 0, "out-of-view lookup")
        if name in HISTORY:
            both = x["support"]
            check(both["neither"]["n"]+both["control_only"]["n"] == lengths["unsupported"]["n"],
                  "support transition")
            for f in FIELDS:
                close(both["neither"][f]+both["control_only"][f], lengths["unsupported"][f])
            close(x["inputs"]["same"]["current"], 0.)
        else:
            for f in FIELDS:
                close(x["gate"]["none"][f], 0.)
            check(lengths["unsupported"]["gain"] <= TOL, "gain without a target vote")
        if name == "short_keys":
            close(total["current"], p["levels"]["keyed4"]-p["levels"]["fixed4"])
            for f in FIELDS:
                close(x["gate"]["four"][f], 0.)
    more = p["effects"]["more_history"]["support"]
    check(more["both"]["n"] + more["control_only"]["n"] ==
          n - p["effects"]["sparse4"]["length"]["unsupported"]["n"],
          "different local control coverage")
    for a,b in (("sparse4", "short_keys"), ("sparse16", "more_history"), ("sparse16", "opening")):
        for k in margins(a):
            for g,c in p["effects"][a][k].items():
                check(c["n"] == p["effects"][b][k][g]["n"], "inconsistent right-hand groups")


def reconcile(result, old):
    h = header(old)
    fields(result, (*h, "pooled", "by_domain"))
    check(wire(h) == wire({k: result[k] for k in h}), "changed identity")
    fields(result["by_domain"], SOURCES)
    panel(result["pooled"], old, None, 61440)
    for name,d in result["by_domain"].items():
        panel(d, old, name, 15360)

    def join(x, parts):
        if type(x) is dict:
            for k,v in x.items():
                join(v, [p[k] for p in parts])
        elif type(x) is int:
            check(sum(parts) == x, "domain counts")
        else:
            close(x, fsum(parts)/4)
    join(result["pooled"], list(result["by_domain"].values()))
    return result


def verify(result):
    return reconcile(result, parent())


def render(result):
    p = verify(result)["pooled"]
    lines = ["# Where the sparse changes in language loss occur", "",
             "F2, step 11,778, one training seed. All sparse paths use the same native 4K scores. "
             "Each contribution divides the signed sum by **all 61,440 targets**. Positive values "
             "favor the right policy. Read each margin separately. Totals include losses on misses.",
             "", "[Decomposition](DESIGN.md) · [Parent comparison](../ordinary_backoff/TABLES.md)", ""]
    labels = dict(native4="Native 4K", keyed4="Keyed 4K", adaptive4="Adaptive 4K",
                  intact="Adaptive 16K", exchange="Exchanged 16K")
    for k,(a,b) in EFFECTS.items():
        lines.extend([f"## {labels[a]} minus {labels[b]}", "",
                      "| Right policy group | Targets | Gain | Current | Carried |",
                      "|---|---:|---:|---:|---:|"])
        def row(label,c):
            lines.append(f"| {label} | {c['n']:,} | " +
                         " | ".join(f"{c[f]:+.7f}" for f in FIELDS)+" |")
        x = p["effects"][k]
        row("Total", x["total"])
        row("Directly supported", {f:u-x["length"]["unsupported"][f] for f,u in x["total"].items()})
        distance = {"local1_32":"local 1–32", "local33_256":"local 33–256",
                    "local257_plus":"local 257+", "earlier":"earlier fragment"}
        for m,names in margins(k).items():
            for g in names:
                row(m+" / "+distance.get(g, g.replace("_"," ")), x[m][g])
        lines.extend(["", "| Domain | Gain | Supported | Unsupported | Earlier vote | Carried |",
                      "|---|---:|---:|---:|---:|---:|"])
        for d in SOURCES:
            domain = result["by_domain"][d]["effects"][k]
            total = domain["total"]
            u = domain["length"]["unsupported"]["gain"]
            vals = total["gain"], total["gain"]-u, u, domain["distance"]["earlier"]["gain"], total["carried"]
            lines.append(f"| {d} | "+" | ".join(f"{v:+.7f}" for v in vals)+" |")
        lines.append("")
    lines.extend(["The first tables use all targets. Domain rows divide by the 15,360 targets "
                  "in that domain. Supported plus unsupported equals gain. Earlier vote is "
                  "part of supported. Carried spans both groups.",
                  "", "Current holds the reference state fixed at the same step. "
                  "Native comparisons use initial sparse states. The short-key comparison uses "
                  "fixed short priors. Carried includes interactions with the current lookups.",
                  "", "Length uses the longest voting key for the observed target. "
                  "Distance uses its newest voting successor. Earlier means before the local crop. "
                  "Missed means present in the prefix without a direct vote. Absent means unseen "
                  "in the visible prefix. The support margin compares each control with intact "
                  "16K. Matching inputs compare the same winning positions and IDs or the same "
                  "empirical distributions for shorter keys.",
                  "", "These are outcome-defined descriptions on familiar development texts. "
                  "No additional hypothesis test was run. This accounting cannot establish "
                  "neural copying, distant reasoning or behavior beyond 16K.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    result = read(args.path, args.sha256)
    check(wire(result) == args.path.read_bytes(), "noncanonical aggregate")
    print(render(result), end="")
