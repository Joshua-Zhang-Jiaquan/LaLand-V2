"""Validate the aggregate without importing numerical or model dependencies."""
from argparse import ArgumentParser
from math import fsum, isfinite
from pathlib import Path

from ordinary_backoff import SOURCES, TOL, check, read, wire
from . import READERS, VIEWS, PAIRS, decide, header, inputs


def fields(x, names):
    check(type(x) is dict and set(x)==set(names), "unexpected fields")


def number(x):
    check(type(x) is float and isfinite(x) and abs(x)<1e8, "invalid number")
    return x


def near(a,b):
    check(abs(number(a)-number(b))<=TOL, "inconsistent estimate")


def limits(q):
    check(type(q) is list and len(q)==2 and number(q[0])<=number(q[1]), "bad interval")


def level(q):
    fields(q["by_domain"],SOURCES)
    near(q["mean"],fsum(number(q["by_domain"][d]) for d in SOURCES)/4.)


def validate_cell(cell,view,control):
    fields(cell,("levels","effects"))
    levels = cell["levels"]
    fields(levels,READERS)
    fields(cell["effects"],PAIRS)
    for name,x in levels.items():
        fields(x,("by_domain","mean"))
        level(x)
        check(min(x["by_domain"].values())>=0,"negative loss")
        if name=="L":
            known = control["levels"][VIEWS[view]]
            for d in SOURCES:
                near(x["by_domain"][d],known["by_domain"][d])
    for name,(a,b,den) in PAIRS.items():
        e = cell["effects"][name]
        fields(e,("by_domain","mean","ci95","percent","percent_ci95","positive",
                  "negative","ties","varied"))
        level(e)
        for d in SOURCES:
            near(e["by_domain"][d],levels[READERS[a]]["by_domain"][d]
                 -levels[READERS[b]]["by_domain"][d])
        limits(e["ci95"])
        counts = [e[q] for q in ("positive","negative","ties")]
        check(all(type(n) is int and n>=0 for n in counts) and sum(counts)==120,
              "bad pair count")
        check(type(e["varied"]) is bool, "bad variation flag")
        if e["percent_ci95"] is not None:
            limits(e["percent_ci95"])
            check(e["percent"] is not None, "missing point")
        else:
            check(not e["varied"], "missing interval")
        divisor = levels[READERS[den]]["mean"]
        if divisor>0:
            near(e["percent"],100*e["mean"]/divisor)
        else:
            check(e["percent"] is None and e["percent_ci95"] is None,
                  "invalid zero denominator")


def reconcile(data,known,counts):
    cells = data["cells"]
    fields(cells,VIEWS)
    for k,cell in cells.items():
        validate_cell(cell,k,known)
    check(wire(data["decision"])==wire(decide(cells)), "wrong decision")
    parts = data["votes"]
    fields(parts,("vote","other"))
    for name,part in parts.items():
        fields(part,("by_domain","n","levels","gain"))
        fields(part["by_domain"],SOURCES)
        fields(part["levels"],READERS)
        for d in SOURCES:
            missed = counts["by_domain"][d]["effects"]["sparse16"]["length"]["unsupported"]["n"]
            x = part["by_domain"][d]
            check(type(x) is int and x==(missed if name=="other" else 15360-missed),
                  "different vote support")
        check(type(part["n"]) is int and part["n"]==sum(part["by_domain"].values()),
              "wrong target count")
        check(all(number(v)>=0 for v in part["levels"].values()), "negative partial loss")
        near(part["gain"],part["levels"]["O"]-part["levels"]["B"])
    wide = cells["adaptive16"]
    for k in READERS:
        near(fsum(q["levels"][k] for q in parts.values()),wide["levels"][k]["mean"])
    near(fsum(q["gain"] for q in parts.values()),wide["effects"]["equal_reads"]["mean"])
    return data


def verify(data):
    check(type(data) is dict and "receipts" in data, "expected aggregate")
    fields(data["receipts"],READERS)
    meta = header(data["receipts"]["O"],data["receipts"]["B"])
    fields(data,(*meta,"cells","votes","decision"))
    check(wire({k:data[k] for k in meta})==wire(meta), "wrong reader, source or release")
    return reconcile(data,*inputs())


def render(data):
    verify(data)
    lines = ["# One read with adaptive sparse prediction", "",
             "[Protocol](DESIGN.md) · [Replay](README.md) · [Aggregate](result.json)", "",
             "F1 uses one query (O). F2 uses either the first query (B) or both queries (L). "
             "All three keep their trained pointers and use the same 3,840-ID neural prefix. "
             "The index receives up to 16,128 IDs. These are 61,440 development targets "
             "from 240 documents at seed 42, step 11,778.", "",
             "## Loss in nats per target", "",
             "| View | Reader | Overall | English | Chinese | Math | QA |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name in VIEWS:
        for k in READERS:
            x = data["cells"][name]["levels"][k]
            rest = " | ".join(f"{x['by_domain'][d]:.7f}" for d in SOURCES)
            lines.append(f"| {name} | {k} | {x['mean']:.7f} | {rest} |")
    lines += ["","## Paired loss differences", "",
              "The relative denominators for O − B, B − L and O − L are O, L and O. "
              "A positive B − L is the cost of removing the second read. The signs "
              "count positive, negative and tied pairs. Intervals use 10,000 common "
              "bootstrap draws of 30 pairs per domain.", "",
              "| View | Contrast | Difference | 95% interval | Relative % | 95% interval (%) | Signs |",
              "|---|---|---:|---:|---:|---:|---:|"]
    def ci(x):
        return f"[{x[0]:+.7f}, {x[1]:+.7f}]" if x is not None else "undefined"
    for name in VIEWS:
        for k,(a,b,_) in PAIRS.items():
            e = data["cells"][name]["effects"][k]
            pct = f"{e['percent']:+.6f}" if e["percent"] is not None else "undefined"
            signs = "/".join(str(e[p]) for p in ("positive","negative","ties"))
            lines.append(f"| {name} | {READERS[a]} − {READERS[b]} | {e['mean']:+.7f} | "
                         f"{ci(e['ci95'])} | {pct} | {ci(e['percent_ci95'])} | {signs} |")
    if data["decision"]["evaluable"]:
        yn = lambda k: "passed" if data["decision"][k] else "did not pass"
        decision = (f"The lower bound for the relative O − B gain {yn('equal_reads')} the zero threshold. "
                    f"The upper bound for the B − L cost {yn('within_margin')} the 0.10% margin. "
                    f"The joint criterion **{yn('both')}**.")
    else:
        decision = ("**Both tests are unevaluable.** At least one primary comparison "
                    "has an undefined denominator or zero estimated variation.")
    lines += ["", "## Prespecified decisions on adaptive 16K", "",
              decision+" Other views are descriptive.", "",
              "## Which predictions contributed?", "",
              "Each contribution to O − B at adaptive 16K divides by all 61,440 targets.", "",
              "| Observed ID | Targets | Contribution |", "|---|---:|---:|"]
    for k,label in (("vote","Receives a vote"),("other","No direct vote")):
        p = data["votes"][k]
        lines.append(f"| {label} | {p['n']:,} | {p['gain']:+.8f} |")
    lines += ["","Vote status uses the answer and cannot select a model. "
              "These intervals are conditional on one training seed and familiar sources. "
              "A matched read count cannot establish training causality, latency or remote recall."]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("aggregate",type=Path)
    p.add_argument("--sha256",required=True)
    a = p.parse_args()
    report = read(a.aggregate,a.sha256)
    check(wire(report)==a.aggregate.read_bytes(),"noncanonical bytes")
    print(render(report),end="")
    print("\nAggregate SHA-256 `"+a.sha256+"`")
