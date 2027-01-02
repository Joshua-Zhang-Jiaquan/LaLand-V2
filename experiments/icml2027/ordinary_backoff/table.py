"""Validate the public projection and render the paired estimates."""
import argparse
import math
from pathlib import Path

from . import CONTRASTS, LEVELS, SOURCES, TOL, check, decisions, read, wire
from .identity import header


def _fields(o, keys):
    check(type(o) is dict and set(o) == set(keys), "wrong fields")


def _num(x):
    check(type(x) is float and math.isfinite(x) and abs(x)<1e6, "expected a finite scalar")
    return x


def _close(x, y):
    check(abs(_num(x)-float(y)) <= TOL, "inconsistent estimate")


def _pair(q):
    check(type(q) is list and len(q)==2 and _num(q[0]) <= _num(q[1]), "bad interval")


def _average(x):
    _fields(x["by_domain"], SOURCES)
    _close(x["mean"],math.fsum(_num(x["by_domain"][d]) for d in SOURCES)/4)


def _summary(x, band=None):
    keys = ("mean","by_domain","ci95","positive","negative","ties","trimmed","after_trim")
    _fields(x, keys if band is None else (*keys,"band95"))
    _pair(x["ci95"])
    _average(x)
    check(all(type(x[n]) is int and x[n] >= 0 for n in ("positive","negative","ties","trimmed"))
          and x["positive"]+x["negative"]+x["ties"]==120 and x["trimmed"]==min(3,x["positive"]),
          "inconsistent pair counts")
    check(_num(x["after_trim"]) <= x["mean"]+TOL, "invalid trimming")
    if not x["trimmed"]:
        _close(x["after_trim"],x["mean"])
    if band is not None:
        _pair(x["band95"])
        for value,sign in zip(x["band95"],(-1,1),strict=True):
            _close(value,x["mean"] + sign*band)


def validate(data):
    check(type(data) is dict, "expected one report")
    meta = header(data.get("terms"))
    _fields(data,(*meta,"deviation","levels","estimates","slots","decision","radius","prefix","support"))
    check(wire({k:data[k] for k in meta})==wire(meta), "wrong reader, split, protocol or inputs")
    check(0<=_num(data["deviation"])<1e-5 and _num(data["radius"])>=0, "bad rounding or radius")
    table = data["levels"]
    _fields(table,(*LEVELS,"native16"))
    for v in table.values():
        _fields(v,("mean","by_domain"))
        _average(v)
        check(min(v["by_domain"].values())>=-TOL, "negative NLL")
    for a,b in (("native4","online4"),("online4","keyed4"),("keyed4","adaptive4")):
        for d in SOURCES:
            check(table[b]["by_domain"][d]-table[a]["by_domain"][d]<=math.log(2)/256+TOL,
                  "mixture exceeded cumulative bound")
    _fields(data["estimates"],CONTRASTS)
    _fields(data["slots"],("first","other"))
    for k in data["slots"].values():
        _fields(k,tuple(CONTRASTS)[:-1])
    for key,(left,right) in CONTRASTS.items():
        x = data["estimates"][key]
        _summary(x,data["radius"])
        for d in SOURCES:
            _close(x["by_domain"][d],table[left]["by_domain"][d]-table[right]["by_domain"][d])
        if key=="neural":
            continue
        first, other = (data["slots"][s][key] for s in ("first","other"))
        _summary(first)
        _summary(other)
        for d in SOURCES:
            _close(x["by_domain"][d],(first["by_domain"][d]+31*other["by_domain"][d])/32)
    check(wire(data["decision"]) == wire(decisions(data["estimates"])), "changed decision")
    a = data["prefix"]
    _fields(a,("error","online","tracker","adaptive"))
    check(0<=_num(a["error"])<TOL and all(0<=_num(a[k])<=math.log(2)+TOL
          for k in ("online","tracker","adaptive")), "invalid prefix check")
    _fields(data["support"],("local","intact","exchange"))
    for c in data["support"].values():
        _fields(c,("exact","short","covered"))
        check(all(type(u) is int and u>=0 for u in c.values()) and c["covered"]<=c["short"]
              and c["short"]+c["exact"]<=61440, "bad lookup coverage")
    return data


LABELS = dict(native4="Native 4K", online4="Online 4K", keyed4="Keyed 4K",
              fixed4="Fixed 4K", adaptive4="Adaptive 4K", intact="Adaptive 16K",
              exchange="Exchanged 16K", native16="Native 16K")


def interval(x):
    return f"[{x[0]:+.6f}, {x[1]:+.6f}]"


def render(data):
    z = validate(data)
    status = lambda k: "yes" if z["decision"][k] else "unresolved"
    lines = [
        "# How much context does the sparse reader need?", "",
        "[Decision rule](DESIGN.md) · [Method](README.md) · [Aggregate](result.json)", "",
        "F2 at 10B positions, seed 42. The 240 ordinary documents exclude the 16 sources "
        "in the earlier comparison. There are 60 per domain and 61,440 scored targets. "
        "Each sparse policy uses the same 4K neural likelihoods. Only the index gets more "
        "text. Native 16K extends neural input and has no extra continuation index.", "",
        "| Supported under the simultaneous intervals | Result |",
        "|---|---|", f"| Shorter keys improve the 4K policy | {status('short_keys')} |",
        f"| Additional index history helps against both controls | {status('extra_history')} |",
        f"| Sparse 16K scores below native 16K | {status('below_native16')} |",
        f"| All criteria | {status('all_pass')} |","",
        "## Conditional language loss", "",
        "Values are nats per target. Lower is better.", "",
        "| Policy | Overall | English | Chinese | Math | QA |","|---|---:|---:|---:|---:|---:|"]
    for name,label in LABELS.items():
        a=z["levels"][name]
        lines.append("| "+label+" | "+" | ".join(f"{u:.6f}" for u in
                     [a["mean"],*[a["by_domain"][d] for d in SOURCES]])+" |")
    lines.extend(["","## Paired comparisons", "",
        "Positive differences favor the policy on the right. The last column removes up to "
        "three largest positive pairs as a sensitivity check. Primary estimates include all pairs.", "",
        "| Difference | Mean | Paired 95% | Simultaneous 95% | Pairs + / − / = | After trim |",
        "|---|---:|---:|---:|---:|---:|"])
    for key,(a,b) in CONTRASTS.items():
        x=z["estimates"][key]
        lines.append(f"| {LABELS[a]} − {LABELS[b]} | {x['mean']:+.6f} | {interval(x['ci95'])} | "
                     f"{interval(x['band95'])} | {x['positive']} / {x['negative']} / {x['ties']} | "
                     f"{x['after_trim']:+.6f} ({x['trimmed']}) |")
    lines.extend(["","## Block position and domain", "",
        "First positions cover 1,920 targets. Later positions cover 59,520. Only a mean "
        "is available for each native 16K suffix.","",
        "| Difference | First | Later | English | Chinese | Math | QA |", "|---|---:|---:|---:|---:|---:|---:|"])
    for key,(a,b) in CONTRASTS.items():
        row=[]
        for s in ("first","other"):
            row.append("—" if key=="neural" else f"{z['slots'][s][key]['mean']:+.6f}")
        row.extend(f"{z['estimates'][key]['by_domain'][d]:+.6f}" for d in SOURCES)
        lines.append("| "+LABELS[a]+" − "+LABELS[b]+" | "+" | ".join(row)+" |")
    lines.extend(["","## Index coverage", "",
        "Short queries run only after a four-ID miss. The covered column counts accepted "
        "tokens among those votes, before weighting.", "",
        "| View | Four-ID hit | Any shorter key | Covered |","|---|---:|---:|---:|"])
    for key in ("local","intact","exchange"):
        x=z["support"][key]
        lines.append(f"| {key} | {x['exact']:,} | {x['short']:,} | {x['covered']:,} |")
    lines.extend(["",
        f"The analysis resamples 30 reciprocal pairs per domain 10,000 times. The common radius is "
        f"{z['radius']:.6f} nats. The largest absolute discrepancy from the likelihood oracles "
        f"is {z['prefix']['error']:.3g} nats. The largest cumulative loss increase for the "
        f"adaptive step from reset is {z['prefix']['adaptive']:.6f} nats, bounded by log(2).", "",
        "These are repeated development measurements. The intervention can change how "
        "coherent the opening is. It cannot identify neural use of distant information or "
        "establish generic language improvement, serving cost or usefulness at 524K.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("path",type=Path)
    parser.add_argument("--sha256",required=True)
    args = parser.parse_args()
    result = read(args.path,args.sha256)
    check(wire(result)==args.path.read_bytes(), "noncanonical bytes")
    print(render(result),end="")
