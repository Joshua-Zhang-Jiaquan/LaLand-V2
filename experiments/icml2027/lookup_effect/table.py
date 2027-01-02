"""Authenticate the development aggregate and reconcile effects with all cell means."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

from ordinary_backoff import SOURCES, check, read, wire
from . import contrasts, meta, parent


def _number(x):
    return type(x) is float and isfinite(x)


def _close(a,b):
    check(_number(a) and abs(a-b)<2e-12,"changed effect or interval")


def _interval(pair,m,r):
    check(type(pair) is list and len(pair)==2,"two endpoints required")
    _close(pair[0],m-r)
    _close(pair[1],m+r)


def cells(levels):
    result = {}
    for d in ("mean",*SOURCES):
        result[d] = contrasts({k:(z["mean"] if d=="mean" else z["by_domain"][d])
                               for k,z in levels.items()})
    return result


def validate(data):
    h = meta()
    check(set(data)==set(h)|{"critical","radius","effects"} and
          wire({k:data[k] for k in h})==wire(h),"wrong source, design or fields")
    expected = cells(parent()["levels"])
    e = data["effects"]
    q,r = data["critical"],data["radius"]
    check(_number(q) and _number(r) and 0<q<=20 and r>0 and
          type(e) is dict and set(e)==set(expected["mean"]),"incomplete family")
    for k,z in e.items():
        check(set(z)=={"mean","scale","by_domain","band95","unscaled95",
                       "positive","negative","ties"} and set(z["by_domain"])==set(SOURCES),
              "wrong contrast schema")
        m,s = z["mean"],z["scale"]
        _close(m,expected["mean"][k])
        for d in SOURCES:
            _close(z["by_domain"][d],expected[d][k])
        _close(m,sum(z["by_domain"].values())/4)
        counts = [z[k] for k in ("positive","negative","ties")]
        check(all(type(c) is int and c>=0 for c in counts) and sum(counts)==120,
              "wrong pair count")
        check(_number(s) and (s==0 or s>1e-15),"wrong fixed scale")
        if s>0:
            _interval(z["band95"],m,q*s)
        else:
            check(z["band95"] is None,"zero scale band")
        _interval(z["unscaled95"],m,r)
    return data


def render(data):
    z = validate(data)
    names = list(cells(parent()["levels"])["mean"])
    lines = [
        "# Does calibration change the value of earlier text?",
        "",
        "[Design](DESIGN.md) · [Method](README.md) · [Original calibration comparison](../calibrated_cache/TABLES.md)",
        "",
        "F2, seed 42, 240 development documents and 61,440 targets. The neural input stays at 4K. "
        "A denotes original adaptive prediction, C uses calibrated rates, and F uses constant rates with C’s pooling.",
        "",
        "Crop and swap rows subtract intact loss from control loss. The C minus A and C minus F rows "
        "compare those effects directly. Positive differences favor C for the two intact rows.",
        "",
        "| Contrast | Nats per target | Joint 95% | Unscaled 95% | Pairs + / − / = |",
        "|---|---:|---:|---:|---:|",
    ]
    def fmt(x):
        return f"[{x[0]:+.7f}, {x[1]:+.7f}]" if x else "unavailable"

    for k in names:
        d = z["effects"][k]
        lines.append(f"| {k} | {d['mean']:+.7f} | {fmt(d['band95'])} | {fmt(d['unscaled95'])} | "
                     f"{d['positive']} / {d['negative']} / {d['ties']} |")
    lines += ["",f"The joint critical value is {z['critical']:.6f}. The two bands use the same 10,000 "
              "within-domain resamples of 120 reciprocal pairs. The first divides centered errors by each "
              "contrast’s fixed bootstrap standard deviation. The other uses a common absolute radius.",
              "", "## Domain means", "",
              "| Contrast | English | Chinese | Math | QA |", "|---|---:|---:|---:|---:|"]
    for k in names:
        row = z["effects"][k]["by_domain"]
        lines.append(f"| {k} | "+" | ".join(f"{row[d]:+.7f}" for d in SOURCES)+" |")
    lines += ["","This follow-up was specified after seeing the means. It preserves all original decisions. "
              "The comparison with F holds pooling fixed but bundles rate priors with online adaptation. "
              "None of the histories extends beyond 16K."]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("path",type=Path)
    p.add_argument("--sha256",required=True)
    args = p.parse_args()
    print(render(read(args.path,args.sha256)),end="")
