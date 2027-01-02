"""Check a pinned public aggregate and display the registered decisions."""

from argparse import ArgumentParser
from math import fsum, isfinite, log
from pathlib import Path

from ordinary_backoff import LEVELS, SOURCES, TOL, check, read, wire

from .schema import (AUDITS, CACHED, CONTRASTS, DIAG, GAINS, ORDER, VIEWS, WORK,
                     cost, decision, header, parent)


def _fields(x, names):
    check(type(x) is dict and set(x)==set(names), "changed aggregate fields")


def _num(x):
    check(type(x) is float and isfinite(x), "expected finite float")
    return x


def _count(x):
    check(type(x) is int and x>=0, "expected nonnegative count")
    return x


def _close(a, b):
    check(abs(_num(a)-b) <= TOL, "unreconciled estimate")


def _level(x):
    _fields(x["by_domain"], SOURCES)
    _close(x["mean"],fsum(map(_num,x["by_domain"].values()))/4)


def _value(x,d):
    return x["by_domain"][d]


def _view(x,name,old,levels):
    _fields(x,("counts","cost","contributions","audit"))
    c = x["counts"]
    _fields(c,WORK)
    for v in c.values():
        _count(v)
    for k,u in old["support"][name].items():
        check(c[k]==u, "different gate counts")
    check(wire(cost(name,c))==wire(x["cost"]), "work differs")
    check(c["four_covered"]<=c["exact"]<=c["kept"]<=c["returned"]<=4*c["exact"]
          and c["short"]==c["active_1"]>=c["active_2"]>=c["active_3"]
          and max(c[f"covered_{j}"] for j in (1,2,3))<=c["covered"]
          <=sum(c[f"covered_{j}"] for j in (1,2,3)), "bad lookup coverage")
    for j in (1,2,3):
        n = c[f"active_{j}"]
        check(c[f"covered_{j}"]<=n<=c[f"returned_{j}"]<=4*n, "bad short counts")
    check(x["cost"]["active_gates"]<=c["atoms"]<=x["cost"]["votes"], "atom count")
    audit = x["audit"]
    _fields(audit,AUDITS)
    for k in AUDITS:
        bound = 0. if k=="max_error" else log(4) if k in AUDITS[1:3] else log(16)
        check(0 <= _num(audit[k]) <= bound+TOL, "analytical check failed")
    check(max(audit["short_excess"],audit["exact_excess"],audit["native_excess"])
          <=audit["pair_excess"]+TOL, "inconsistent prefix regret")
    q = x["contributions"]
    _fields(q,GAINS)
    for v in q.values():
        _fields(v,("mean","by_domain"))
        _level(v)
    for d in SOURCES:
        for k,level in (("adaptive","adaptive4" if name=="local" else name),("native","native4")):
            diff = _value(levels[level],d)-_value(levels[CACHED[VIEWS.index(name)]],d)
            _close(_value(q[k+"_supported"],d)+_value(q[k+"_unsupported"],d),diff)
        check(_value(q["native_unsupported"],d)<=TOL, "gain outside support")


def reconcile(z,old):
    h = header(old)
    _fields(z,(*h,"levels","views","diagnostic","critical","radius","contrasts","decision"))
    check(wire(h)==wire({k:z[k] for k in h}), "reader or implementation mismatch")
    levels = z["levels"]
    _fields(levels,ORDER)
    for k,x in levels.items():
        _fields(x,("mean","by_domain"))
        _level(x)
        check(min(x["by_domain"].values())>= -TOL, "negative loss")
        for d in SOURCES:
            if k in LEVELS:
                _close(_value(x,d), _value(old["levels"][k],d))
            if k in CACHED:
                check(_value(x,d)-_value(levels["native4"],d)<=log(16)/256+TOL, "prefix bound")
    _fields(z["views"],VIEWS)
    for name,v in z["views"].items():
        _view(v,name,old,levels)
    m = z["diagnostic"]
    _fields(m,DIAG)
    for v in m.values():
        check(_count(v) <= old["support"]["intact"]["exact"], "bad carry coverage")
    check(m["distribution_changes"]<=m["inherited"]
          and m["loss_changes"]<=z["views"]["intact"]["counts"]["four_covered"],
          "bad diagnostic count")
    check(min(_num(z["critical"]),_num(z["radius"]))>=0, "invalid critical values")
    _fields(z["contrasts"],CONTRASTS)
    for name,(a,b) in CONTRASTS.items():
        x = z["contrasts"][name]
        _fields(x,("mean","by_domain","scale","positive","negative","ties","ci95",
                   "band95","sensitivity95"))
        _level(x)
        check(sum(_count(x[k]) for k in ("positive","negative","ties"))==120, "bad signs")
        for d in SOURCES:
            _close(_value(x,d),_value(levels[a],d)-_value(levels[b],d))
        check(_num(x["scale"])==0. or x["scale"]>1e-15, "bad scale")
        for key,radius in (("ci95",None),("band95",z["critical"]*x["scale"]),
                           ("sensitivity95",z["radius"])):
            pair = x[key]
            check(type(pair) is list and len(pair)==2 and _num(pair[0])<=_num(pair[1]),
                  "invalid interval")
            if radius is not None:
                _close(pair[0],x["mean"]-radius)
                _close(pair[1],x["mean"]+radius)
    check(wire(z["decision"])==wire(decision(z["contrasts"])), "changed decision")
    return z


def prior_votes():
    from repeat_contribution import HERE
    from repeat_contribution.table import verify as validate
    pin = "ac924d1ba670b690631fb1a369d8611eafd5c552d65f203599e98c57c4eabe12"
    return validate(read(HERE/"result.json",pin))


def verify_votes(data,counts):
    check(counts["terms"]==data["terms"] and counts["parent"]==data["parent"],
          "different original predictions")
    effects = counts["pooled"]["effects"]
    for name,key in (("local","sparse4"),("intact","sparse16")):
        view = data["views"][name]
        other = effects[key]["length"]["unsupported"]
        check(view["cost"]["supported"]==61440-other["n"], "wrong total support")
        q = view["contributions"]
        for d in SOURCES:
            original = counts["by_domain"][d]["effects"][key]["length"]["unsupported"]["gain"]
            _close(_value(q["native_unsupported"],d)-_value(q["adaptive_unsupported"],d),original)
    exchange = effects["opening"]["support"]
    check(data["views"]["exchange"]["cost"]["supported"]==
          exchange["both"]["n"]+exchange["control_only"]["n"], "wrong exchanged support")
    return data


def verify(data):
    return verify_votes(reconcile(data,parent()),prior_votes())


def render(data):
    z = verify(data)
    verdict = z["decision"]
    history = "supported" if verdict["extra_history"] else "unresolved"
    direction = {"gain":"lower loss", "loss":"higher loss", "unresolved":"an unresolved effect"}
    fmt = lambda pair: f"[{pair[0]:+.7f}, {pair[1]:+.7f}]"
    text = [
        "# Calibrating the cache and allocating probability across sources", "",
        "[Design](DESIGN.md) · [Replay](README.md) · [Original panel](../ordinary_backoff/TABLES.md)", "",
        "F2 at 10B positions, one seed, 240 reused development documents and 61,440 targets. "
        "Every path uses the native 4K probabilities including the trained pointer. "
        "Widths refer to the extra lookup. Lower NLL is better.", "",
        f"Calibration versus original adaptive 16K shows **{direction[verdict['calibration']]}**. "
        f"The original allocation versus uniform carry shows **{direction[verdict['address']]}**. "
        f"The two-control test of additional history is **{history}**.", "",
        "| Nats per target | Overall | English | Chinese | Math | QA |",
        "|---|---:|---:|---:|---:|---:|"]
    labels = dict(zip(ORDER, ("Native 4K","Online 4K","Keyed 4K","Fixed short priors 4K",
             "Original adaptive 4K","Original adaptive 16K","Original exchanged",
             "Calibrated 4K","Calibrated 16K","Calibrated exchanged",
             "Constant 4K","Constant 16K","Constant exchanged","Redistributed 16K"),strict=True))
    for name in ORDER:
        v = z["levels"][name]
        text.append("| "+labels[name]+" | "+" | ".join(
            f"{u:.7f}" for u in [v["mean"],*[_value(v,d) for d in SOURCES]])+" |")
    text.extend(["","## Matched differences","",
                 "Positive values favor the second policy. Only the standardized simultaneous "
                 "bands determine the decisions. The other intervals are descriptive.", "",
                 "| Difference | Gain | Standardized 95% | Unscaled 95% | Pointwise 95% | Pairs + / − / = |",
                 "|---|---:|---:|---:|---:|---:|"])
    for name,(a,b) in CONTRASTS.items():
        v = z["contrasts"][name]
        text.append(f"| {labels[a]} − {labels[b]} | {v['mean']:+.7f} | {fmt(v['band95'])} | "
                    f"{fmt(v['sensitivity95'])} | {fmt(v['ci95'])} | "
                    f"{v['positive']} / {v['negative']} / {v['ties']} |")
    text.extend(["",f"The standardized critical value is {z['critical']:.6f}. "
                 "All four differences use the same 10,000 draws of whole reciprocal pairs "
                 "within domains. A zero scale gives no directional claim.","",
                 "| Difference | English | Chinese | Math | QA | Bootstrap SD |",
                 "|---|---:|---:|---:|---:|---:|"])
    for k in CONTRASTS:
        v=z["contrasts"][k]
        text.append("| "+k+" | "+" | ".join(f"{_value(v,d):+.7f}" for d in SOURCES)
                    +f" | {v['scale']:.7f} |")
    text.extend(["","## Shared lookup work and support","",
                 "Each row includes 61,440 four-key queries. Short queries count all three "
                 "lengths on a miss. Gains against native divide each signed sum by all targets.", "",
                 "| View | Four hits | Short queries | Votes | Supported | Supported gain | Other gain | "
                 "Worst prefix vs native |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for k in VIEWS:
        x=z["views"][k]
        c=x["cost"]
        q=x["contributions"]
        text.append(f"| {k} | {x['counts']['exact']:,} | {c['short_queries']:,} | {c['votes']:,} | "
                    f"{c['supported']:,} | {q['native_supported']['mean']:+.7f} | "
                    f"{q['native_unsupported']['mean']:+.7f} | {x['audit']['native_excess']:.7f} |")
    text.extend(["","Gains below compare the original adaptive policy to calibration, dividing "
                 "each contribution by all targets. The last two columns give the maximum "
                 "cumulative excess in nats and the largest numerical discrepancy.", "",
                 "| View | Supported | Unsupported | Best pair of fractions | Audit error |",
                 "|---|---:|---:|---:|---:|"])
    for k in VIEWS:
        v = z["views"][k]
        q = v["contributions"]
        text.append(f"| {k} | {q['adaptive_supported']['mean']:+.7f} | "
                    f"{q['adaptive_unsupported']['mean']:+.7f} | {v['audit']['pair_excess']:.7f} | "
                    f"{v['audit']['max_error']:.3g} |")
    m=z["diagnostic"]
    text.extend(["",f"The original trajectory inherited address credit at {m['inherited']:,} targets. "
                 f"Uniform redistribution changed {m['distribution_changes']:,} pooled distributions "
                 f"and {m['loss_changes']:,} observed losses at tolerance 10⁻¹². This diagnostic "
                 "keeps the original update, copy mass and lookup. It isolates assignment of credit "
                 "at the current step.", "",
                 "Calibration needs eight log weights and no carried addresses. The original "
                 "uses up to ten scalar weights and four positions. Both still need the lookup "
                 "tables. Equal posting counts establish neither equal time nor serving speed. "
                 "Both overlays can increase native probability only on directly supported IDs. "
                 "This development comparison cannot establish reasoning or generalization.", ""])
    return "\n".join(text)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("path",type=Path)
    p.add_argument("--sha256",required=True)
    args = p.parse_args()
    data = read(args.path,args.sha256)
    check(wire(data) == args.path.read_bytes(), "noncanonical bytes")
    print(render(data),end="")
