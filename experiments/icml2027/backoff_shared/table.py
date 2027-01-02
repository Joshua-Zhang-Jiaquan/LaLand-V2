"""Check the witnessed public aggregate and render the fixed panel. No model imports."""
from argparse import ArgumentParser
import json
from math import fsum, isfinite, log
from pathlib import Path

from . import ARMS, DOMAINS, PAIRS, READERS, RULES, TOL, check_file, decision, header, parent, require

CODE = "af2e457092987f75bb62ad005371f88ebb7b45357cc7f41d749e4fa7898881bc"
BYTES = (4479,3867,3721,3245)
SIGNS = ("positive", "negative", "ties")


def unique(items):
    d = dict(items)
    require(len(d)==len(items), "duplicate key")
    return d


def keys(d, names):
    require(type(d) is dict and set(d)==set(names), "unexpected fields")


def exact(x, y):
    require(json.dumps(x, sort_keys=True, allow_nan=False)==json.dumps(y, sort_keys=True, allow_nan=False),
            "inconsistent identity, anchor or decision")


def count(x, maximum=16):
    require(type(x) is int and 0 <= x <= maximum, "invalid count")
    return x


def number(x):
    require(type(x) is float and isfinite(x), "expected finite float")
    return x


def values(e):
    return (e["mean"], *(e["by_domain"][k] for k in DOMAINS))


def interval(x):
    require(type(x) is list and len(x)==2 and number(x[0])<=number(x[1]), "invalid bounds")
    return x


def cell(x, *, level=False, primary=False):
    keys(x, {"mean","ci95","by_domain","leave_one_out",*SIGNS} | ({"band95"} if primary else set()))
    keys(x["by_domain"], DOMAINS)
    omit = x["leave_one_out"]
    keys(omit, (*SIGNS, "min", "max"))
    mean, *domains = map(number, values(x))
    lo, hi = interval(x["ci95"])
    a, b = number(omit["min"]), number(omit["max"])
    require(a<=b and abs(mean-fsum(domains)/4)<1e-12, "domain means or omissions")
    for row in x, omit:
        require(sum(count(row[k]) for k in SIGNS)==16, "missing text or omission")
    require((a<0)==bool(omit["negative"]) and (b>0)==bool(omit["positive"]), "omission signs")
    for sign, k in ((1,"positive"),(-1,"negative")):
        need = sum(sign*z>1e-12 for z in domains)
        require(x[k]>=need and (x[k] or max(sign*z for z in (lo,hi,a,b))<1e-12),
                "inconsistent document directions")
    if level:
        require(min(mean,*domains,lo,a)>=0, "negative rate")


def difference(x, a, b):
    for v, left, right in zip(values(x),values(a),values(b),strict=True):
        require(abs(v-(left-right))<1e-12, "inconsistent paired effect")


def work(w, old):
    keys(w, {"four_queries","four_entries","short_queries","short_entries","misses",
             "four_votes","four_kept","four_active","four_correct","covered","short_votes"}
         | {f"{k}_{j}" for k in ("active","votes","correct") for j in (1,2,3)})
    for x in w.values():
        count(x,196512)
    for arm in ARMS:
        ref = old["readers"][arm]["audit"]["coverage"]
        for k,v in (("four_votes","candidates"),("four_kept","ties_kept"),("four_active","active"),
                    ("four_correct","correct"),("misses","inactive")):
            require(w[k]==ref[v], "four-key lookup changed")
    m = w["misses"]
    require(w["four_queries"]==4096==w["four_active"]+m and w["four_entries"]==65472
            and w["short_entries"]==196512 and w["short_queries"]==3*m, "lookup budget")
    n, s, hits = m, 4*m, []
    for j in (1,2,3):
        a, v, c = (w[f"{name}_{j}"] for name in ("active","votes","correct"))
        require(c<=a<=n and a<=v<=min(4*a,s), "invalid short-key work")
        n, s = a, v
        hits.append(c)
    require(max(hits)<=w["covered"]<=min(sum(hits),w["active_1"])
            and w["short_votes"]==sum(w[f"votes_{j}"] for j in (1,2,3)), "support or total")


def check(d, old):
    identity = header(old)
    require(identity["implementation"]==CODE, "unreviewed scoring code")
    keys(d, (*identity,"readers","work","radius","decision","gaps","narrowing"))
    exact({k:d[k] for k in identity},identity)
    work(d["work"],old)
    keys(d["readers"],READERS)
    radius = number(d["radius"])
    require(radius>=0, "negative radius")
    for name, item in d["readers"].items():
        keys(item, ("levels","audit",*PAIRS))
        levels = item["levels"]
        keys(levels,RULES)
        for x in levels.values():
            cell(x,level=True)
        ref = old["qwen"] if name=="Qwen" else old["readers"][name]["native"]
        for k in ("base","posterior"):
            exact(levels[k],ref[k])
        for k,(a,b) in PAIRS.items():
            cell(item[k],primary=k=="gain")
            difference(item[k],levels[a],levels[b])
        e, audit = item["gain"], item["audit"]
        keys(audit, ("prefixes","worst_prefix","max_error","wins","losses"))
        p = number(audit["worst_prefix"])
        require(count(audit["prefixes"],4096)==4096 and 0<=p<=log(2)+TOL
                and 0<=number(audit["max_error"])<TOL, "uncertified prefix losses")
        wins = count(audit["wins"],d["work"]["covered"])
        require(wins+count(audit["losses"],4096)<=d["work"]["active_1"], "impossible token gains")
        for n, x, y in zip(BYTES,values(e)[1:],values(item["tracking"])[1:],strict=True):
            require(x>=-4*p/(n*log(2))-1e-12 and y>=-4/n-1e-12, "prefix bound exceeded")
        m = e["mean"]
        require(interval(e["band95"])==[m-radius,m+radius]
                and m+radius+TOL >= e["ci95"][0] and m-radius-TOL <= e["ci95"][1],
                "wrong simultaneous interval")
    exact(d["decision"],decision(d["readers"]))
    keys(d["gaps"],RULES)
    f, q = (d["readers"][k] for k in ("F2","Qwen"))
    for k, gap in d["gaps"].items():
        cell(gap)
        difference(gap,f["levels"][k],q["levels"][k])
        if k in ("base","posterior"):
            exact(gap,old["readers"]["F2"]["gap"][k])
    cell(d["narrowing"])
    difference(d["narrowing"],d["gaps"]["keyed"],d["gaps"]["adaptive"])
    difference(d["narrowing"],f["gain"],q["gain"])


def verify(path, expected):
    d = json.loads(check_file(Path(path), expected),object_pairs_hook=unique)
    check(d,parent())
    return d


def ci(pair):
    return f"[{pair[0]:+.6f}, {pair[1]:+.6f}]"


def row(*args):
    return "| " + " | ".join(str(v) for v in args) + " |"


def render(path, expected):
    data = verify(path,expected)
    d, w, r = (data[k] for k in ("decision","work","readers"))
    labels = {k:("Qwen3.5-4B" if k=="Qwen" else k) for k in READERS}
    def verdict(k):
        return "lower" if k in d["positive"] else "higher" if k in d["negative"] else "unresolved"
    def metric(x):
        return f"{x['mean']:+.6f} {ci(x['ci95'])}"
    decision_text = "met" if d["all_positive"] else "unmet"
    lines = [
        "# Short-key backoff on shared 4K text", "",
        "[Design](DESIGN.md) · [Replay](README.md) · [Frozen comparison](../shared_stages/evidence/all-11778.json)", "",
        f"The criterion for improvements on every reader was **{decision_text}**. "
        f"Of the five readers, {len(d['positive'])} showed lower loss under the simultaneous "
        f"intervals, {len(d['negative'])} showed higher loss and {len(d['unresolved'])} "
        "had an inconclusive result.", "",
        "Each reader saw the same 3,840 prefix tokens and 256 targets on 16 development texts. "
        "Rates are bits per UTF-8 target byte, averaging four within-domain ratios equally. "
        "Lower is better. The four students trained for 10B positions. Qwen is the unchanged "
        "external reference.", "",
        row("Reader","Native","Online","Keyed","Fixed backoff","Adaptive"),
        "|---|---:|---:|---:|---:|---:|"]
    for k in READERS:
        lines.append(row(labels[k],*(f"{r[k]['levels'][p]['mean']:.6f}" for p in RULES)))
    lines += ["", "## Incremental gain over keyed prediction", "",
        "Positive values favor adaptive backoff. The common 95% radius across five readers is "
        f"{data['radius']:.6g}. A lower bound strictly above zero supports lower adaptive loss. "
        "A negative upper bound supports higher loss.", "",
        row("Reader","Gain","Paired 95%","Joint 95%","Adaptive loss","Texts + / − / =","Omit one"),
        "|---|---:|---:|---:|---|---:|---:|"]
    for k in READERS:
        e = r[k]["gain"]
        o = e["leave_one_out"]
        lines.append(row(labels[k],f"{e['mean']:+.6f}",ci(e["ci95"]),ci(e["band95"]),verdict(k),
                         " / ".join(str(e[z]) for z in SIGNS),ci((o["min"],o["max"]))))
    lines += ["", "## Domain gains and secondary contrasts", "",
        "Tracking is online minus keyed. Adaptation is fixed minus adaptive. These intervals "
        "are pointwise. Each domain has four texts.", "",
        row("Reader","English","Chinese","Math","QA","Tracking [95%]","Adaptation [95%]"),
        "|---|---:|---:|---:|---:|---:|---:|"]
    for k in READERS:
        lines.append(row(labels[k],*(f"{v:+.6f}" for v in values(r[k]["gain"])[1:]),
                         metric(r[k]["tracking"]),metric(r[k]["adaptation"])))
    lines += ["", "## F2 relative to Qwen3.5-4B", "",
        "F2 minus Qwen on identical policies. Positive gaps favor Qwen. All gaps are descriptive.", "",
        row("Policy","Gap [paired 95%]"),"|---|---:|"]
    for k, label in zip(RULES,("Native","Online","Keyed","Fixed backoff","Adaptive"),strict=True):
        lines.append(row(label,metric(data["gaps"][k])))
    lines += ["", "Keyed gap minus adaptive gap was "+metric(data["narrowing"])+
              ". Positive values mean a smaller gap.", "", "## Support and work", "",
              "Online and keyed share one four-ID lookup. Tracking updates position weights. "
              "Only exact misses query the three shorter keys. A vote is a returned posting. "
              "Correct support means at least one vote for the observed token after any "
              "longest-match filtering.", "",
              row("Key length","Queries","Active","Votes","Kept","Correct support"),
              "|---|---:|---:|---:|---:|---:|",
              row(4,4096,*(w["four_"+k] for k in ("active","votes","kept","correct")))]
    for j in (1,2,3):
        v = w[f"votes_{j}"]
        lines.append(row(j,w["misses"],w[f"active_{j}"],v,v,w[f"correct_{j}"]))
    lines += ["", f"Across {w['misses']:,} misses, backoff added {w['short_queries']:,} logical queries "
              f"and {w['short_votes']:,} returned postings. At least one short key was active on "
              f"{w['active_1']:,} targets and covered the answer on {w['covered']:,}. "
              f"The index processed {w['four_entries']:,} four-ID entries and {w['short_entries']:,} "
              "additional short-key entries including prefix and suffix updates. Counts are per panel, "
              "shared across readers. They omit sorting, state arithmetic, validation and model work.", "",
              "## Prefix checks", "",
              "Wins and losses compare adaptive with keyed predictions on individual tokens at "
              "1e-12 nats tolerance. Every adaptive sequence mixture starts with half its mass "
              "on keyed prediction. Its cumulative loss from reset can exceed keyed loss by at "
              "most log(2) nats. This guarantee excludes arbitrary interior spans and the fixed prior.", "",
              row("Reader","Wins","Losses","Prefixes","Max excess (nats)","Max score error"),
              "|---|---:|---:|---:|---:|---:|"]
    for name in READERS:
        a = r[name]["audit"]
        lines.append(row(labels[name],a["wins"],a["losses"],a["prefixes"],
                         f"{a['worst_prefix']:.8f}",f"{a['max_error']:.3g}"))
    lines += ["", "All comparisons share 10,000 paired resamples of whole texts within domain, "
              "recomputing byte denominators. The simultaneous radius uses the 95th percentile of "
              "the largest absolute centered primary error. The intervals omit model seed variation "
              "and repeated use of these development texts. This 4K diagnostic provides no estimate "
              "of distant-context value, learned attention improvement or serving speed.", "",
              "Aggregate SHA-256 " + expected]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path",type=Path)
    parser.add_argument("--sha256",required=True)
    args = parser.parse_args()
    print(render(args.path,args.sha256))
