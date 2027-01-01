"""Check aggregate coverage, earlier controls and sign conventions using stdlib only."""
from argparse import ArgumentParser
from pathlib import Path

from pair_access.table import keys, need
from . import FIELDS, HEADS, OLD, decision, parent, ref


def verify(d, prior):
    keys(d, (*FIELDS, "geometry", "fits", "namespaces", "replica_unseen"))
    for k, v in FIELDS.items():
        need(type(d[k]) is type(v) and d[k] == v)
    ref._digest(d["geometry"])
    keys(d["fits"], HEADS)
    for k, f in d["fits"].items():
        keys(f, ("digest", "fitted_nll"))
        ref._digest(f["digest"])
        need(ref._number(f["fitted_nll"]) >= 0 and (k not in OLD or f == prior["fits"][k]))
    keys(d["namespaces"], ref.SETS)
    for n, panels in d["namespaces"].items():
        keys(panels, ref.VIEWS)
        for v, p in panels.items():
            keys(p, ("scores", "minus_plain"))
            s = p["scores"]
            keys(s, HEADS)
            keys(p["minus_plain"], HEADS[1:])
            for k, row in s.items():
                ref._score(row)
                need(k not in OLD or row == prior["namespaces"][n][v]["scores"][k])
                if k != "plain":
                    ref._contrast(p["minus_plain"][k], row["nll"], s["plain"]["nll"])
    result = decision(d["namespaces"]["replica"]["unseen"])
    keys(d["replica_unseen"], result)
    for k, v in result.items():
        need(type(d["replica_unseen"][k]) is type(v) and d["replica_unseen"][k] == v)
    return d


def render(d, pin):
    p = d["namespaces"]["replica"]["unseen"]
    r = d["replica_unseen"]
    s = p["scores"]["plain"]
    lines = ["# Is grouped covariance necessary on these generated panels?", "",
             "[Design](DESIGN.md) · [Aggregate](result.json) · [Costs](README.md)", "",
             f"On replica unseen, plain scored **{s['nll']:.6f} nats** and {s['correct']}/192. "
             f"Grouped full minus plain was **{ref._interval(p['minus_plain']['full'])} nats**. "
             f"The registered outcome for plain loss is **{r['plain_loss']}**. "
             "An unresolved difference cannot establish equivalence.", "",
             f"Positive lower bound against null? **{r['beats_null']}**. "
             f"Below log(2)? **{r['below_log_two']}**. Above half correct? **{r['majority']}**.", "",
             "NLL and greedy use all 96 tokens. Strict compares the two answer tokens. Complete "
             "requires all 16 greedy answers correct. Positive differences favor plain."]
    for n in ref.SETS:
        lines += ["", "## " + n.title(), "",
                  "| View | Head | NLL | Greedy /192 | Strict /192 | Complete /12 | "
                  "Head − plain [95%] | Layouts + / − |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for v in ref.VIEWS:
            panel = d["namespaces"][n][v]
            for h in HEADS:
                s = panel["scores"][h]
                c = panel["minus_plain"].get(h)
                signs = f"{c['positive']} / {c['negative']}" if c else "—"
                lines.append(f"| {v} | {h} | {s['nll']:.6f} | {s['correct']} | "
                             f"{s['strict']} | {s['complete']} | {ref._interval(c) if c else '—'} | {signs} |")
    lines += ["", "Intervals use 10,000 paired draws of 12 layouts. They omit refitting and "
              "development reuse uncertainty. Classifiers still train in balanced quartets. "
              "The synthetic generator permits token-count and novelty shortcuts.",
              "", f"Aggregate SHA-256 `{pin}`"]
    return "\n".join(lines)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("path", type=Path)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    print(render(verify(ref._source(a.path, a.sha256), parent()), a.sha256))
