"""Standard-library consistency checks and tables from a witnessed aggregate."""
from argparse import ArgumentParser
from pathlib import Path

from pair_access.table import count, keys, need
from . import FIELDS, HEADS, PAIRS, previous, passes, ref


def verify(d, prior):
    keys(d, (*FIELDS, "fits", "geometry", "dictionary", "namespaces", "replica_unseen"))
    for k, v in FIELDS.items():
        need(type(d[k]) is type(v) and d[k] == v)
    ref._digest(d["geometry"])
    count(d["dictionary"], 192 * 32)
    keys(d["fits"], HEADS)
    for f in d["fits"].values():
        keys(f, ("digest", "fitted_nll"))
        ref._digest(f["digest"])
        need(ref._number(f["fitted_nll"]) >= 0)
    need(all(prior["fits"]["squared"][k] == v for k, v in d["fits"]["axis"].items()))
    keys(d["namespaces"], ref.SETS)
    null = None
    for n, study in d["namespaces"].items():
        keys(study, ref.VIEWS)
        for view, p in study.items():
            keys(p, ("scores", "diagnostics", "effects"))
            scores, diag = p["scores"], p["diagnostics"]
            keys(scores, HEADS)
            for row in scores.values():
                ref._score(row)
            need(scores["axis"] == prior["namespaces"][n]["panels"][view]["scores"]["squared"])
            null = null or scores["null"]
            need(null == scores["null"] and null["correct"] == 96 and null["complete"] == 0
                 and all(g["changed"] == 0 for g in null["name_changes"].values()))
            keys(p["effects"], PAIRS)
            for key, (a, b) in PAIRS.items():
                ref._contrast(p["effects"][key], scores[a]["nll"], scores[b]["nll"])
            keys(diag, ("total", "retained", "survivors", "one_each"))
            total = ref._number(diag["total"])
            need(total >= 0 and 0 <= ref._number(diag["retained"]) <= total * (1 + 1e-10))
            one = count(diag["one_each"], 192)
            need(2*one <= count(diag["survivors"], 6144) <= 2*one + 32*(192-one))
    need(d["replica_unseen"] is passes(d["namespaces"]["replica"]["unseen"]))
    return d


def render(d, pin):
    status = "met" if d["replica_unseen"] else "did not meet"
    focus = d["namespaces"]["replica"]["unseen"]
    f = focus["scores"]["full"]
    lines = ["# Full page geometry on frozen P2", "", "[Design](DESIGN.md) · [Aggregate](result.json)", "",
             f"On replica unseen, full distance reached {f['correct']}/192 at {f['nll']:.6f} nats "
             f"and **{status}** the registered criterion. Novelty is a shortcut control only.", "",
             "Scores give 96-way NLL, greedy answers out of 192 and complete layouts out of 12. "
             "Positive loss differences favor the second method. Brackets give paired pointwise "
             "95% intervals from 10,000 draws of 12 layouts. They omit fit and panel reuse uncertainty."]
    for n in ref.SETS:
        lines += ["", "## " + n.title(), "",
                  "| View | Axis | Full | Null | Novelty | Axis − full | Null − full | Axis − novelty |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        diagnostics = []
        for v in ref.VIEWS:
            p = d["namespaces"][n][v]
            z = p["diagnostics"]
            rows = [p["scores"][k] for k in HEADS]
            cells = [f"{r['nll']:.6f} · {r['correct']} · {r['complete']}" for r in rows]
            cells += [ref._interval(p["effects"][k]) for k in PAIRS]
            lines.append(f"| {v} | " + " | ".join(cells) + " |")
            diagnostics.append(f"| {v} | {z['total']:.6g} | {z['retained']:.6g} | "
                               f"{z['survivors']} | {z['one_each']} |")
        lines += ["", "| View | Pooled variation | Along axis | Surviving slots /6144 | "
                  "One survivor per page /192 |", "|---|---:|---:|---:|---:|", *diagnostics]
    lines += ["", f"The training dictionary contains {d['dictionary']} stable neural vectors. "
              "Stable-token filtering can exploit disjoint filler and answer vocabularies. "
              "Fresh filler or stable answer symbols can break that shortcut. Pooled variation "
              "measures sensitivity to edits. It cannot establish decodability or language-model gains.",
              "", f"Aggregate SHA-256 `{pin}`"]
    return "\n".join(lines)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("path", type=Path)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    print(render(verify(ref._source(a.path, a.sha256), previous()), a.sha256))
