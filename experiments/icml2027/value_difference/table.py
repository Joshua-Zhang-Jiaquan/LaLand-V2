"""Replay the public tables without numerical libraries or individual observations."""
from argparse import ArgumentParser
from pathlib import Path

from pair_access.table import count, keys, need

from . import DISTANCES, HEADS, FIELDS, better, parent, ref


def verify(data, prior):
    keys(data, (*FIELDS, "fits", "namespaces", "replica_distractor_gain"))
    for k, v in FIELDS.items():
        need(type(data[k]) is type(v) and data[k] == v)
    keys(data["fits"], HEADS)
    fixed = prior["fits"]["contrast"]
    need(data["fits"]["product"] == fixed)
    for f in data["fits"].values():
        keys(f, ("digest", "encoder", "classifier", "fitted_nll"))
        need(count(f["classifier"], 192) == 192 and f["encoder"] == fixed["encoder"]
             and ref._number(f["fitted_nll"]) >= 0)
        ref._digest(f["digest"])
    keys(data["namespaces"], ref.SETS)
    for name, study in data["namespaces"].items():
        keys(study, ("panels", "shifts"))
        keys(study["shifts"], ("midpoint_rms", "half_gap_rms"))
        need(all(ref._number(v) >= 0 for v in study["shifts"].values()))
        keys(study["panels"], ref.VIEWS)
        for v, p in study["panels"].items():
            keys(p, ("scores", "effects"))
            keys(p["scores"], HEADS)
            keys(p["effects"], DISTANCES)
            for s in p["scores"].values():
                ref._score(s)
            a = p["scores"]["product"]
            need(a == prior["namespaces"][name]["panels"][v]["scores"]["contrast"])
            for k, e in p["effects"].items():
                keys(e, ("loss", "complete"))
                b = p["scores"][k]
                ref._contrast(e["loss"], a["nll"], b["nll"])
                c = e["complete"]
                ref._contrast(c, b["complete"]/12, a["complete"]/12)
                gained, lost = c["positive"], c["negative"]
                need(gained - lost == b["complete"] - a["complete"]
                     and c["near"] == 12 - gained - lost
                     and gained <= min(b["complete"], 12 - a["complete"])
                     and -1 <= c["ci95"][0] <= c["ci95"][1] <= 1)
    need(data["replica_distractor_gain"] is better(data["namespaces"]))
    return data


def render(data, pin):
    p = data["namespaces"]["replica"]["panels"]["distractors"]
    a, b = (p["scores"][h] for h in HEADS[:2])
    interval = ref._interval(p["effects"]["squared"]["loss"])
    test = "positive" if data["replica_distractor_gain"] else "inconclusive or negative"
    lines = [
        "# Distance on frozen P2 values", "",
        "[Design](DESIGN.md) · [Aggregate](result.json)", "",
        f"Replica distractors had product minus squared loss of **{interval} nats**. "
        f"The registered comparison was {test}. Product solved {a['complete']}/12 whole layouts "
        f"and squared distance solved {b['complete']}/12.", "",
        "Loss uses all 96 tokens. Strict compares the two answer logits. Complete requires all "
        "16 greedy answers in one layout. Positive loss gain (product minus distance) and positive "
        "complete-rate gain (distance minus product) favor distance. Signs count layouts.",
    ]
    for name in ref.SETS:
        study = data["namespaces"][name]
        shift = study["shifts"]
        lines += ["", "## " + name.title(), "",
                  f"From fresh to distractors the midpoint moved {shift['midpoint_rms']:.6g} RMS "
                  f"and the absolute half-gap moved {shift['half_gap_rms']:.6g} RMS.", "",
                  "| View | Head | NLL | Greedy /192 | Strict /192 | Complete /12 | "
                  "Loss gain [95%] | + / − | Complete-rate gain [95%] | + / − |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for v in ref.VIEWS:
            p = study["panels"][v]
            for h in HEADS:
                s = p["scores"][h]
                cells = []
                for key in ("loss", "complete"):
                    if h == "product":
                        cells.extend(("—", "—"))
                    else:
                        c = p["effects"][h][key]
                        cells.extend((ref._interval(c), f"{c['positive']} / {c['negative']}"))
                lines.append(f"| {v} | {h} | {s['nll']:.6f} | {s['correct']} | {s['strict']} | "
                             f"{s['complete']} | " + " | ".join(cells) + " |")
    lines += ["", "Intervals resample 12 paired layouts 10,000 times. They are pointwise and omit "
              "refitting and development reuse. Absolute gaps ignore reversals of page order. "
              "Equal scalar shifts cancel mathematically. The actual distractors overwrite background "
              "symbols and may induce different shifts. Counting familiar symbols could solve these "
              "generated layouts. Language modeling and transfer to arbitrary values remain unproven.",
              "", f"Aggregate SHA-256 `{pin}`"]
    return "\n".join(lines)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("path", type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    print(render(verify(ref._source(args.path, args.sha256), parent()), args.sha256))
