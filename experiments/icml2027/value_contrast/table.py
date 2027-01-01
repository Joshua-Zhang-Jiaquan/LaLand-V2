"""Public aggregate integrity checks and Markdown. No NumPy or capture access."""
from argparse import ArgumentParser
from pathlib import Path

from pair_access.table import count, keys, need

from . import (HEADS, NEW, OLD, PLAN, TRAIN, TRANSFER, PARENT, VIEWS,
               decision, original as ref, sources)


def verify(data, prior):
    fields = dict(version=1, plan=PLAN, training=TRAIN, transfer=TRANSFER,
                  parent=PARENT, views=VIEWS, fitting_rows=768, rows=1920, seed=42,
                  generated=True, training_credit=0)
    keys(data, (*fields, "fits", "namespaces", "replica_split"))
    for k, v in fields.items():
        need(type(data[k]) is type(v) and data[k] == v)
    fits = data["fits"]
    keys(fits, HEADS)
    for k, f in fits.items():
        keys(f, ("digest", "classifier", "encoder", "fitted_nll"))
        n = 192 if k in NEW else 257 * 96
        need(count(f["classifier"], n) == n and ref._number(f["fitted_nll"]) >= 0)
        ref._digest(f["digest"])
        if k in OLD:
            need(f["encoder"] is None and f["digest"] == prior["heads"][k])
        else:
            ref._digest(f["encoder"])
    need(fits["contrast"]["encoder"] == fits["additive"]["encoder"])
    keys(data["namespaces"], ref.SETS)
    for name, study in data["namespaces"].items():
        keys(study, ("panels", "changes"))
        panels = study["panels"]
        keys(panels, ref.VIEWS)
        keys(study["changes"], ref.CHANGES)
        for view, p in panels.items():
            keys(p, ("scores", "minus_contrast"))
            s = p["scores"]
            keys(s, HEADS)
            keys(p["minus_contrast"], HEADS[1:])
            for h in HEADS:
                ref._score(s[h])
                if h in OLD:
                    need(s[h] == prior["namespaces"][name]["panels"][view]["scores"][h])
                if h != "contrast":
                    ref._contrast(p["minus_contrast"][h], s[h]["nll"], s["contrast"]["nll"])
        losses = {v: p["scores"]["contrast"]["nll"] for v, p in panels.items()}
        for key, (a, b) in ref.CHANGES.items():
            ref._contrast(study["changes"][key], losses[a], losses[b])
    bits = decision(data["namespaces"]["replica"]["panels"]["split"])
    keys(data["replica_split"], bits)
    need(all(data["replica_split"][k] is v for k, v in bits.items()))
    return data


def render(data, pin):
    r = data["replica_split"]
    focus = data["namespaces"]["replica"]["panels"]["split"]
    s = focus["scores"]["contrast"]
    panels = data["namespaces"]["replica"]["panels"]
    extra = {v: panels[v]["scores"]["contrast"] for v in ("unseen", "distractors")}
    lines = [
        "# Training contrasts on frozen P2 values", "",
        "[Design](DESIGN.md) · [Aggregate](result.json)", "",
        f"On the replica split panel, contrast scored **{s['nll']:.6f} nats** per answer "
        f"and {s['correct']}/192 greedy answers. Both control-minus-contrast intervals above zero? "
        f"**{'yes' if r['loss_advantage'] else 'no'}**. "
        f"Above half correct? **{'yes' if r['majority'] else 'no'}**. "
        f"Below log(2)? **{'yes' if r['below_log_two'] else 'no'}**.", "",
        f"With unseen IDs it scored {extra['unseen']['correct']}/192 at {extra['unseen']['nll']:.6f} nats. "
        f"With distractors it scored {extra['distractors']['correct']}/192 at "
        f"{extra['distractors']['nll']:.6f} nats.", "",
        "All heads use full 96-way loss. Strict compares just the two answer logits. "
        "Near counts differences up to 1e-12. Complete requires all 16 answers in a layout. "
        "Positive control minus contrast favors contrast. Layout signs use exact zero, "
        "so near counts can overlap either sign.",
    ]
    for name in ref.SETS:
        study = data["namespaces"][name]
        lines += ["", "## " + name.title(), "",
                  "| View | Head | NLL | Greedy /192 | Strict /192 | Near | Complete /12 | "
                  "Strict complete /12 | Control − contrast [95%] | Layouts + / − / near |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for v in ref.VIEWS:
            p = study["panels"][v]
            for h in HEADS:
                s, c = p["scores"][h], p["minus_contrast"].get(h)
                lines.append(f"| {v} | {h} | {s['nll']:.6f} | {s['correct']} | {s['strict']} | "
                             f"{s['near']} | {s['complete']} | {s['complete_strict']} | "
                             f"{ref._interval(c) if c else 'reference'} | {ref._signs(c) if c else '—'} |")
        lines += ["", "| Change in contrast loss | Nats [95%] | Layouts + / − / near |",
                  "|---|---:|---:|"]
        for k, (a, b) in ref.CHANGES.items():
            c = study["changes"][k]
            lines.append(f"| {a} − {b} | {ref._interval(c)} | {ref._signs(c)} |")
    lines += ["", "Intervals resample 12 whole layouts 10,000 times per namespace. "
              "These are pointwise estimates for synthetic development cases already examined. "
              "The new maps exploit training quartet membership. Their 192 classifier scalars "
              "exclude the fitted encoder. The original controls use 24,672 classifier scalars. "
              "This single fit cannot establish an equal-cost or language-model advantage.",
              "", f"Aggregate SHA-256 `{pin}`"]
    return "\n".join(lines)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("path", type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    print(render(verify(ref._source(args.path, args.sha256), sources()), args.sha256))
