"""Validate and render the pinned case-free summary without NumPy."""
from argparse import ArgumentParser
from math import isclose
from pathlib import Path

from pair_access.table import count, keys, need
from . import FIELDS, HEADS, sources, decision, ref


def check(s, n):
    fields = ("nll", "binary", "other", "rms", "p95", "outside_loss", "auc", "matched")
    keys(s, (*fields, "outside", "correct", "non_answer") + (("ci95",) if n == 192 else ()))
    need(all(ref._number(s[k]) >= 0. for k in fields))
    need(isclose(s["nll"], s["binary"] + s["other"], abs_tol=1.e-10))
    need(count(s["correct"], n) + count(s["non_answer"], n) <= n)
    need(s["outside_loss"] <= s["nll"] + 1.e-10)
    need(count(s["outside"], n) > 0 or s["outside_loss"] == 0.)
    for k, denom in (("auc", n*n//2), ("matched", 2*n)):
        need(s[k] <= 1. and abs(s[k]*denom - round(s[k]*denom)) < 1.e-9)
    if n == 768:
        need(isclose(s["rms"], 1.) and s["outside"] == 0)
    else:
        need(type(s["ci95"]) is list and len(s["ci95"]) == 2)
        lo, hi = map(ref._number, s["ci95"])
        need(0 <= lo <= hi <= 1)


def verify(d, prior):
    keys(d, (*FIELDS, "shuffled", "fits", "namespaces", "replica_unseen"))
    for k, v in FIELDS.items():
        need(type(d[k]) is type(v) and d[k] == v)
    ref._digest(d["shuffled"])
    keys(d["fits"], HEADS)
    for k, fit in d["fits"].items():
        keys(fit, ("digest", "orientation", "stats"))
        ref._digest(fit["digest"])
        check(fit["stats"], 768)
        need(type(fit["orientation"]) is int and abs(fit["orientation"]) <= 1)
        if k != "shuffled":
            need(prior["fits"][k] == dict(digest=fit["digest"], fitted_nll=fit["stats"]["nll"]))
    keys(d["namespaces"], ref.SETS)
    for name, views in d["namespaces"].items():
        keys(views, ref.VIEWS)
        for v, panel in views.items():
            keys(panel, ("stats", "loss_gain", "rank_gain"))
            s = panel["stats"]
            keys(s, HEADS)
            for k, row in s.items():
                check(row, 192)
                if k != "shuffled":
                    old = prior["namespaces"][name][v]["scores"][k]
                    need(row["correct"] == old["correct"] and isclose(row["nll"], old["nll"],
                         rel_tol=1.e-12, abs_tol=1.e-11))
            ref._contrast(panel["loss_gain"], s["shuffled"]["nll"], s["full"]["nll"])
            ref._contrast(panel["rank_gain"], s["full"]["matched"], s["shuffled"]["matched"])
            need(-1 <= panel["rank_gain"]["ci95"][0] <= panel["rank_gain"]["ci95"][1] <= 1)
    need(d["replica_unseen"] == decision(d["namespaces"]))
    return d


def render(d, pin):
    p = d["namespaces"]["replica"]["unseen"]["stats"]["plain"]
    lines = ["# Ordering and extrapolation in frozen P2", "", "[Design](DESIGN.md) · [Aggregate](result.json)", "",
             f"On replica unseen, plain scored {p['nll']:.5g} nats. Within-query concordance "
             f"was {p['matched']:.4f} [{p['ci95'][0]:.4f}, {p['ci95'][1]:.4f}], "
             f"**{d['replica_unseen']}**. Of 192 rows, {p['outside']} fell outside the training "
             f"feature range and contributed {p['outside_loss']:.5g} nats to the overall mean.", "",
             "Each head uses training-standardized distance z and fixes orientation from its fitted "
             "equal-minus-unequal logit slope. Ties receive half credit. Matched comparisons stay "
             "within each query. Pooled AUROC also compares rows across queries. Binary NLL conditions "
             "on the two answers. Mass loss is negative log probability assigned to that pair.", "",
             "| Panel | Head | Greedy | Other IDs | NLL | Binary | Mass | RMS z | P95 abs z | "
             "Outside | Outside nats | AUROC | Matched [95%] |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows = [("Fit", {k: f["stats"] for k, f in d["fits"].items()})]
    group = []
    for n in ref.SETS:
        for v in ref.VIEWS:
            q = d["namespaces"][n][v]
            rows.append((n + " " + v, q["stats"]))
            group.append(f"| {n} {v} | {ref._interval(q['loss_gain'])} | {ref._interval(q['rank_gain'])} |")
    for label, s in rows:
        for k in HEADS:
            r = s[k]
            ci = " [{:.4f}, {:.4f}]".format(*r["ci95"]) if "ci95" in r else ""
            lines.append(f"| {label} | {k} | {r['correct']} | {r['non_answer']} | {r['nll']:.5g} | "
                         f"{r['binary']:.5g} | {r['other']:.5g} | {r['rms']:.5g} | {r['p95']:.5g} | "
                         f"{r['outside']} | {r['outside_loss']:.5g} | {r['auc']:.4f} | {r['matched']:.4f}{ci} |")
    lines += ["", "Fit uses 768 rows, each transfer panel 192. Outside nats divide by all rows. "
              "Positive changes below favor true quartet grouping.", "",
              "| Panel | Shuffled − full NLL [95%] | Full − shuffled matched [95%] |",
              "|---|---:|---:|", *group, "",
              "Pointwise intervals resample 12 whole layouts 10,000 times. One fixed shuffle changes "
              "both background averaging and edit cancellation. The diagnostics omit refitting, shuffle "
              "and reuse uncertainty. Above-chance ordering alone cannot establish calibration.",
              "", f"Aggregate SHA-256 `{pin}`"]
    return "\n".join(lines)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("path", type=Path)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    print(render(verify(ref._source(a.path, a.sha256), sources()[0]), a.sha256))
