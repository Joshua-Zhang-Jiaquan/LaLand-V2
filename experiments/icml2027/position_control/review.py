"""Reconcile the public placement counts and commitments with no training dependencies."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parents[2] / "results/icml2027/screens/signature-gate.json"
SOURCE = "346a4e1565fe008b8e8e9b69003c27df4bc74a953d23f3a3393c2731c8291f88"
EVIDENCE = "8bf7bc1f57c2862c09eb8f7116482448aa9bbdec65cca4a1dccb8406f7a9c973"
FILES = ("__init__.py", "worker.py", "views.py", "counts.py", "measure.py", "witness.py")
TASKS = ("span", "related", "math", "update")
CUTS = ("total", "first", *TASKS)
BOUNDED = ("target_hit", "complete_hit", "affine_hit", "lookup_hit")
PAIRS = (*BOUNDED, "complete", "affine", "lookup")
TRIALS = (*PAIRS, "affine_wrong", "lookup_wrong")
SCALARS = (
    "questions",
    "page_ids_changed",
    "top_ids_changed",
    "scored_top_changed",
    "lookup_changed",
    "complete_changed",
)


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def keys(obj, fields):
    need(type(obj) is dict and set(obj) == set(fields), "unexpected fields")


def integer(n, maximum):
    need(type(n) is int and 0 <= n <= maximum, "invalid count")
    return n


def digest(obj):
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(blob).hexdigest()


def column(group, size, eligible, first):
    """Expand a cut to additive counts. Distinct packed rows are handled separately."""
    keys(group, [*SCALARS, "views", "contrast", "success_counts", "rows"])
    total = integer(group["questions"], 1024 if first else 16384)
    rows = integer(group["rows"], min(total, 1024))
    need(total <= rows * (1 if first else 16), "row multiplicity")
    flat = {k: integer(group[k], total) for k in SCALARS}
    need(
        flat["scored_top_changed"] <= flat["top_ids_changed"] <= flat["page_ids_changed"]
        and flat["lookup_changed"] <= flat["complete_changed"] <= flat["top_ids_changed"]
        and (not eligible or flat["page_ids_changed"] == total),
        "inconsistent changes",
    )
    cols = group["views"]
    need(type(cols) is list and len(cols) == size, "view count")
    for n, v in enumerate(cols):
        keys(v, TRIALS)
        for k in TRIALS:
            flat["view", n, k] = integer(v[k], total)
        need(
            v["complete_hit"] <= min(v["complete"], v["target_hit"])
            and v["complete"] + v["target_hit"] - v["complete_hit"] <= total,
            "impossible exact-match margin",
        )
        for gate in ("affine", "lookup"):
            good, bad = v[gate + "_hit"], v[gate + "_wrong"]
            need(
                good + bad == v[gate]
                and good <= v["complete_hit"]
                and bad <= v["complete"] - v["complete_hit"],
                "gate margin",
            )
    keys(group["contrast"], PAIRS)
    for metric in PAIRS:
        hist = group["contrast"][metric]
        keys(hist, ("both", "win", "loss", "neither"))
        for k, n in hist.items():
            flat["pair", metric, k] = integer(n, total)
        differences = hist["win"] + hist["loss"]
        need(
            sum(hist.values()) == total
            and hist["both"] + hist["win"] == cols[1][metric]
            and hist["both"] + hist["loss"] == cols[0][metric]
            and differences <= flat["top_ids_changed"],
            "transition count",
        )
        if metric in ("complete", "lookup"):
            need(differences == flat[metric + "_changed"], "decision transition")
        if metric == "affine":
            need(differences <= flat["complete_changed"], "fixed affine decision")
        if metric == "target_hit":
            need(differences <= flat["scored_top_changed"], "answer transition")
    bounds = group["success_counts"]
    keys(bounds, BOUNDED if eligible else ())
    for metric, hist in bounds.items():
        keys(hist, ("once", "multiple", "zero"))
        for k, n in hist.items():
            flat["bound", size, metric, k] = integer(n, total)
        need(
            hist["multiple"] == group["contrast"][metric]["both"] == 0
            and sum(hist.values()) == total
            and hist["once"] == sum(v[metric] for v in cols),
            "placement bound",
        )
    return flat


def nested(outer, inner):
    """Bound each common cell and its complement on the subset."""
    a, b = outer["questions"], inner["questions"]
    for key in outer.keys() & inner.keys():
        need(0 <= outer[key] - inner[key] <= a - b, "inconsistent nested totals")


def original(group, old):
    v = group["views"][0]
    need(
        old["queries"] == group["questions"]
        and old["eligible"] == v["complete"]
        and old["eligible_correct"] == v["complete_hit"],
        "original coverage",
    )
    for gate in ("affine", "lookup"):
        need(
            v[gate + "_hit"] == old["accepted_correct"][gate]
            and v[gate + "_wrong"] == old["accepted_wrong"][gate],
            "original accepted counts",
        )


def check(data, prior):
    keys(data, ("source", "results"))
    src = data["source"]
    need(
        digest(src) == SOURCE
        and digest(prior["source"]) == src["previous"]
        and src["fit"] == prior["private_fit_sha256"]
        and src["split"] == prior["split"] == "training"
        and src["eligible_for_nomination"] is False
        and src["design"] == sha256((HERE / "DESIGN.md").read_bytes()).hexdigest()
        and src["implementation"]
        == digest({n: sha256((HERE / n).read_bytes()).hexdigest() for n in FILES}),
        "source or prior identity",
    )
    s = data["results"]
    keys(s, ("questions", "labels", "groups", "primary"))
    need(
        integer(s["questions"], 16384) == 16384
        and integer(s["labels"], 64302) == prior["labels"] == 64302,
        "different training population",
    )
    g = s["groups"]
    keys(g, ("all", "two", "four"))
    linked = prior["linked"]
    earlier = {"total": linked["all"], "first": linked["first_query"], **linked["by_task"]}
    previous = {}
    for group, size in (("all", 4), ("two", 2), ("four", 4)):
        parts = g[group]
        keys(parts, CUTS)
        cells = {cut: column(parts[cut], size, group != "all", cut == "first") for cut in CUTS}
        nested(cells["total"], cells["first"])
        for key, expected in cells["total"].items():
            need(sum(cells[t][key] for t in TASKS) == expected, "task partition")
        d = parts["total"]["rows"]
        need(
            max(parts[t]["rows"] for t in CUTS[1:]) <= d <= sum(parts[t]["rows"] for t in TASKS),
            "distinct rows",
        )
        for cut in CUTS:
            if previous:
                nested(previous[cut], cells[cut])
                if size == 4:
                    nested(all_views[cut], cells[cut])
                need(parts[cut]["rows"] <= prev_rows[cut], "subset rows")
            else:
                original(parts[cut], earlier[cut])
        if not previous:
            all_views = cells
        previous = cells
        prev_rows = {k: parts[k]["rows"] for k in CUTS}
    first = g["two"]["total"]
    net = first["views"][1]["lookup_hit"] - first["views"][0]["lookup_hit"]
    n = first["questions"]
    need(
        digest(s["primary"]) == digest(dict(eligible=n, net=net, change=net / n if n else None)),
        "primary contrast",
    )
    return s["primary"]


def verify(path=HERE / "evidence.json", pin=EVIDENCE):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin, "public aggregate")
    data = json.loads(raw)
    baseline = PRIOR.read_bytes()
    need(sha256(baseline).hexdigest() == data["source"]["original"], "prior commitment")
    return check(data, json.loads(baseline))


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True, allow_nan=False))
