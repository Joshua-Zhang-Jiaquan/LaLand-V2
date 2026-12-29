"""Reconcile public aggregate arithmetic with the registered trial and training roles."""

from hashlib import sha256
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCREENS = HERE.parents[2] / "results/icml2027/screens"
FILES = (
    "__init__.py",
    "address.py",
    "counter.py",
    "stream.py",
    "score.py",
    "worker.py",
    "scalar.py",
)
SOURCE = "c84ec52b14fd5f6a1d5a891565c048a4bc0a530ff8949291305c86abc4a4ba00"
FIT = "c6e59cfd751a2f773c99d8b65c26b902b6e663e0e30f0fa139c4cb09820cbe05"
OUT = "fb36caf8d1ecf769d1ab83a79b18f453a47d642aa69cc32ecd09915b2405f60b"
ARMS = ("native", "counts", "shuffle")
GRID = (0.0, -0.5, 0.5, -1.0, 1.0)
TASKS = ("span", "math", "related", "update")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path, pin):
    value = path.read_bytes()
    need(sha256(value).hexdigest() == pin, "record digest")
    return json.loads(value)


def integer(v, limit):
    need(type(v) is int and 0 <= v <= limit, "count")
    return v


def match(x, y):
    need(
        type(x) in (int, float)
        and type(y) in (int, float)
        and math.isfinite(x)
        and math.isfinite(y)
        and abs(x - y) <= 1e-12,
        "arithmetic",
    )


def inputs(data):
    src = data["source"]
    need(
        digest(src) == SOURCE
        and src["implementation"] == digest({f: sha(HERE / f) for f in FILES})
        and src["design"] == sha(HERE / "DESIGN.md")
        and src["theta"] == list(GRID)
        and src["split"] == "training"
        and src["neural_checkpoint"] is False
        and src["eligible_for_nomination"] is False
        and src["width"] == 16384
        and data["fit_sha256"] == FIT,
        "scope or source",
    )
    prior = read(SCREENS / "signature-gate.json", src["prior"])
    need(
        src["lookup_gate"] == prior["private_fit_sha256"]
        and digest(prior["source"]) == src["previous"],
        "changed original comparison",
    )
    inventory = prior["inventory"]
    fit_inventory = dict(
        distinct={k: inventory["distinct"][k] for k in ("fit", "cal")},
        shared={"fit_vs_cal": inventory["shared"]["fit_vs_cal"]},
    )
    frozen = dict(source=src, fit=data["fit"], inventory=fit_inventory)
    raw = (json.dumps(frozen, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    need(sha256(raw).hexdigest() == FIT, "the public metrics do not reproduce the frozen FIT")
    return prior


def scores(records, names):
    need(set(records) == set(names) | {"fallback"}, "loss inventory")
    for v in records.values():
        need(
            set(v) == {"all", "active", "inactive"} and all(0 < t < 30 for t in v.values()),
            "loss range",
        )
        match(v["inactive"], records["fallback"]["inactive"])
        match(v["all"], (v["active"] + 7 * v["inactive"]) / 8)


def fitting(fit):
    scores(fit["metrics"], [f"{k}_{i}" for k in ARMS[1:] for i in range(5)])
    need(fit["metrics"]["counts_0"] == fit["metrics"]["shuffle_0"], "zero slope mismatch")
    need(set(fit["fitted"]) == set(ARMS[1:]), "missing training grid")
    for key in ARMS[1:]:
        choice = min(range(len(GRID)), key=lambda i: fit["metrics"][f"{key}_{i}"]["all"])
        need(GRID[choice] == fit["fitted"][key], "selection drift")


def text(group):
    for key, expected in dict(
        rows=3072,
        blocks=24576,
        tokens=786432,
        active=98304,
        inactive=688128,
        seed=25094,
        draws=10000,
    ).items():
        need(integer(group[key], expected) == expected, "wrong row or slot totals")
    records = group["scores"]
    scores(records, ARMS)
    need(set(group["paired"]) == {"native", "shuffle"}, "wrong comparisons")
    for key, z in group["paired"].items():
        match(z["change"], records["counts"]["all"] - records[key]["all"])
        match(z["change"], (records["counts"]["active"] - records[key]["active"]) / 8)
        lo, hi = z["interval95"]
        need(
            math.isfinite(lo)
            and math.isfinite(hi)
            and lo <= hi
            and integer(z["lower_loss"], 3072) + integer(z["higher_loss"], 3072) <= 3072,
            "impossible row evidence",
        )
    return all(v["interval95"][1] < 0 for v in group["paired"].values())


def section(cut, old):
    scores = cut["scores"]
    need(set(scores) == set(ARMS) and set(cut["vs_native"]) == {"counts", "shuffle"}, "linked arms")
    for name, v in scores.items():
        need(
            set(v) == {"questions", "exact", "complete", "accepted_exact", "accepted_wrong"}
            and all(integer(i, old["queries"]) == i for i in v.values())
            and v["questions"] == old["queries"]
            and v["accepted_exact"] <= v["exact"]
            and v["accepted_wrong"] <= v["questions"] - v["exact"]
            and v["accepted_exact"] + v["accepted_wrong"] <= v["complete"],
            "linked counts",
        )
        base = scores["native"]
        if name == "native":
            need(
                v["complete"] == old["eligible"]
                and v["accepted_exact"] == old["accepted_correct"]["lookup"]
                and v["accepted_wrong"] == old["accepted_wrong"]["lookup"],
                "frozen gate results",
            )
        else:
            t = cut["vs_native"][name]
            need(
                integer(t["wins"], old["queries"] - base["exact"])
                - integer(t["losses"], base["exact"])
                == v["exact"] - base["exact"],
                "paired exact",
            )
    return scores


def linked(data, old):
    need(
        integer(data["labels"], 64302) == old["labels"] and set(data["tasks"]) == set(TASKS),
        "answer population",
    )
    original = old["linked"]
    totals = section(data["all"], original["all"])
    first = section(data["first"], original["first_query"])
    tasks = {k: section(data["tasks"][k], original["by_task"][k]) for k in TASKS}
    position = read(
        HERE.parent / "position_control/evidence.json",
        "8bf7bc1f57c2862c09eb8f7116482448aa9bbdec65cca4a1dccb8406f7a9c973",
    )
    frozen = position["results"]["groups"]["all"]
    for key, cell in [("total", totals), ("first", first), *tasks.items()]:
        need(
            cell["native"]["exact"] == frozen[key]["views"][0]["target_hit"],
            "pre-filtered original",
        )
    for name, values in totals.items():
        for k, x in values.items():
            need(
                first[name][k] <= x == sum(t[name][k] for t in tasks.values()),
                "task and first-query margins",
            )
    for arm, counts in data["all"]["vs_native"].items():
        for field, n in counts.items():
            need(
                data["first"]["vs_native"][arm][field]
                <= n
                == sum(v["vs_native"][arm][field] for v in data["tasks"].values()),
                "paired change partition",
            )
    a, b = totals["counts"], totals["native"]
    return (
        a["exact"] >= b["exact"]
        and a["accepted_exact"] >= b["accepted_exact"]
        and a["accepted_wrong"] <= b["accepted_wrong"]
    )


def check(data):
    old = inputs(data)
    fitting(data["fit"])
    evidence = text(data["ordinary"])
    safe = linked(data["linked"], old)
    for key, theta in data["fit"]["fitted"].items():
        if not theta:
            need(
                data["ordinary"]["scores"][key] == data["ordinary"]["scores"]["native"],
                "zero tilt has a language effect",
            )
            answers = data["linked"]
            for x in (answers["all"], answers["first"], *answers["tasks"].values()):
                need(
                    x["scores"][key] == x["scores"]["native"]
                    and x["vs_native"][key] == dict(wins=0, losses=0),
                    "zero tilt changes a prediction",
                )
    need(data["consider_neural_check"] is (safe and evidence), "wrong decision")
    return dict(paired_text=evidence, linked_safety=safe, consider_neural_check=safe and evidence)


def load():
    return read(HERE / "evidence.json", OUT)


if __name__ == "__main__":
    print(json.dumps(check(load()), sort_keys=True))
