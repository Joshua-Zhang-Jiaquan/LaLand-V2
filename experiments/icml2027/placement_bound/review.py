"""Verify placement ceilings without access to example IDs or a numerical package."""

import json
from pathlib import Path
from position_control import review as p

HERE = Path(__file__).resolve().parent
PIN = "272cd7d792a64dc388d418cc8ebac3634d492a1fef2bb67952708b1ffc291924"
SOURCE = "f042c2647b3ac31a8cdb4c449d14ceaf9cdfc5abd901304407cb82918b169b8c"
LEVELS = ("repeat", "page", "selected", "raw")


def margin(level, n, size):
    p.keys(level, ("distinct", "movable", "upper_count", "upper_fraction"))
    h = level["distinct"]
    p.need(
        type(h) is list and len(h) == size and sum(p.integer(t, n) for t in h) == n,
        "wrong histogram",
    )
    tail = [sum(h[i:]) for i in range(size)]
    best = sum(tail)
    p.need(
        p.integer(level["upper_count"], n * size) == best
        and p.integer(level["movable"], n) == tail[1]
        and p.digest(level["upper_fraction"]) == p.digest(best / (n * size) if n else None),
        "wrong placement ceiling",
    )
    return tail


def verify_groups(g, ref):
    p.keys(g, ("two", "four"))
    prior = None
    for scope, k in (("two", 2), ("four", 4)):
        cells = g[scope]
        p.keys(cells, p.CUTS)
        for key, cut in cells.items():
            p.keys(cut, ("rows", "questions", "levels", "views"))
            n = p.integer(cut["questions"], 16384)
            p.need(
                n == ref[scope][key]["questions"]
                and p.integer(cut["rows"], 1024) == ref[scope][key]["rows"]
                and p.integer(cut["views"], k * n) == k * n,
                "population changed",
            )
            levels = cut["levels"]
            p.keys(levels, LEVELS)
            lower = [0] * k
            for level in LEVELS:
                current = margin(levels[level], n, k)
                p.need(
                    all(x <= y for x, y in zip(lower, current, strict=True)), "invalid refinement"
                )
                lower = current
                if prior:
                    a = prior[key]["questions"]
                    b = prior[key]["levels"][level]["movable"]
                    p.need(
                        max(0, b - (a - n)) <= current[1] and current[3] <= b, "nested placements"
                    )
        for name in LEVELS:

            def vector(key):
                return cells[key]["levels"][name]["distinct"]

            for i, t in enumerate(vector("total")):
                p.need(
                    t == sum(vector(s)[i] for s in p.TASKS) and vector("first")[i] <= t,
                    "wrong task or first counts",
                )
        prior = cells
    return g["four"]["total"]["levels"]


def verify():
    p.verify()
    parent = p.HERE / "evidence.json"
    raw = (HERE / "evidence.json").read_bytes()
    p.need(p.sha256(raw).hexdigest() == PIN, "result digest")
    x = json.loads(raw)
    p.keys(x, ("source", "results"))
    src = x["source"]
    deps = ("__init__.py", "rules.py", "totals.py", "worker.py")
    p.need(
        p.digest(src) == SOURCE
        and src["placement"] == p.EVIDENCE
        and p.sha256((p.HERE / "review.py").read_bytes()).hexdigest() == src["placement_review"]
        and src["implementation"]
        == p.digest({q: p.sha256((HERE / q).read_bytes()).hexdigest() for q in deps})
        and src["design"] == p.sha256((HERE / "DESIGN.md").read_bytes()).hexdigest()
        and src["training_only"] is True
        and src["eligible_for_nomination"] is False,
        "source or design changed",
    )
    return verify_groups(x["results"], json.loads(parent.read_bytes())["results"]["groups"])


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True))
