"""Reconcile the six-cell CPU rehearsal with the original distributed trajectories."""

import json
import re
from route_replay.review import distributed
from .guard import HERE, need, digest, prior, sources, DESIGN, REFERENCE, sha

IDENTITY = "2d59dceaa9dcb34d0188a507f2f6c4d765e54b365a8dba2bdb0eeae45637f5ce"
EVIDENCE = "61797f17a3034377c05e7e85b2b15b1f1dbd2a79edb39320b12d54f6ed1a4f82"
ARMS = ("native", "plan", "cast", "plan_cast", "pad", "plan_pad")


def fields(row, keys):
    need(type(row) is dict and set(row) == set(keys), "field inventory")


def verify(info):
    fields(info, ("source", "cases"))
    original = prior()
    version = distributed(original)
    source = info["source"]
    need(
        digest(source) == IDENTITY
        and source["device"] == "cpu"
        and source["synthetic"] is True
        and source["hardware_qualified"] is False
        and source["torch"] == version
        and source["previous"] == REFERENCE
        and source["design"] == DESIGN
        and source["sources"] == sources(source["sources"]),
        "implementation or scope",
    )
    totals = dict(continuous=0, reload=0, switch=0)
    for test, ref in zip(info["cases"], original["checks"], strict=True):
        fields(test, ("decoder", "hierarchy", "arms"))
        need(
            test["decoder"] == ref["decoder"] and test["hierarchy"] is ref["hierarchy"],
            "decoder pair",
        )
        routes = [dict(**v["route_totals"], backward=8) for v in ref["updates"]]
        per_rank = {}
        heads = {}
        for row, name in zip(test["arms"], ARMS, strict=True):
            fields(row, ("cell", "updates", "restored"))
            planned = name.startswith("plan")
            cast = name.endswith(("cast", "pad"))
            padded = name.endswith("pad")
            need(
                row["cell"] == name
                and row["restored"] == (["self"] if name == "native" else ["self", "native"]),
                "wrong treatment or continuation",
            )
            totals["reload"] += 1
            totals["switch"] += int(name != "native")
            for j, (v, target) in enumerate(zip(row["updates"], ref["updates"], strict=True)):
                fields(v, ("counts", "padded_derivatives", "routes", "vocabulary", "reference"))
                need(v["reference"] == digest(target), "trajectory changed")
                need(digest(v["routes"]) == digest(routes[j] if planned else {}), "routing calls")
                head = v["vocabulary"]
                fields(
                    head,
                    (
                        ("casts", "bytes", "backward", "forward", "projections", "replay")
                        if cast
                        else ()
                    ),
                )
                if cast:
                    need(
                        all(type(x) is int and x > 0 for x in head.values())
                        and head["backward"] == head["casts"] == 8
                        and head["bytes"] == 8 * 1536 * 2
                        and head["projections"] >= head["forward"] + head["replay"]
                        and heads.setdefault(j, head) == head,
                        "vocabulary reuse counts",
                    )
                need(
                    type(v["padded_derivatives"]) is int
                    and v["padded_derivatives"] == (head["forward"] if padded else 0),
                    "derivative inventory",
                )
                key = (j, planned, cast)
                need(
                    re.fullmatch(r"[0-9a-f]{64}", v["counts"])
                    and per_rank.setdefault(key, v["counts"]) == v["counts"],
                    "per-rank count changes",
                )
                totals["continuous"] += 1
        need(len(heads) == 2 and len(per_rank) == 8, "incomplete factorial")
    need(totals == dict(continuous=24, reload=12, switch=10), "incomplete trajectory counts")
    return totals


def load():
    file = HERE / "evidence.json"
    need(sha(file) == EVIDENCE, "public receipt")
    return json.loads(file.read_bytes())


if __name__ == "__main__":
    print(json.dumps(verify(load()), sort_keys=True))
