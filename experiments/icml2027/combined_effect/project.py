"""Compact comparisons of separately authenticated strict reports. No filesystem inputs."""
from combined_device.entry import PRIOR_STRICT
from graph_effect import HISTORY, SNAPSHOTS
from graph_effect.project import _equal, _hash, _keys
from stable_device import checks
from stable_device.entry import pin, require

from . import effect, validate

VERSION = "d2-combined-agreement-v1"
# Canonical report pins, distinct from the receipt/summary envelopes.
PRIOR = dict(graph=PRIOR_STRICT,
             graph_timing="88ab204ee26d38ac5e361a989773d7efa45ec6fc301cfe107cf39d69a1e6ccbf")
FLAGS = ("starts", "precision", "allocation")


def _pins(pins, keys):
    _keys(pins, keys)
    require(all(map(pin, pins.values())) and len(set(pins.values())) == len(pins)
            and all(pins[k] == PRIOR[k] for k in keys if k in PRIOR), "wrong report pins")


def matched(proof, a):
    return (a["passed"] and a["exact"] and all(proof[k] for k in FLAGS)
            and all(proof["updates"].values()))


def _effect(proof, a, graph, combined):
    t = proof["timing"]
    if (t and matched(proof, a) and t["setup"] and t["inputs"] == t["metrics"] == 120
            and all(t["states"].values()) and graph["usable_for_feasibility"]
            and combined["usable_for_feasibility"]):
        return effect(graph, combined)
    return None


def project(graph, combined, *, pins, graph_timing=None, combined_timing=None):
    """Reduce canonical worker reports after authenticating their separate receipts."""
    timed = graph_timing is not None
    require(timed == (combined_timing is not None), "supply both rate reports")
    reports = dict(graph=graph, combined=combined)
    if timed:
        reports.update(graph_timing=graph_timing, combined_timing=combined_timing)
    _pins(pins, reports)
    require(all(_hash(r) == pins[k] for k, r in reports.items()), "wrong report bytes")
    summaries = {k: checks.validate(reports[k]) for k in ("graph", "combined")}
    require(summaries["graph"]["exact"], "inexact historical graph")
    proof = dict(
        version=VERSION, reports=dict(pins),
        starts=all(_equal(graph[k], combined[k]) for k in ("initial", "steps", "settings", "torch")),
        precision=_equal(graph["stability"]["settings"], combined["stability"]["settings"]),
        allocation=_equal(graph["allocation"], combined["allocation"]),
        updates={k: _equal(combined["updates"][k], graph["updates"][old])
                 for k, old in HISTORY.items()},
        timing=None, effect=None,
    )
    if timed:
        for k in ("graph", "combined"):
            name = k + "_timing"
            summaries[name] = checks.validate_timing(reports[name], reports[k])
        a, b = graph_timing["updates"], combined_timing["updates"]
        proof["timing"] = dict(
            setup=all(_equal(graph_timing[k], combined_timing[k])
                      for k in ("initial", "settings", "torch", "stability", "allocation")),
            inputs=sum(_equal(x["data"], y["data"]) for x, y in zip(a, b, strict=True)),
            metrics=sum(_equal(x["metrics"], y["metrics"]) for x, y in zip(a, b, strict=True)),
            states={k: _equal(a[int(k)-1]["state"], b[int(k)-1]["state"]) for k in SNAPSHOTS},
        )
        proof["effect"] = _effect(proof, summaries["combined"], summaries["graph_timing"],
                                  summaries["combined_timing"])
    proof["summaries"] = {k: _hash(v) for k, v in summaries.items()}
    return proof


def verify(proof, graph, combined, graph_timing=None, combined_timing=None):
    """Verify public projections against both summaries. Only raw replay can recheck hashes."""
    timed = graph_timing is not None
    require(timed == (combined_timing is not None), "supply both timing summaries")
    validate(graph, graph_timing)
    validate(combined, combined_timing)
    require(graph["exact"] and (not timed or graph_timing["usable_for_feasibility"]),
            "unusable prior graph evidence")
    _keys(proof, ("version", "reports", "summaries", *FLAGS, "updates", "timing", "effect"))
    digests = dict(graph=_hash(graph), combined=_hash(combined))
    if timed:
        # The launcher adds its own elapsed time after validating the worker report.
        for key, s in (("graph_timing", graph_timing), ("combined_timing", combined_timing)):
            digests[key] = _hash({k: v for k, v in s.items() if k != "launcher_seconds"})
    _pins(proof["reports"], digests)
    _keys(proof["updates"], HISTORY)
    require(proof["version"] == VERSION and proof["summaries"] == digests
            and all(type(proof[k]) is bool for k in FLAGS)
            and all(type(x) is bool for x in proof["updates"].values()), "invalid projection")
    for k, old in HISTORY.items():
        if proof["updates"][k]:
            require(_equal(combined["updates"][k]["metrics"], graph["updates"][old]["metrics"]),
                    "different scalar record marked equal")
    for pair, result in combined["comparisons"].items():
        a, b = (proof["updates"][key] for key in pair.split("_vs_"))
        require((not result["exact"] or a == b) and (not (a and b) or result["exact"]),
                "contradictory update or restart equality")
    t = proof["timing"]
    require((t is not None) == timed, "partial timing evidence")
    if timed:
        _keys(t, ("setup", "inputs", "metrics", "states"))
        _keys(t["states"], SNAPSHOTS)
        require(t["setup"] is all(proof[k] for k in FLAGS)
                and type(t["inputs"]) is int and t["inputs"] == 120
                and type(t["metrics"]) is int and 0 <= t["metrics"] <= 120
                and all(type(v) is bool for v in t["states"].values()), "invalid timing checks")
        if all(proof["updates"].values()):
            first = combined_timing["first_two"]
            count = sum(row["metrics"] for row in first)
            require(count <= t["metrics"] <= count + 118 and
                    all(t["states"][str(i)] is row["state"] for i, row in enumerate(first, 1)),
                    "contradictory prefix")
    expected = _effect(proof, combined, graph_timing, combined_timing)
    require(_equal(proof["effect"], expected), "invalid speed or section change")
    return expected
