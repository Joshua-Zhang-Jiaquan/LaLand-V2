"""Reduce already authenticated in-memory reports to aggregate equality checks."""

from hashlib import sha256

from stable_device import checks
from stable_device.entry import canonical, pin, require
from graph_device.entry import PRIOR_STRICT
from . import HISTORY, SNAPSHOTS

VERSION = "d2-replay-agreement-v1"


def _hash(value):
    return sha256(canonical(value) + b"\n").hexdigest()


def _keys(d, keys):
    require(type(d) is dict and set(d) == set(keys), "unexpected projection fields")


def _equal(a, b):
    return canonical(a) == canonical(b)


def project(stable, graph, *, pins, stable_timing=None, graph_timing=None):
    """Supply verified report objects and their separate raw SHA-256 file pins."""
    timed = graph_timing is not None
    require(timed == (stable_timing is not None), "need both timed reports")
    reports = dict(stable=stable, graph=graph)
    if timed:
        reports.update(stable_timing=stable_timing, graph_timing=graph_timing)
    _keys(pins, reports)
    require(pins["stable"] == PRIOR_STRICT
            and len(set(pins.values())) == len(pins)
            and all(_hash(r) == pins[k] for k, r in reports.items()), "wrong full reports")
    summaries = {k: _hash(checks.validate(r)) for k, r in (("stable", stable), ("graph", graph))}
    starts = all(_equal(stable[k], graph[k]) for k in ("initial", "steps", "settings", "torch"))
    matches = {k: _equal(graph["updates"][k], stable["updates"][old]) for k, old in HISTORY.items()}
    proof = dict(version=VERSION, reports=dict(pins), summaries=summaries, starts=starts,
                 updates=matches, timing=None)
    if timed:
        for k, r in (("stable", stable_timing), ("graph", graph_timing)):
            summaries[k + "_timing"] = _hash(checks.validate_timing(r, reports[k]))
        a, b = stable_timing["updates"], graph_timing["updates"]
        proof["timing"] = dict(
            setup=all(_equal(stable_timing[k], graph_timing[k])
                      for k in ("initial", "settings", "torch", "stability", "allocation")),
            inputs=sum(_equal(x["data"], y["data"]) for x, y in zip(a, b, strict=True)),
            metrics=sum(_equal(x["metrics"], y["metrics"]) for x, y in zip(a, b, strict=True)),
            states={k: _equal(a[int(k)-1]["state"], b[int(k)-1]["state"]) for k in SNAPSHOTS},
        )
    return proof


def verify(proof, stable, graph, stable_timing=None, graph_timing=None):
    """Bind public flags to the same reduced summaries and the strict reference."""
    _keys(proof, ("version", "reports", "summaries", "starts", "updates", "timing"))
    digests = dict(stable=_hash(stable), graph=_hash(graph))
    t = proof["timing"]
    if t is not None:
        require(stable_timing is not None and graph_timing is not None, "missing timing summaries")
        for k, s in (("stable_timing", stable_timing), ("graph_timing", graph_timing)):
            # Launcher time is added by the receipt reader, outside the worker.
            digests[k] = _hash({name: v for name, v in s.items() if name != "launcher_seconds"})
        _keys(t, ("setup", "inputs", "metrics", "states"))
        _keys(t["states"], SNAPSHOTS)
        require(type(t["setup"]) is bool and type(t["inputs"]) is int and t["inputs"] == 120
                and type(t["metrics"]) is int and 0 <= t["metrics"] <= 120
                and all(type(v) is bool for v in t["states"].values()), "invalid trajectory")
    _keys(proof["reports"], digests)
    _keys(proof["updates"], HISTORY)
    require(proof["version"] == VERSION and proof["reports"]["stable"] == PRIOR_STRICT
            and all(map(pin, proof["reports"].values()))
            and len(set(proof["reports"].values())) == len(digests) and proof["summaries"] == digests
            and type(proof["starts"]) is bool and all(type(v) is bool for v in proof["updates"].values()),
            "invalid historical evidence")
    for k, old in HISTORY.items():
        if proof["updates"][k]:
            require(_equal(graph["updates"][k]["metrics"], stable["updates"][old]["metrics"]),
                    "contradictory historical match")
    for key, pair in graph["comparisons"].items():
        x, y = (proof["updates"][k] for k in key.split("_vs_"))
        require((not pair["exact"] or x == y) and (not (x and y) or pair["exact"]),
                "contradictory step equality")
    if t is not None and all(proof["updates"].values()) and proof["starts"]:
        for i, flags in enumerate(graph_timing["first_two"], 1):
            require(t["states"][str(i)] is flags["state"]
                    and (flags["metrics"] or t["metrics"] < 120), "contradictory prefix")
