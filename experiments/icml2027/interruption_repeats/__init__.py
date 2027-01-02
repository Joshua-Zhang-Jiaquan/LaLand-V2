"""Post-scoring repeat analysis. No decisions or changes to the parent forecasts."""

from hashlib import sha256
import json
from pathlib import Path

from interrupted.verify import validate as verify
from short_report_262 import keys, near, require
from vote_state import DOMAINS, stamp, wire

HERE = Path(__file__).resolve().parent
DESIGN = "6c4943b85d38c108c34d2ca823e3c1e131db4f7f40dc213ab4401384af3b687b"
PIN = "e0c8cd29993d696ec4ff04f92a307c06de5584ca18de78066970e14402d70026"


def parent(replayed=None):
    data = (HERE.parent/"interrupted/result.json").read_bytes()
    require(sha256(data).hexdigest() == PIN, "wrong earlier result")
    original = verify(json.loads(data))
    require(data == wire(original) and (replayed is None or data == wire(replayed)),
            "failed earlier replay")
    return original


def header():
    earlier = parent()["source"]
    require(stamp(HERE/"DESIGN.md") == DESIGN, "changed question")
    units = ("__init__", "run", "spans", "report")
    source = sha256(wire([stamp(HERE/(u+".py")) for u in units])).hexdigest()
    return dict(version="interruption-repeats-v1", implementation=source, design=DESIGN,
                parent=PIN, earlier=earlier, retrospective=True)


def validate(result):
    from . import report
    keys(result, ("source", "summary"))
    require(wire(result["source"]) == wire(header()), "wrong source")
    old = parent()
    prev = old["comparison"]
    s = report.validate(result["summary"])
    for k in ("histories", "pairs"):
        require(s["overlap_"+k] == old["overlap"]["own_overlap_"+k], "own matches changed")
    for part, p in zip((s, *s["splits"]), (prev, *prev["splits"]), strict=True):
        for name, effect in part["effects"].items():
            other = p["effects"][name]
            require(near(effect["mean"], other["mean"])
                    and all(near(effect["by_domain"][d], other["by_domain"][d]) for d in DOMAINS)
                    and all(effect[k] == other[k] for k in ("better", "worse", "ties")),
                    "changed contrast")
            if "split" in p:
                retained = (effect["mean"]-effect["top3"])*60
                require(near(retained, other["trimmed"]*(60-other["removed"])),
                        "inconsistent trimming")
    return result
