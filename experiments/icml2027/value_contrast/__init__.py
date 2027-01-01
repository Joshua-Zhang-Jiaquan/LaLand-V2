"""Registered synthetic comparison. Keep aggregate checks independent of NumPy."""
from hashlib import sha256
from math import log
from pathlib import Path

from neural_views import table as original

HERE = Path(__file__).resolve().parent
PLAN = "c2ff9f948fdd53b014d071a8323131ccf2b1416e34500e41e278291a523db96d"
TRAIN = "654c4809cff6df945b616b9e198116e3562693407743cb441d5d05409e7dafa9"
TRANSFER = "dea0ae7c7956d625683b95c34f19929f13154c7c941c3bc7b937a730fca85d87"
PARENT = "12d0e39e799c339aa1256ed103c56eae3d3c3713eb076cd5c4d1136246fcd369"
VIEWS = "c8dde502007f9a7550ccebaf0f1dad3edf7de78340b6ec8152a2cbd682ad0da4"
NEW = ("contrast", "within", "linear", "additive")
OLD = ("aligned", "cross")
HEADS = NEW + OLD


def sources():
    original.need(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == PLAN)
    raw = original._source(HERE.parent / "neural_views/result.json", VIEWS)
    original.need(raw["training"] == TRAIN and raw["parent"] == PARENT)
    return original.verify(raw, TRANSFER)


def decision(panel):
    scores = panel["scores"]["contrast"]
    return dict(loss_advantage=all(panel["minus_contrast"][h]["ci95"][0] > 0 for h in OLD),
                majority=scores["correct"] > 96, below_log_two=scores["nll"] < log(2))
