"""Registration, pinned aggregate and the single unfamiliar-value test."""
from hashlib import sha256
from math import log
from pathlib import Path

from value_difference import TRAIN, TRANSFER, parent, ref
from value_difference.table import verify as check

PLAN = "04db4d73fe7090e2be59ba24950ab683baeeb2148715e977cca79fb33bd4f356"
PRIOR = "97579341a0f2814df9a675b7318a12ce7c97cc95467196e0bb4a8ce5d393db2e"
FIELDS = dict(plan=PLAN, parent=PRIOR, training=TRAIN, transfer=TRANSFER,
              version=1, fitting_rows=768, rows=1920, seed=42, generated=True, training_credit=0)
HEADS = ("axis", "full", "null", "novelty")
PAIRS = {"axis_full": ("axis", "full"), "null_full": ("null", "full"),
         "axis_novelty": ("axis", "novelty")}


def previous():
    here = Path(__file__).resolve().parent
    ref.need(sha256((here / "DESIGN.md").read_bytes()).hexdigest() == PLAN)
    return check(ref._source(here.parent / "value_difference/result.json", PRIOR), parent())


def passes(panel):
    scores = panel["scores"]["full"]
    return (scores["nll"] < log(2) and scores["correct"] > 96 and
            all(panel["effects"][k]["ci95"][0] > 0 for k in ("axis_full", "null_full")))
