"""Public commitments for one development comparison of P2 page distances."""
from hashlib import sha256
from math import log
from pathlib import Path

from value_geometry import TRAIN, TRANSFER, previous, ref
from value_geometry.table import verify as check

PLAN = "19cbcd4e39a8aa2d38fbf8c7b596766cff30841605f0e4ffc8c338897719d4b2"
PARENT = "548a14f56ad2eca26dff62a380fb79d941d4f924ae4b1413dc7e686b5e988fe9"
FIELDS = dict(plan=PLAN, parent=PARENT, training=TRAIN, transfer=TRANSFER,
              version=1, fitting_rows=768, rows=1920, seed=42, generated=True, training_credit=0)
OLD = ("full", "null")
NEW = ("plain", "diagonal", "euclidean", "raw", "first")
HEADS = (NEW[0], *OLD, *NEW[1:])


def parent():
    here = Path(__file__).resolve().parent
    ref.need(sha256((here / "DESIGN.md").read_bytes()).hexdigest() == PLAN)
    return check(ref._source(here.parent / "value_geometry/result.json", PARENT), previous())


def decision(panel):
    lo, hi = panel["minus_plain"]["full"]["ci95"]
    s = panel["scores"]["plain"]
    return dict(plain_loss="lower" if lo > 0 else "higher" if hi < 0 else "unresolved",
                beats_null=panel["minus_plain"]["null"]["ci95"][0] > 0,
                below_log_two=s["nll"] < log(2), majority=s["correct"] > 96)
