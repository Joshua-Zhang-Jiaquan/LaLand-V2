"""A registered ordering and scale diagnostic on previously examined synthetic panels."""
from hashlib import sha256
from pathlib import Path

from value_plain import TRAIN, TRANSFER, parent, ref
from value_plain.table import verify as check

PLAN = "a05bb963c2387cc5cb2fa369126fb71db728b059ab7d79c241a78069469dc424"
PARENT = "876d013a55d1eda1dd812f2ea4a6f7465b30f93427ce99c2cdef4ec212a6c340"
ORDER = "816d7ddedfa0b3ef9f46b0b5dd8a4e5a6f358825e08fec1c37118554fdc2aadc"
FIELDS = dict(plan=PLAN, parent=PARENT, training=TRAIN, transfer=TRANSFER, permutation=ORDER,
              version=1, fitting_rows=768, rows=1920, seed=42, generated=True, training_credit=0)
HEADS = ("plain", "full", "shuffled")


def sources():
    here = Path(__file__).resolve().parent
    ref.need(sha256((here / "DESIGN.md").read_bytes()).hexdigest() == PLAN)
    earlier = parent()
    return check(ref._source(here.parent / "value_plain/result.json", PARENT), earlier), earlier


def decision(studies):
    lo, hi = studies["replica"]["unseen"]["stats"]["plain"]["ci95"]
    return "above chance" if lo > .5 else "reversed" if hi < .5 else "unresolved"
