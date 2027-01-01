"""Paired scalar distances on one previously registered P2 page encoder."""

from hashlib import sha256
from pathlib import Path

from value_contrast import TRAIN, TRANSFER, sources, original as ref
from value_contrast.table import verify as check_parent

PLAN = "9f3897878ae73cda9d7513911a296a1efad6017c75d9058f516c2566e8d0e1de"
PARENT = "b2af709b89ac8cb801e8457e532d9cec023629ba1b3cecd484069c2ffd2ea712"
DISTANCES = ("squared", "absolute")
HEADS = ("product", *DISTANCES)
FIELDS = dict(plan=PLAN, parent=PARENT, training=TRAIN, transfer=TRANSFER,
              version=1, fitting_rows=768, rows=1920, seed=42, generated=True, training_credit=0)


def parent():
    here = Path(__file__).resolve().parent
    ref.need(sha256((here / "DESIGN.md").read_bytes()).hexdigest() == PLAN)
    raw = ref._source(here.parent / "value_contrast/result.json", PARENT)
    return check_parent(raw, sources())


def better(namespaces):
    panel = namespaces["replica"]["panels"]["distractors"]
    return panel["effects"]["squared"]["loss"]["ci95"][0] > 0
