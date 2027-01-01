"""Frozen input identifiers and evaluation order for two new paired fits."""
from hashlib import sha256
from pathlib import Path

from soft_pairs.preset import EXPECTED, INITIAL, VIEWS, need, protocol as native

DESIGN = "3e7a774a7d4732375519f6fcf90f39716278236cf55546f625a55a215c1c8aa3"
CONTROL = "15a1523d27be900616a0d3d5df405ddc820582edc7c3fd6298d3fbddc6b7d85b"
STUDIES = ("native", "additive", "distance")
PARAMETERS = 2720


def protocol(arm, branch):
    need(arm == "P2" and branch in STUDIES, "unregistered comparison")
    need(sha256(Path(__file__).with_name("DESIGN.md").read_bytes()).hexdigest() == DESIGN,
         "changed design")
    base = native(arm, "native")
    return base if branch == "native" else dict(base, design=DESIGN, branch=branch)


def conditions(arm, branch):
    protocol(arm, branch)
    yield from ((v, "intact") for v in VIEWS)
    yield "split", "no_memory"
    if branch != "native":
        yield "split", "off"
    if branch == "distance":
        yield "split", "additive"
    yield "split", "no_feedback"
