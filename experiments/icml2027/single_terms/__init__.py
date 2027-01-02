"""Frozen public identities for the two terminal single-query development readers."""

from pathlib import Path

from endpoint_correction import STEP, fetch, need, valid
from first_read.report import verify
from ordinary_backoff.table import validate
from ordinary_terms import BOUNDARY, ENDPOINT, anchors as ordinary_anchors

HERE = Path(__file__).resolve().parent
ONE = "7e3fb91ec26cf6b39e3aaeac33ddee833eebb058dc3929f1d0667b0513218dc0"
PRIOR = "e9157f750b73beb7f5d9ef2ec55fd094433dba87ebd23ea12918431d61057db3"


def anchors(arm, ordinary_receipt):
    need(type(arm) is str and arm in ("F1", "F2") and STEP == 11778, "unknown one-read arm")
    prior = validate(fetch(HERE.parent / "ordinary_backoff/result.json", PRIOR))
    need(valid(ordinary_receipt) and ordinary_receipt == prior["terms"], "wrong original terms")
    first = fetch(HERE.parent / "first_read/evidence/F1.json", ONE)
    verify(first, "F1", ENDPOINT)
    second, shared = ordinary_anchors("F2", STEP, BOUNDARY)
    need(
        prior["private_endpoint"] == first["other_receipt"] == second["receipt"]
        and prior["checkpoint"] == second["header"]["checkpoint"]
        and first["other_header"] == second["header"]
        and first["receipt"] != second["receipt"],
        "different paired archives",
    )
    return first, second, shared["header"]["identity"]
