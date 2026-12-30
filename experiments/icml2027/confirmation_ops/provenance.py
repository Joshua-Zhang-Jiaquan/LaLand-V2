"""Carry the independently witnessed C decision into the six-run designation."""

from dataclasses import asdict
from pathlib import Path

from data import check, sha
import selection_proof
from long_training import contract as c


def bound(private, approval, registration):
    """Verify the hash-only endorsement also on workers after the cohort has started."""
    from .mission import confined, record

    vault = confined(private, "locks", "phase-d")
    pin = approval["endorsement"]
    _, raw = record(vault, pin)
    doc = registration.packet
    proof = selection_proof.Endorsement(
        source=sha(Path(selection_proof.__file__)),
        review=raw["review"],
        operation=raw["operation"],
        receipt=raw["receipt"],
        evidence=raw["evidence"],
        shortlist=doc["intent"]["shortlist"],
        nominees=c.digest(doc["nominees"]),
        selection=doc["intent"]["selection"],
        registered=registration.registered,
        expected=registration.expected,
        proposed=registration.approved,
    )
    check(
        raw == asdict(proof)
        and proof.sha256 == pin
        and all(c.is_hash(v) for k, v in raw.items() if k != "protocol"),
        "different approved selection or code",
    )
    return proof


def witness(task, pilot, lease):
    """Rebuild the score receipt and proposal before the active marker can be created."""
    reg = task.run.registration
    proof = bound(task.private, task.approval, reg)
    replay = selection_proof.verify(
        task.private,
        pilot,
        reg,
        review=proof.review,
        operation=proof.operation,
        receipt=proof.receipt,
        evidence=proof.evidence,
        endorsement=proof.sha256,
        lease=lease,
    )
    check(proof == replay, "endorsement replay differs")
