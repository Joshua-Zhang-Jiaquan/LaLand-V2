"""Replay the reviewed Phase C handoff before approving the Phase D registration."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import fcntl
import json
import os
from pathlib import Path


VERSION = "phase-c-selection-proof-v1"


@dataclass(frozen=True, slots=True)
class Endorsement:
    protocol: str = field(default=VERSION, init=False)
    source: str
    review: str
    operation: str
    receipt: str
    evidence: str
    shortlist: str
    nominees: str
    selection: str
    registered: str
    expected: str
    proposed: str

    @property
    def sha256(self):
        from evaluation.long_context import digest

        return digest(asdict(self))


def _replay(private, pilot, lease, review, operation, receipt, evidence):
    """Run the read-only branch of phase_c_handoff.operator under one dispatch lease."""
    from data import check
    from evaluation.long_context import digest
    from ops import controller as ops
    from phase_c_handoff import contract, operator, replay
    from phase_c_intake import review as r

    check(
        all(
            isinstance(p, Path)
            and p.is_dir()
            and p.resolve() == p
            and not p.is_relative_to(ops.REPO)
            for p in (private, pilot)
        ),
        "private absolute paths only",
    )
    path = r.file(private / "dispatch.lock")
    with path.open("rb") if lease is None else nullcontext(lease) as fp:
        # Reassert the exclusive lock on the same open file description. A borrowed
        # descriptor stays locked and open when the caller resumes admission.
        check(os.path.samestat(os.fstat(fp.fileno()), path.stat()), "different dispatch lease")
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        approved = r.pinned(private / "locks/phase-c", operation)
        op, template, lock, members, releases = contract.assemble(private, pilot, review)
        check(approved == op and digest(op) == operation, "stale score operation")
        operator.state(private, op, replay=True)
        result = replay.review_packet(
            private,
            pilot,
            template,
            op,
            lock,
            members,
            releases,
            receipt=receipt,
            expected=evidence,
        )
        check(
            result["status"] == "development_review_only"
            and result["consistent"] is True
            and result["evidence_sha256"] == evidence
            and result["outcome"]["evidence"] == result["bridge_sha256"],
            "full reviewed development evidence required",
        )
        return result["outcome"], releases


def endorse(
    private,
    pilot,
    packet,
    *,
    review,
    operation,
    receipt,
    evidence,
    registered,
    expected,
    lease=None,
):
    """Propose a hash-only endorsement for independent review. No approval is written."""
    from confirmation_training import registration as reg
    from data import check, sha
    from long_training.contract import canonical, digest, is_hash

    check(
        all(is_hash(x) for x in (review, operation, receipt, evidence, registered, expected)),
        "independent pins required",
    )
    # Use the order a canonical file reader will see, including the four NLL keys.
    doc = json.loads(canonical(packet))
    intent = doc["intent"]
    check(
        digest(doc) == expected
        and digest(intent) == registered
        and doc["protocol"] == reg.VERSION
        and intent["stage"] == "confirmation",
        "changed confirmation registration",
    )
    outcome, releases = _replay(private, pilot, lease, review, operation, receipt, evidence)
    nominees = digest(outcome["packet"])
    check(
        nominees == digest(doc["nominees"])
        and digest(releases) == digest(doc["releases"])
        and digest(outcome["packet"]["shortlist"]) == intent["shortlist"]
        and outcome["selection"]["matched_hours"] is True
        and digest(outcome["selection"]) == outcome["selection_sha256"] == intent["selection"],
        "registration differs from hardware replay",
    )
    # Recompute the ranking and paired roster, including unique winners and the
    # physical training schedules, with the frozen confirmation reader.
    proposed = reg.proposed(doc, registered=registered, expected=expected)
    return Endorsement(
        source=sha(Path(__file__)),
        review=review,
        operation=operation,
        receipt=receipt,
        evidence=evidence,
        shortlist=intent["shortlist"],
        nominees=nominees,
        selection=intent["selection"],
        registered=registered,
        expected=expected,
        proposed=digest(proposed),
    )


def verify(
    private, pilot, registration, *, review, operation, receipt, evidence, endorsement, lease=None
):
    """Require a fresh replay against both independently approved hashes."""
    from confirmation_training.registration import Registration
    from data import check
    from evaluation.long_context import digest, is_hash

    check(
        type(registration) is Registration
        and is_hash(endorsement)
        and digest(registration.lock) == registration.approved,
        "approved registration required",
    )
    proof = endorse(
        private,
        pilot,
        registration.packet,
        review=review,
        operation=operation,
        receipt=receipt,
        evidence=evidence,
        registered=registration.registered,
        expected=registration.expected,
        lease=lease,
    )
    check(
        proof.sha256 == endorsement and proof.proposed == registration.approved,
        "unapproved selection or changed roster",
    )
    return proof
