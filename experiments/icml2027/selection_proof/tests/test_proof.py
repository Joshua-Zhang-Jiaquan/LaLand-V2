"""Exercise both sides of the boundary with synthetic isolated fixtures."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
import fcntl
import json

import pytest

from confirmation import selection
from confirmation_schedule import plan
from confirmation_training.tests import support
from evaluation.long_context import digest, is_hash
from phase_c_handoff import operator
from phase_c_handoff.tests import fakes
from phase_c_handoff.tests.test_handoff import launch
import selection_proof as proof


def test_private_replay_uses_full_evidence_and_preserves_lease(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    args = dict(launch(z), receipt=fakes.measure(z))
    prior = operator.execute(**args)
    pins = dict(args, evidence=prior["evidence_sha256"])
    with (z.private / "dispatch.lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outcome, releases = proof._replay(**pins, lease=lease)
        assert releases == z.files and outcome["evidence"] == prior["bridge_sha256"]
        assert not lease.closed
        with pytest.raises(BlockingIOError):
            proof._replay(**pins, lease=None)
    with pytest.raises(ValueError, match="different reviewed evidence"):
        proof._replay(**dict(pins, evidence=prior["bridge_sha256"]), lease=None)
    with (z.pilot / "request-003.json").open("rb") as other:
        with pytest.raises(ValueError, match="different dispatch lease"):
            proof._replay(**pins, lease=other)
    assert not z.calls


def test_terminal_hold_blocks_endorsement(tmp_path, monkeypatch):
    z = fakes.setup(tmp_path, monkeypatch)
    args = launch(z)
    with pytest.raises(ValueError, match="full reviewed development"):
        proof._replay(
            **args, receipt=fakes.measure(z, shift=True), evidence=digest("held"), lease=None
        )
    assert not z.calls


@pytest.fixture
def ready(monkeypatch):
    # The confirmation test cohort covers all 38 catalog entries. Freeze its
    # upstream boundary while exercising the actual Phase D proposal and lock.
    doc = support.packet(monkeypatch)
    result = selection.score(doc["nominees"], expected_sha256=doc["intent"]["shortlist"])
    outcome = deepcopy(
        dict(packet=doc["nominees"], selection=result, selection_sha256=digest(result))
    )
    releases = deepcopy(doc["releases"])
    monkeypatch.setattr(proof, "_replay", lambda *args: (outcome, releases))
    pins = {k: digest(k) for k in ("review", "operation", "receipt", "evidence")}
    try:
        yield doc, pins
    finally:
        plan.order_id.cache_clear()


def test_canonical_endorsement_and_approved_lock(ready):
    doc, pins = ready
    reg = support.registration(doc)
    item = proof.endorse(None, None, doc, **pins, **support.fakes.pins(doc))
    restored = support.registration(json.loads(json.dumps(doc, sort_keys=True)))
    assert restored.approved == reg.approved == item.proposed
    assert item.protocol == proof.VERSION and item.sha256 == digest(asdict(item))
    assert all(is_hash(v) for k, v in asdict(item).items() if k != "protocol")
    with pytest.raises(FrozenInstanceError):
        item.review = digest("changed")
    assert proof.verify(None, None, restored, **pins, endorsement=item.sha256) == item
    with pytest.raises(ValueError, match="unapproved selection"):
        proof.verify(None, None, reg, **pins, endorsement=item.evidence)
    changed = dict(reg.lock, trainer="legacy")
    with pytest.raises(ValueError, match="unapproved selection"):
        proof.verify(
            None,
            None,
            replace(reg, lock=changed, approved=digest(changed)),
            **pins,
            endorsement=item.sha256,
        )


def test_self_consistent_alternative_selection_is_insufficient(ready):
    doc, pins = ready
    # Preserve the winning pair and refresh every proposal pin after changing
    # just one measured serving cost. The original hardware packet must prevail.
    nominees = doc["nominees"]
    name = nominees["shortlist"]["finalists"][0]
    nominees["results"][name]["gpu_hours"]["seconds_per_token"] *= 2
    result = selection.score(nominees, expected_sha256=doc["intent"]["shortlist"])
    doc["intent"]["selection"] = digest(result)
    reg = support.registration(doc).verify()
    with pytest.raises(ValueError, match="hardware replay"):
        proof.endorse(
            None, None, reg.packet, **pins, registered=reg.registered, expected=reg.expected
        )


def test_missing_inputs_and_stale_approval(ready):
    doc, pins = ready
    inputs = dict(pins, **support.fakes.pins(doc))
    for key in inputs:
        with pytest.raises(ValueError, match="independent pins"):
            proof.endorse(None, None, doc, **dict(inputs, **{key: None}))
    with pytest.raises(ValueError, match="changed confirmation registration"):
        proof.endorse(None, None, doc, **dict(inputs, expected=digest("stale")))
