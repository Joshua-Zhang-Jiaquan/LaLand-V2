from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import selection_proof
from confirmation_ops import ledger, provenance
from data import sha
from long_training import contract as c


def test_proposal_and_evidence_are_both_bound(tmp_path, monkeypatch):
    vault = tmp_path / "locks/phase-d"
    vault.mkdir(parents=True)
    keys = (
        "review",
        "operation",
        "receipt",
        "evidence",
        "shortlist",
        "selection",
        "registered",
        "expected",
        "proposed",
    )
    values = {key: c.digest(key) for key in keys}
    reg = SimpleNamespace(
        packet=dict(
            intent=dict(shortlist=values["shortlist"], selection=values["selection"]),
            nominees={"type": "synthetic"},
        ),
        registered=values["registered"],
        expected=values["expected"],
        approved=values["proposed"],
    )
    proof = selection_proof.Endorsement(
        source=sha(Path(selection_proof.__file__)),
        nominees=c.digest(reg.packet["nominees"]),
        **values,
    )
    auth = dict(endorsement=ledger.store(tmp_path, asdict(proof)))
    task = SimpleNamespace(private=tmp_path, approval=auth, run=SimpleNamespace(registration=reg))
    assert provenance.bound(tmp_path, auth, reg) == proof
    seen = []

    def check(*args, **kw):
        seen.append(kw)
        return proof

    monkeypatch.setattr(selection_proof, "verify", check)
    provenance.witness(task, tmp_path / "input", "test-lock")
    assert seen == [
        dict(**{k: values[k] for k in keys[:4]}, endorsement=proof.sha256, lease="test-lock")
    ]
    for key in (
        "protocol",
        "source",
        "nominees",
        "shortlist",
        "selection",
        "registered",
        "expected",
        "proposed",
    ):
        altered = ledger.store(tmp_path, dict(asdict(proof), **{key: c.digest("changed")}))
        with pytest.raises(ValueError):
            provenance.bound(tmp_path, dict(endorsement=altered), reg)
