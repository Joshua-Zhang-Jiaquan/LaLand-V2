"""An invented checkout and an exact release tree. No real git or remote calls."""

from hashlib import sha256

import pytest

from long_training import contract as c
from ops import controller as ops
from transfer_ops import campaign


def test_complete_publish_tree_required_and_frozen_worker_matches(tmp_path, monkeypatch):
    private = tmp_path / "private"
    commit = c.digest("fake commit")
    source = private / "release" / commit
    local = tmp_path / "checkout"
    files, tokens = [], []
    groups = (
        "ops",
        "confirmation_training",
        "confirmation_ops",
        "confirmation_qualify",
        "selection_proof",
        "transfer_ops",
        "transfer_qualify",
        "transfer_training",
        "transfer_readiness",
        "costing",
        "claim_audit",
        "dispatch_guard",
    )
    for name in groups:
        for entry in ("__init__.py", "worker.sh") if name.endswith("ops") else ("__init__.py",):
            rel = f"experiments/icml2027/{name}/{entry}"
            raw = (rel + "\n").encode()
            git = sha256(f"blob {len(raw)}".encode() + bytes(1) + raw).hexdigest()
            tokens.append(f"100644 blob {git}\t{rel}")
            files.append(f"{sha256(raw).hexdigest()}  {rel}\n")
            for root in (source, local):
                where = root / rel
                where.parent.mkdir(parents=True, exist_ok=True)
                where.write_bytes(raw)
    (source / "files.sha256").write_text("".join(sorted(files)))
    digest = ops.digest(source / "files.sha256")
    head = c.digest("independent remote")
    calls = []

    def fake(action, *args):
        calls.append(action)
        if action == "ls-remote":
            assert args == ("--heads", "origin", "refs/heads/" + ops.BRANCH)
            return head
        if action == "merge-base":
            assert args == ("--is-ancestor", commit, head)
            return ""
        if action == "rev-parse":
            return "sha256"
        assert action == "ls-tree" and commit in args
        return "\n".join(tokens)

    with pytest.raises(ValueError, match="mixed operational imports"):
        campaign.imports(local, {}, ("transfer_ops",))
    monkeypatch.setattr(campaign, "imports", lambda *args: None)
    monkeypatch.setattr(ops, "REPO", local)
    monkeypatch.setattr(ops, "git", fake)
    assert campaign.release(private, commit) == (source, digest)
    old = len(calls)
    monkeypatch.setattr(ops, "REPO", source)
    assert campaign.release(private, commit, worker=True) == (source, digest)
    assert len(calls) == old
    monkeypatch.setattr(ops, "REPO", local)
    launcher = source / campaign.PREFIX / "worker.sh"
    launcher.write_text("different executable")
    with pytest.raises(ValueError):
        campaign.release(private, commit)


def test_hardware_qualification_cannot_be_replaced_by_another_template(tmp_path, monkeypatch):
    from transfer_ops import account
    from .test_operations import setup

    z = setup(tmp_path, monkeypatch, c.digest("release"), c.digest("commit"))
    wrong = dict(z.template, workspace_id="unexpected")
    with pytest.raises(ValueError, match="wrong hardware proof"):
        account.snapshot(z.private, wrong, z.pilot, z.release)
