"""Follow a synthetic external output store through approval, dispatch and rank admission."""

import shlex

import pytest

from confirmation_schedule import plan
from long_training import contract as c
from ops import controller as ops
from transfer_ops import campaign, mission, train, worker
import transfer_ops.tests.test_operations as mocks
from transfer_training import receipts


def snapshot(root):
    return {p: ops.digest(p) if p.is_file() else None for p in root.rglob("*")}


def test_external_pair_store_agrees_across_controller_worker_and_rank(tmp_path, monkeypatch):
    try:
        sample = mocks.build(monkeypatch)
        release = sample.packet["release"]
        z = mocks.setup(
            tmp_path / "campaign", monkeypatch, release["release_sha256"], release["commit"]
        )
        y = mocks.calibration(z, sample, monkeypatch)
        t = mocks.production(z, sample, y)
        monkeypatch.setattr(mission.config, "releases", lambda root: t.arm.releases)
        wheel = z.pilot.parent / "runtime/wheels" / ops.TOKENIZERS
        wheel.parent.mkdir(parents=True)
        wheel.write_text("synthetic wheel")
        monkeypatch.setattr(ops, "TOKENIZER_WHEEL", ops.digest(wheel))

        base = tmp_path / "second"
        base.mkdir(mode=0o700)
        marker = dict(
            protocol="seed45-store-marker-v1", store_id=c.digest("unique synthetic store")
        )
        identity = base / ".laland-transfer-store.json"
        identity.write_bytes(c.canonical(marker))
        identity.chmod(0o600)
        store = z.put(
            dict(
                protocol="seed45-output-store-v1",
                base=str(base),
                marker=c.digest(marker),
                allocation=t.auth["allocation"],
                release=t.auth["release"],
                calibration_approval=y.a,
            )
        )
        approval = z.put(dict(t.auth, output_store=store))
        op = dict(t.op, approval=approval)
        pin = z.put(op)
        root = base / approval
        root.mkdir(mode=0o700)
        ctx = campaign.Campaign.load(
            z.private, z.src, z.release, z.template, approval, pilot=z.pilot
        )
        assert ctx.root == root and ctx.scratch == y.root
        assert y.root.is_relative_to(z.private / "transfer/calibration")
        assert t.context.root == z.private / "transfer/pairs" / t.approval
        assert mission.proposal(ctx, t.arm.name, 16384, 120)["grant_sha256"] == op["permit"]

        names = ("parent16", "parent65", "preflight", "staged")
        stages = tuple(root / stage / t.arm.name for stage in names)
        admissions = []
        original = receipts.verify

        def observe(paths, *args):
            admissions.append((paths.parent16, paths.parent65, paths.preflight, paths.out))
            return original(paths, *args)

        monkeypatch.setattr(receipts, "verify", observe)
        before = snapshot(tmp_path)
        dry = z.cli(approval, pin)
        assert dry["dry_run"] and dry["attempt"] == "003" and len(z.fake.posts) == 4
        assert admissions == [stages] and snapshot(tmp_path) == before
        scratch = snapshot(y.root)

        # Only the in-memory scheduler receives the synthetic request.
        queued = z.cli(approval, pin, ["--submit"])
        work = z.private / "ledger" / t.arm.name / queued["attempt"]
        argv = shlex.split(z.fake.posts[-1]["command"])
        assert argv[2:5] == list(map(str, (work, z.private, z.pilot)))
        assert argv[-1] == ops.digest(work / "manifest.json")
        command, admitted = worker.verify(work, z.private, z.pilot, argv[-1])
        assert "transfer_ops.train" in command and admitted == op
        assert admissions == [stages] * 3

        launches = []

        def capture(paths, arm, grant, permit, pilot, teacher):
            assert arm.name == t.arm.name and pilot == z.pilot and teacher is None
            assert c.digest(grant) == permit == op["permit"]
            launches.append((paths.parent16, paths.parent65, paths.preflight, paths.out))

        monkeypatch.setattr(train.hardware_check, "environment", lambda env: None)
        monkeypatch.setattr(train.hardware_check, "hardware", lambda env: None)
        monkeypatch.setattr(train, "launch", capture)
        monkeypatch.setenv("TRANSFER_MANIFEST_SHA256", argv[-1])
        train.rank(z.private, z.pilot, work, approval, pin)
        assert launches == [stages]

        # Replace the marker with a different, well-formed identity after acceptance.
        identity.write_bytes(c.canonical(dict(marker, store_id=c.digest("another store"))))
        with pytest.raises(ValueError):
            worker.verify(work, z.private, z.pilot, argv[-1])
        with pytest.raises(ValueError):
            train.rank(z.private, z.pilot, work, approval, pin)
        assert len(launches) == 1 and len(z.fake.posts) == 5
        assert snapshot(y.root) == scratch and not (z.private / "transfer/pairs").exists()
        assert set(base.iterdir()) == {root, identity} and not any(root.iterdir())
    finally:
        plan.order_id.cache_clear()
