"""All timings, decisions and hardware identities here are invented for rejection tests."""

from copy import deepcopy
from dataclasses import asdict

import pytest

from long_training import contract as c
from transfer_readiness import capacity
from transfer_readiness.tests.test_handoff import records
from transfer_training.tests.examples import _path
from transfer_qualify import fixture, protocol as p, scratch, verify, worker

d = c.digest


def reservation(root):
    return dict(
        not_before=10000,
        not_after=30000,
        path_seconds=2500,
        scratch_sha256=d(str(root)),
        allocation_sha256=d("fake allocation"),
    )


def stub_record(grant, role, mode):
    arm = grant.arms[role]
    recipe = worker.recipe_for(arm, mode)
    name = p.slot(role, mode)
    student = d(["init", role])
    teacher = d("generated random teacher") if arm["teacher"] else None
    begin = 10100 + 3000 * p.SLOTS.index(name)
    path = _path(arm, mode, 50000.0)
    return dict(
        protocol=p.RECEIPT,
        **grant.common(),
        decision_sha256=grant.decision_sha256,
        devices=[
            dict(rank=i, device="synthetic H100", capability=[9, 0], total_bytes=80 * capacity.GIB)
            for i in range(8)
        ],
        meta=dict(
            protocol=p.RECEIPT,
            permit_sha256=grant.pin,
            slot=name,
            step=1,
            input_sha256=p.INPUT,
            arm=p.label(arm),
            recipe_sha256=d(recipe.fixed()),
            initial_sample_sha256=student,
            teacher_sample_sha256=teacher,
            teacher_seed=fixture.TEACHER_SEED if teacher else None,
        ),
        observed_bf16_calls=[4] * 8,
        checkpoint_bytes=arm["memory"]["checkpoint_tensor_bytes"] + 1024,
        restored_sample_sha256=d([name, "state"]),
        started_unix=begin,
        finished_unix=begin + 1400,
        elapsed_seconds=1400,
        path=path,
    )


@pytest.fixture(scope="module")
def data():
    arms = {k: capacity.arm(v) for k, v in (("candidate", "23-latent"), ("control", "17-lexical"))}
    grant = p.Grant(
        d("permit"), d("release"), p.sources(), d("approved"), reservation(p.ROOT), arms
    )
    return grant, {p.slot(k, m): stub_record(grant, k, m) for k in p.ROLES for m in p.MODES}


def test_consumer_roundtrip(data):
    grant, items = data
    output, report = verify.assemble(grant, items)
    assert d(output) == report["measured_sha256"] and report["input_sha256"] == fixture.identity()
    assert not report["trained_quality_measured"] and not report["serving_measured"]
    assert report["measured_h100_hours"] > 0


@pytest.mark.parametrize(
    "issue",
    [
        "overlap",
        "budget",
        "teacher",
        "activation",
        "rng-order",
        "path-swap",
        "profile",
        "replayed-input",
        "replayed-checkpoint",
        "duplicate-state",
        "reused-init",
        "memory",
        "bf16",
        "wrong-width",
        "device",
        "arm",
        "bad-clock",
        "broken-gradient",
        "changed-call-count",
        "shorten",
        "changed-load",
        "device-type",
        "bad-billing",
    ],
)
def test_tampering(data, issue):
    grant, all_records = data
    items = deepcopy(all_records)
    rec = items["candidate-packed"]
    path = rec["path"]
    if issue == "overlap":
        for key in ("started_unix", "finished_unix"):
            rec[key] = items["control-stream"][key]
    elif issue == "budget":
        rec["finished_unix"] = rec["started_unix"] + 2400
    elif issue == "teacher":
        rec["meta"]["teacher_sample_sha256"] = None
    elif issue == "activation":
        rec["meta"]["permit_sha256"] = d("other")
    elif issue == "rng-order":
        path["rows"][6]["input_sha256"] = path["rows"][5]["input_sha256"]
    elif issue == "path-swap":
        rec["meta"]["slot"] = "candidate-stream"
    elif issue == "profile":
        path["profile"]["measured"] = 99
    elif issue == "replayed-input":
        path["replay"]["input_sha256"] = p.INPUT
    elif issue == "replayed-checkpoint":
        path["replay"]["checkpoint_sha256"] = d("wrong")
    elif issue == "duplicate-state":
        path["checkpoint_sha256"] = path["replay"]["checkpoint_sha256"] = items["control-packed"][
            "path"
        ]["checkpoint_sha256"]
    elif issue == "reused-init":
        rec["meta"]["initial_sample_sha256"] = d("replacement")
    elif issue == "memory":
        path["rows"][17]["peak_board_fraction"] = 0.98
    elif issue == "bf16":
        rec["observed_bf16_calls"][5] = 0
    elif issue == "wrong-width":
        path["rows"][60]["width"] = 4096
    elif issue == "device":
        rec["devices"][7]["device"] = "MIG H100"
    elif issue == "arm":
        rec["meta"]["arm"]["config_sha256"] = d("other")
    elif issue == "bad-clock":
        path["rows"][1]["hours"] = path["rows"][0]["hours"]
    elif issue == "broken-gradient":
        path["replay"]["checks"][0]["gradient_values"] -= 1
    elif issue == "shorten":
        rec["finished_unix"] = rec["started_unix"] + 1
    elif issue == "changed-load":
        path["execution"]["workers"][2]["logical_bytes"]["optimizer"] += 4
        path["replay"]["execution_sha256"] = d(path["execution"])
    elif issue == "device-type":
        rec["devices"][0]["capability"] = [9, False]
    elif issue == "bad-billing":
        path["rows"][1]["hours"] -= 0.1 * path["rows"][1]["seconds"] * 8 / 3600
    elif issue == "changed-call-count":
        path["rows"].pop(20)
    with pytest.raises(ValueError):
        verify.assemble(grant, items)


def test_full_case_free_permit_and_offline_reassembly(records, monkeypatch, tmp_path):
    reg, arms, review, handoff, _future = records
    root = tmp_path / "private"
    root.mkdir(mode=0o700)
    # Only substitute the missing external archive. The case-free registration,
    # aggregate review, decision, software and four artifacts all verify.
    monkeypatch.setattr(p, "release", lambda pin, assemble: None)
    permit = dict(
        protocol=p.PERMIT,
        registration=asdict(reg),
        review=review,
        handoff=handoff,
        decision_sha256=d(handoff),
        release_sha256=d("test release"),
        window=reservation(root),
        **p.software(),
    )
    path = tmp_path / "permit.json"
    pin = scratch.publish(path, permit)
    grant = p.load(path, pin, root, assemble=True)
    assert grant.arms == arms
    with pytest.raises(ValueError):
        p.load(path, d("different"), root, assemble=True)
    changed = deepcopy(handoff)
    changed["approved_for_transfer"] = False
    with pytest.raises(ValueError):
        p.reviewed_pair(asdict(reg), review, changed, d(changed))
    pins = {}
    for role in p.ROLES:
        for mode in p.MODES:
            name = p.slot(role, mode)
            holder = scratch.Scratch(root, name)
            holder.acquire()
            try:
                rec = stub_record(grant, role, mode)
                pins[name] = scratch.publish(holder.slot / scratch.RECORD, rec)
            finally:
                holder.close()
    result = verify.offline(root, path, pin, pins)
    assert result["verified"] and not result["training_authorized"]
    out = result["calibration_sha256"]
    assert result == verify.offline(root, path, pin, pins, out)
    with pytest.raises(ValueError):
        verify.offline(root, path, pin, pins, d("different"))
    with pytest.raises(ValueError):
        verify.offline(root, path, pin, pins)
    with pytest.raises(ValueError):
        verify.offline(root, path, pin, dict(pins, **{"candidate-stream": d("replaced")}), out)


def test_scratch_lock_reuse_directory_and_symlink(tmp_path):
    tmp_path.chmod(0o700)
    held = scratch.Scratch(tmp_path, p.SLOTS[0])
    other = scratch.Scratch(tmp_path, p.SLOTS[1])
    held.acquire()
    try:
        with pytest.raises(BlockingIOError):
            other.acquire()
    finally:
        held.close()
    with pytest.raises(ValueError):
        other.acquire()
    scratch.publish(held.slot / scratch.RECORD, {"data": 1})
    with pytest.raises(ValueError):
        held.acquire()
    target = tmp_path / "other"
    target.symlink_to(held.slot, target_is_directory=True)
    with pytest.raises(ValueError):
        scratch.private(target, True)
    with pytest.raises(ValueError):
        other.acquire()


def test_reject_bad_environment_and_redirects(tmp_path):
    env = dict(LOCAL_RANK="2", RANK="2", LOCAL_WORLD_SIZE="8", WORLD_SIZE="8")
    assert worker.environment(env) == 2
    for key, value in [
        ("WORLD_SIZE", "16"),
        ("RANK", "0"),
        ("TORCHELASTIC_RESTART_COUNT", "1"),
        ("GROUP_RANK", "2"),
    ]:
        with pytest.raises(ValueError):
            worker.environment(dict(env, **{key: value}))
    for bad in (
        dict(path_seconds=120),
        dict(not_after=10500, not_before=11000),
        dict(scratch_sha256=d("other")),
    ):
        with pytest.raises(ValueError):
            p.check_window(dict(reservation(tmp_path), **bad), tmp_path)
    with pytest.raises(ValueError):
        p.release(d("not a pinned release"), assemble=False)
