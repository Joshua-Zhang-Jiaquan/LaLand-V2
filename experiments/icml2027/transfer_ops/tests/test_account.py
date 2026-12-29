"""Independent scheduler accounting, including jobs in another project."""

import fcntl
import pytest

from long_training import contract as c
from ops import controller as ops
from transfer_ops import account, journal, ledger, protocol as p

from .test_operations import setup

d = c.digest


@pytest.fixture
def system(tmp_path, monkeypatch):
    return setup(tmp_path, monkeypatch, d("release"), d("commit"))


def snapshot(z):
    return account.snapshot(z.private, z.template, z.pilot, z.release)


def peer(key, n, status):
    return dict(
        status=status,
        job_id=key,
        project_id="peer-project",
        logic_compute_group_id="external-group",
        gpu_count=n,
        name="other",
    )


def test_peer_reservations_include_waiting_and_same_lease(system):
    z = system
    z.fake.peers.extend([peer("outside", 16, "job_running"), peer("queued", 8, "job_pending")])
    state = snapshot(z)
    assert state["committed"] == 24
    job = dict(id="t23-latent-s45", minutes=60, phase="transfer")
    assert account.admit(state, job)["reserved_h100_hours"] == 8
    z.fake.peers.append(peer("third", 1, "job_queuing"))
    with pytest.raises(ValueError):
        account.admit(snapshot(z), job)
    with (z.private / "dispatch.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            z.cli(d("approval"), d("op"), ["--submit"])
    assert not z.fake.posts


def test_pilot_stays_reserved_until_exit(system):
    z = system
    z.fake.jobs["pilot"].update(status="job_running", running_time_ms=5000)
    row = snapshot(z)
    assert row["committed"] == 8
    assert row["charged_and_reserved"]["diagnose"] == pytest.approx(384 + 30 * 8 / 3600)


@pytest.mark.parametrize(
    "failure", ["empty", "repeated", "incomplete", "foreign", "prior", "negative", "over"]
)
def test_missing_or_ambiguous_accounting(system, monkeypatch, failure):
    z = system
    if failure == "empty":
        (z.private / "ledger/partial/001").mkdir(parents=True)
    if failure == "repeated":
        z.fake.peers.extend([peer("x", 1, "job_creating")] * 2)
    if failure == "incomplete":
        q = z.fake.q
        monkeypatch.setattr(
            ops,
            "q",
            lambda method, args: (
                dict(total=2, jobs=[]) if method == "ListJobs" else q(method, args)
            ),
        )
    if failure == "foreign":
        z.fake.peers.append(dict(peer("x", 8, "job_running"), name="laland-v2-ic27-untracked"))
    if failure == "prior":
        ops.save(z.pilot / "receipt-001.json", dict(Result=dict(job_id="pilot")))
    if failure == "negative":
        z.fake.jobs["hardware"]["running_time_ms"] = -1
    if failure == "over":
        z.fake.jobs["hardware"]["running_time_ms"] = 1800001
    with pytest.raises(ValueError):
        snapshot(z)


def test_lost_create_response_is_never_retried(system, monkeypatch):
    z = system
    from types import SimpleNamespace

    op = dict(
        protocol=p.VERSION,
        kind=p.PROFILE,
        slot="candidate-packed",
        minutes=45,
        permit=d("permit"),
        prior=None,
        run="t23-latent-s45",
        approval=d("approval"),
    )
    pin = d(op)
    ctx = SimpleNamespace(
        private=z.private,
        release=z.release,
        template=z.template,
        auth=dict(release=z.release, commit=z.commit),
        approval=op["approval"],
        src=z.src,
        bounds=[10000, 30000],
        reservation={"runs": {"candidate": op["run"]}},
    )
    task = SimpleNamespace(
        op=op,
        work=z.private / "ledger" / op["run"] / "001",
        prefix=SimpleNamespace(sequence=1),
        prepare=lambda: ["synthetic"],
    )
    monkeypatch.setattr(ledger.Mission, "load", lambda *a: task)
    monkeypatch.setattr(journal, "attempt", lambda *a, **kw: None)
    z.fake.uncertain = True
    with pytest.raises(TimeoutError):
        ledger.submit(ctx, z.pilot, pin, dispatch=True)
    assert (task.work / "request.json").exists() and not (task.work / "receipt.json").exists()
    with pytest.raises(ValueError):
        ledger.submit(ctx, z.pilot, pin, dispatch=True)
    with pytest.raises(ValueError):
        snapshot(z)
    assert len(z.fake.posts) == 1


def test_cumulative_clock_never_debits_observer_twice():
    bill = {"running_time_ms": 3600000}
    assert journal.trainer_bill(40, dict(trainer_gpu_hours=45.0), bill) == 45.0
    for invalid in (40, 35, 48.1, float("nan")):
        with pytest.raises(ValueError):
            journal.trainer_bill(40, dict(trainer_gpu_hours=invalid), bill)


def test_omitted_restarting_job_stays_reserved_until_terminal(system):
    z = system
    external = dict(peer("restart", 32, "job_restarting"), project_id=ops.PROJECT)
    z.fake.jobs["restart"] = external
    path = z.private / "observed-commitments.json"
    ops.save(path, {"restart": 32})
    assert snapshot(z)["committed"] == 32
    assert ops.read(path) == {"restart": 32}
    z.fake.jobs["restart"]["status"] = "job_succeeded"
    assert (
        account.snapshot(z.private, z.template, z.pilot, z.release, persist=True)["committed"]
        == 0
    )
    assert ops.read(path) == {}


def test_slice_is_not_a_full_node(system):
    from copy import deepcopy

    fake = deepcopy(system.fake.jobs["hardware"])
    fake["framework_config"][0]["instance_spec_price_info"]["gpu_info"]["gpu_type"] = "H100 MIG"
    with pytest.raises(ValueError):
        account.full_node(fake)
