"""Exercise one whole scheduler sequence with invented jobs, clocks and reviewer records."""

from copy import deepcopy
from dataclasses import asdict, replace
import shlex
from types import SimpleNamespace

import pytest

from confirmation_ops import mission as legacy, ledger as shared
from confirmation_schedule import plan
from confirmation_qualify import verify as smoke
from long_training import contract as c
from ops import controller as ops
from transfer_ops import account, campaign, ledger, mission, protocol as p, worker
from transfer_ops.__main__ import parser
from transfer_qualify import protocol as producer, scratch, verify
from transfer_qualify.tests.test_receipts import stub_record
from transfer_training import receipts, registration as reg
from transfer_training.tests.examples import build

d = c.digest


class Scheduler:
    def __init__(self):
        self.jobs = {}
        self.posts = []
        self.peers = []
        self.uncertain = False

    def add(self, key, request, status="job_succeeded", milliseconds=30000):
        self.jobs[key] = dict(
            request,
            job_id=key,
            gpu_count=8,
            priority_name=4,
            status=status,
            running_time_ms=milliseconds,
        )

    def q(self, method, data):
        if method == "ListJobs":
            jobs = list(self.peers) + [j for j in self.jobs.values() if j["status"] in ops.ACTIVE]
            return dict(total=len(jobs), jobs=deepcopy(jobs))
        if method == "GetJob":
            return deepcopy(self.jobs[data["job_id"]])
        assert method == "CreateJob"
        self.posts.append(ops.read(data))
        key = "generated-" + str(len(self.posts))
        self.add(key, self.posts[-1], "job_queuing", 0)
        if self.uncertain:
            raise TimeoutError
        return {"job_id": key}


def setup(base, patch, release, commit):
    private = base / "private"
    pilot = base / "pilot"
    vault = private / "locks/transfer"
    src = private / "release" / commit
    for folder in (vault, src, private / "results", pilot, base / "hl-next16"):
        folder.mkdir(parents=True, mode=0o700)
    (base / "hl-next16/hold").touch()
    (private / "dispatch.lock").touch()
    fake = Scheduler()
    patch.setattr(ops, "q", fake.q)
    patch.setattr(ops, "REPO", src)
    patch.setattr(campaign, "release", lambda pr, co, worker=False: (src, release))
    clock = SimpleNamespace(now=10005)
    clock.time = lambda: clock.now
    patch.setattr(ledger, "time", clock)
    patch.setattr(p, "time", clock)
    template = dict(
        workspace_id="simulated",
        framework="pytorch",
        name="preserved-pilot",
        task_priority="4",
        command="original-command",
        project_id=ops.PROJECT,
        max_running_time_ms="172800000",
        logic_compute_group_id=ops.GROUP,
        framework_config=[
            dict(
                instance_count=1,
                instance_spec_price_info=dict(gpu_info=dict(gpu_type="H100 80 GB")),
            )
        ],
    )
    ops.save(pilot / "request-003.json", template)
    ops.save(pilot / "receipt-003.json", dict(Result=dict(job_id="pilot")))
    fake.add("pilot", template)
    hardware = legacy.smoke_id(release)
    target = private / "ledger" / hardware / "001"
    target.mkdir(parents=True)
    expected = legacy.smoke(release)
    ops.save(target / "spec.json", expected)
    ops.save(
        target / "manifest.json",
        dict(
            name=hardware + "/001",
            phase="diagnose",
            release=release,
            operation=None,
            approval=None,
            sequence=1,
            spec=ops.digest(target / "spec.json"),
            commit=commit,
            command_sha256=d(legacy.smoke_command(private, release)),
        ),
    )
    request = shared.request(template, src, target, private, pilot, expected)
    fake.add("hardware", request)
    ops.save(target / "request.json", request)
    ops.save(target / "receipt.json", dict(job_id="hardware"))
    ops.save(target / "closed.json", account.terminal(fake.jobs["hardware"]))
    (target / "exit").write_text("0 9999\n")

    def proof(path, expected, release_sha256):
        assert expected == d("smoke") and release_sha256 == release
        return dict(verified=True, passed=True, release_sha256=release, world=8, device="H100")

    patch.setattr(smoke, "replay", proof)

    def put(row):
        path = vault / (d(row) + ".json")
        if not path.exists():
            scratch.publish(path, row)
        return d(row)

    def cli(approval, op, extra=(), action="operation"):
        argv = [
            "--private",
            str(private),
            "--pilot",
            str(pilot),
            action,
            "--authorization",
            approval,
            "--operation",
            op,
            "--commit",
            commit,
            *extra,
        ]
        return ledger.dispatch(parser().parse_args(argv))

    return SimpleNamespace(**locals())


def calibration(z, x, patch):
    root = z.private / "transfer/calibration" / d("private")
    root.mkdir(parents=True, mode=0o700)
    registers = dict(
        commit=z.commit, release=z.release, hardware=d("smoke"), template=d(z.template)
    )
    allocation = dict(
        protocol=p.VERSION,
        **registers,
        producer_sha256=producer.sources(),
        decision_sha256=d(x.handoff),
        scratch_id=root.name,
        window=[10000, 30000],
        minutes=45,
        path_seconds=2500,
        runs={k: a["run_id"] for k, a in x.arms.items()},
    )
    permit = dict(
        protocol=producer.PERMIT,
        registration=asdict(x.prior),
        review=x.review,
        handoff=x.handoff,
        decision_sha256=d(x.handoff),
        release_sha256=z.release,
        window=dict(
            not_before=10000,
            not_after=30000,
            path_seconds=2500,
            scratch_sha256=d(str(root)),
            allocation_sha256=z.put(allocation),
        ),
        **producer.software(),
    )
    auth = dict(
        protocol=p.VERSION,
        kind=p.PROFILE,
        **registers,
        allocation=d(allocation),
        calibration_permit=z.put(permit),
    )
    a = z.put(auth)
    patch.setattr(producer, "release", lambda *args, **kw: None)
    path = p.artifact(z.private, d(permit))
    grant = producer.load(path, d(permit), root, assemble=True)
    previous = None
    inspections = {}
    records = {}
    for i, slot in enumerate(producer.SLOTS):
        role, mode = slot.split("-")
        z.clock.now = 10005 + 3000 * i
        operation = dict(
            protocol=p.VERSION,
            run=allocation["runs"][role],
            kind=p.PROFILE,
            slot=slot,
            permit=d(permit),
            minutes=45,
            approval=a,
            prior=previous,
        )
        op = z.put(operation)
        preview = z.cli(a, op)
        assert preview["dry_run"] and len(z.fake.posts) == i
        assert preview["before"]["charged_and_reserved"]["transfer"] == pytest.approx(3.25 * i)
        posted = z.cli(a, op, ["--submit"])
        request = z.fake.posts[-1]
        bootstrap = shlex.split(request["command"])
        assert bootstrap[0] == "bash" and bootstrap[1].endswith("/transfer_ops/worker.sh")
        work = z.private / "ledger" / operation["run"] / posted["attempt"]
        assert str(work) == bootstrap[2]
        args, admitted = worker.verify(work, z.private, z.pilot, bootstrap[-1])
        assert "transfer_qualify" in args and admitted == operation
        with pytest.raises(ValueError):
            worker.verify(work, z.private, z.pilot, d("changed"))
        if not i:
            with pytest.raises((FileNotFoundError, ValueError)):
                z.cli(a, op, ["--submit"])
            assert len(z.fake.posts) == 1
        holder = scratch.Scratch(root, slot)
        holder.acquire()
        try:
            row = stub_record(grant, role, mode)
            records[slot] = scratch.publish(holder.slot / scratch.RECORD, row)
        finally:
            holder.close()
        z.fake.jobs[posted["job"]].update(status="job_succeeded", running_time_ms=1462500)
        (work / "exit").write_text(f"0 {int(row['finished_unix'])+20}\n")
        (work / "exit").chmod(0o600)
        flags = [
            "--attempt",
            posted["attempt"],
            "--acknowledgement",
            posted["acknowledgement_sha256"],
            "--evidence",
            records[slot],
        ]
        if i == 0:
            with pytest.raises(ValueError):
                z.cli(a, op, flags[:-1] + [d("wrong")], "inspect")
            with pytest.raises(ValueError):
                z.cli(a, op, flags[:3] + [d("wrong")] + flags[4:], "inspect")
        inspection = z.cli(a, op, flags, "inspect")
        assert inspection["status"] == "calibrated"
        inspections[slot] = previous = inspection["inspection_sha256"]
    output = verify.offline(root, path, d(permit), records)
    assert output["verified"]

    def offline(src, root, path, pin, keys, expected):
        assert expected == output["calibration_sha256"] and src == z.src
        return verify.offline(root, path, pin, keys, expected=expected)

    patch.setattr(campaign, "replay", offline)
    return SimpleNamespace(**locals())


def production(z, x, y):
    packet = deepcopy(x.packet)
    packet["calibration"] = ops.read(y.root / scratch.OUTPUT)
    pins = replace(
        x.pins,
        calibration_release=z.release,
        calibration=d(packet["calibration"]),
        producer=producer.sources(),
        expected=z.put(packet),
    )
    lock = reg.derive(x.prior, packet, pins)
    auth = dict(
        y.auth,
        kind=p.PAIR,
        calibration_approval=y.a,
        inspections=y.inspections,
        pins=asdict(pins),
        approved=z.put(lock),
        window=[23000, 323000],
    )
    approval = z.put(auth)
    z.clock.now = 23900
    context = campaign.Campaign.load(z.private, z.src, z.release, z.template, approval)
    arm = context.roster.run(y.allocation["runs"]["control"])
    proposal = mission.proposal(context, arm.name, 16384, 120)
    assert proposal["review_required"] and d(proposal["grant"]) == proposal["grant_sha256"]
    grant = proposal["grant"]
    op = dict(
        protocol=p.VERSION,
        run=arm.name,
        kind=p.TRAIN,
        slot=None,
        permit=z.put(grant),
        minutes=60,
        approval=approval,
        prior=None,
    )
    pin = z.put(op)
    return SimpleNamespace(**locals())


def test_one_release_four_separate_bills_and_first_training_dry_run(tmp_path, monkeypatch):
    try:
        x = build(monkeypatch)
        z = setup(
            tmp_path,
            monkeypatch,
            x.packet["release"]["release_sha256"],
            x.packet["release"]["commit"],
        )
        y = calibration(z, x, monkeypatch)
        t = production(z, x, y)
        monkeypatch.setattr(mission.config, "releases", lambda root: t.arm.releases)
        wheels = tmp_path / "runtime/wheels"
        wheels.mkdir(parents=True)
        (wheels / ops.TOKENIZERS).write_text("dry")
        monkeypatch.setattr(ops, "TOKENIZER_WHEEL", ops.digest(wheels / ops.TOKENIZERS))
        dry = z.cli(t.approval, t.pin)
        assert dry["dry_run"] and dry["attempt"] == "003" and len(z.fake.posts) == 4
        assert dry["before"]["charged_and_reserved"]["transfer"] == pytest.approx(13.0)
        assert dry["reserved_h100_hours"] == 8
        with pytest.raises(ValueError):
            t.context.confirm(y.records, 1)
        proof = deepcopy(t.auth)
        proof["inspections"]["candidate-packed"] = d("wrong")
        with pytest.raises(ValueError):
            z.cli(z.put(proof), z.put(dict(t.op, approval=d(proof))))
        entered = z.cli(t.approval, t.pin, ["--submit"])
        work = z.private / "ledger" / t.arm.name / entered["attempt"]
        argv = shlex.split(z.fake.posts[-1]["command"])
        cmd, op = worker.verify(work, z.private, z.pilot, argv[-1])
        assert "transfer_ops.train" in cmd and op == t.op and len(z.fake.posts) == 5
        assert (
            account.snapshot(z.private, z.template, z.pilot, z.release)["charged_and_reserved"][
                "transfer"
            ]
            == 21.0
        )
        # Start a mock peer while the first arm is queued. Its frozen teacher
        # is covered separately without using a real checkpoint.
        other = y.allocation["runs"]["candidate"]
        other_grant = mission.proposal(t.context, other, 16384, 120)["grant"]
        other_pin = z.put(dict(t.op, run=other, permit=z.put(other_grant)))
        monkeypatch.setattr(mission, "teacher", lambda *args: None)
        peer = z.cli(t.approval, other_pin, ["--submit"])
        other_work = z.private / "ledger" / other / peer["attempt"]
        z.fake.jobs[peer["job"]].update(status="job_succeeded", running_time_ms=1000000)
        (other_work / "exit").write_text("0 24300\n")
        (other_work / "exit").chmod(0o600)
        z.fake.jobs[entered["job"]].update(status="job_succeeded", running_time_ms=1000000)
        (work / "exit").write_text("0 24300\n")
        (work / "exit").chmod(0o600)
        outcome = dict(
            status="paused",
            step=1,
            width=16384,
            run_id=t.arm.name,
            until=120,
            trainer_gpu_hours=0.2,
            receipt_sha256=None,
            checkpoint_sha256=d("recovery"),
            review_required=True,
        )
        with pytest.raises(ValueError, match="unsettled transfer charge"):
            account.snapshot(z.private, z.template, z.pilot, z.release)
        monkeypatch.setattr(
            receipts, "inspect", lambda paths, arm, *args: dict(outcome, run_id=arm.name)
        )
        summary = z.cli(
            t.approval,
            t.pin,
            [
                "--attempt",
                entered["attempt"],
                "--acknowledgement",
                entered["acknowledgement_sha256"],
            ],
            "inspect",
        )
        assert summary["status"] == "paused"
        with pytest.raises(ValueError, match="unsettled transfer charge"):
            account.snapshot(z.private, z.template, z.pilot, z.release)
        other_summary = z.cli(
            t.approval,
            other_pin,
            ["--attempt", peer["attempt"], "--acknowledgement", peer["acknowledgement_sha256"]],
            "inspect",
        )
        assert other_summary["run_id"] == other
        assert account.snapshot(z.private, z.template, z.pilot, z.release)[
            "charged_and_reserved"
        ]["transfer"] == pytest.approx(13 + 2 * 8 / 3.6)
        # A successful scheduler inspection alone cannot manufacture a missing native cursor.
        next_op = dict(
            t.op,
            prior=summary["inspection_sha256"],
            permit=z.put(dict(t.grant, start=2, checkpoint_sha256=d("recovery"))),
        )
        with pytest.raises(ValueError):
            z.cli(t.approval, z.put(next_op))
        assert len(z.fake.posts) == 6
        z.fake.jobs["generated-1"]["running_time_ms"] -= 1
        with pytest.raises(ValueError):
            account.snapshot(z.private, z.template, z.pilot, z.release)
    finally:
        plan.order_id.cache_clear()
