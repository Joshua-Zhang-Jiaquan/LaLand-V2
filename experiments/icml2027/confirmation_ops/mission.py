"""Validate an externally reviewed interval and construct only registered commands."""

from dataclasses import dataclass
from pathlib import Path

from confirmation_training import registration, admission, gates, receipts
from data import check, sha
from long_dev131 import contract as observer, verify as replay131
from long_training import contract as c
from ops import controller as ops

from . import policy, provenance


def confined(base, *relative, file=False):
    path = base.joinpath(*relative)
    check(
        base.is_absolute()
        and base == base.resolve()
        and path.resolve() == path
        and path.is_relative_to(base)
        and (not file or path.is_file()),
        "untracked or indirect path",
    )
    return path


def record(folder, pin):
    check(c.is_hash(pin), "artifact must have an independent SHA-256")
    f = confined(folder, pin + ".json", file=True)
    return f, c.checked_plan(f, pin)


def hardware(private, release, receipt):
    from confirmation_qualify.verify import replay

    work = confined(private, "ledger", smoke_id(release), "001")
    from .ledger import complete

    complete(work)
    check(
        ops.read(work / "spec.json") == smoke(release)
        and ops.read(work / "manifest.json")["release"] == release,
        "wrong hardware worker",
    )
    path = confined(private, "results", smoke_id(release))
    proof = replay(path, expected=receipt, release_sha256=release)
    check(
        proof["verified"] is True
        and proof["passed"] is True
        and proof["world"] == 8
        and "H100" in proof["device"]
        and proof["release_sha256"] == release,
        "hardware qualification failed",
    )
    return proof


def smoke_id(release):
    check(c.is_hash(release), "missing runtime digest")
    return "qualify-pairs-" + release[:12]


def smoke(release):
    return dict(
        kind="paired-smoke", id=smoke_id(release), phase="diagnose", minutes=30, release=release
    )


def command(args):
    return [
        "torchrun",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=8",
        "--max-restarts=0",
        "--module",
        *map(str, args),
    ]


def smoke_command(private, release):
    out = confined(private, "results", smoke_id(release))
    check(not out.exists(), "qualification output already exists")
    return command(["confirmation_qualify", "run", "--out", out, "--release-sha256", release])


@dataclass(frozen=True)
class Mission:
    private: Path
    approval: dict
    operation: dict
    permit: dict
    run: registration.Run

    @classmethod
    def load(cls, private, authorization, operation, commit, release):
        """Rebuild the case-free registration on both sides of the scheduler boundary."""
        vault = confined(private, "locks", "phase-d")
        _, a = record(vault, authorization)
        policy.designation(a, authorization)
        _, op = record(vault, operation)
        policy.operation(op, operation, authorization)
        check(commit == a["commit"] and release == a["release"], "wrong operational release")
        _, packet = record(vault, a["registration"])
        _, lock = record(vault, a["approved"])
        check(
            lock["commit"] == commit
            and lock["release_sha256"] == release
            and lock["trainer"] == "confirmation_training",
            "wrong trainer",
        )
        hardware(private, release, a["hardware"])
        reg = registration.Registration(
            packet, lock, a["registered"], a["registration"], a["approved"]
        ).verify()
        provenance.bound(private, a, reg)
        arm = reg.run(op["run"])
        check(
            arm.release == release and arm.recipe.seed == policy.job(op)["config"]["seed"],
            "wrong seed or binding",
        )
        _, grant = record(vault, op["permit"])
        return cls(private, a, op, grant, arm)

    @property
    def root(self):
        return confined(self.private, "pairs", self.operation["approval"])

    @property
    def paths(self):
        return gates.layout(self.root, self.run)

    @property
    def spec(self):
        return policy.job(self.operation)

    def artifact(self, key):
        check(c.is_hash(key), "missing artifact")
        return confined(self.private, "locks", "phase-d", key + ".json", file=True)

    def training_args(self, pilot):
        a, op = self.approval, self.operation
        args = [
            "confirmation_ops.metered",
            "run",
            "--packet",
            self.artifact(a["registration"]),
            "--registered",
            a["registered"],
            "--expected",
            a["registration"],
            "--lock",
            self.artifact(a["approved"]),
            "--approved",
            a["approved"],
            "--results",
            self.root,
            "--run-id",
            op["run"],
            "--grant",
            self.artifact(op["permit"]),
            "--grant-sha256",
            op["permit"],
            "--data",
            pilot,
        ]
        spec = self.run.spec
        teacher = self.run.recipe.teacher_sha256
        if teacher:
            name = spec["teacher"]
            check(ops.permitted_checkpoint(name), "unrecognized teacher")
            payload = confined(self.private, name, file=True)
            check(sha(payload) == teacher, "teacher changed")
            args.extend(["--teacher", payload])
        else:
            check(not spec.get("teacher"), "unexpected teacher")
        return command(args)

    def prepare(self, pilot, prior):
        """Recompute the full grant before dispatch. No input is supplied by command text."""
        if self.operation["kind"] == policy.TRAIN:
            check(self.permit["run_id"] == self.run.name, "wrong grant")
            policy.transition(self.permit, prior)
            admission.verify(self.paths, self.run, self.permit, self.operation["permit"])
            return self.training_args(pilot)
        policy.observer(self.run.name, prior, self.permit)
        p = self.paths
        check(not p.preflight.exists(), "preflight output already exists")
        observer.checked(p.parent16, p.parent65, self.permit)
        return command(
            [
                "long_dev131",
                "run",
                "--parent",
                p.parent16,
                "--child",
                p.parent65,
                "--plan",
                self.artifact(self.operation["permit"]),
                "--plan-sha256",
                self.operation["permit"],
                "--out",
                p.preflight,
                "--data",
                pilot,
            ]
        )

    def inspect(self, *, observer_pin=None):
        if self.operation["kind"] == policy.TRAIN:
            check(observer_pin is None, "unexpected preflight receipt")
            return receipts.inspect(self.paths, self.run, self.permit, self.operation["permit"])
        check(c.is_hash(observer_pin), "131K replay needs independent receipt")
        p = self.paths
        checkpoint = self.permit["checkpoint_sha256"]
        outcome = replay131.replay(
            p.parent16,
            p.parent65,
            p.preflight,
            expected_sha256=observer_pin,
            checkpoint_sha256=checkpoint,
        )
        check(outcome["plan_sha256"] == self.operation["permit"], "changed preflight")
        return dict(
            status="preflight_passed" if outcome["passed"] else "blocked",
            run_id=self.run.name,
            checkpoint_sha256=checkpoint,
            step=10882,
            width=65536,
            receipt_sha256=observer_pin,
            until=10882,
            evaluation_gpu_hours=outcome["evaluation_gpu_hours"],
            review_required=True,
        )
