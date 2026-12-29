"""Construct commands exclusively from authorized descriptors and verified local history."""

from dataclasses import dataclass

import torch

from campaign import matrix
from confirmation_ops.mission import command, confined
from confirmation_training import gates
from data import check, sha
from long_dev131 import contract as dev131
from long_training import contract as c
from ops import controller as ops
from training import config
from transfer_qualify import protocol as producer, scratch, verify
from transfer_training import receipts

from . import journal, protocol as p


def teacher_path(private, arm):
    pin = arm.recipe.teacher_sha256
    if pin is None:
        return None
    check(
        pin == matrix.TEACHER_DIGEST and ops.permitted_checkpoint(matrix.TEACHER),
        "unexpected teacher",
    )
    return confined(private, matrix.TEACHER, file=True)


def teacher(private, arm):
    file = teacher_path(private, arm)
    if file is None:
        return None
    receipt = ops.read(confined(file.parent, file.with_suffix(".json").name, file=True))
    check(
        sha(file) == receipt.pop("sha256") == arm.recipe.teacher_sha256
        and receipt["inventory"] == config.INVENTORY
        and receipt["long_dev"] == config.LONG_DEV
        and receipt["step"] == 128
        and receipt["recipe"]["model"] in ("legacy_b", "research"),
        "frozen teacher changed",
    )
    # The native loader will verify and materialize weights on each rank.
    state = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
    check(state["meta"] == receipt and state["model"], "wrong teacher receipt")
    return file


def scratch_ready(ctx, records):
    required = set(records)
    if records:
        required.add(scratch.LOCK)
        p.owner(confined(ctx.scratch, scratch.LOCK, file=True))
    check(
        {e.name for e in ctx.scratch.iterdir()} == required,
        "partial or repeated calibration path",
    )
    for slot, pin in records.items():
        folder = p.owner(confined(ctx.scratch, slot), folder=True)
        check({e.name for e in folder.iterdir()} == {scratch.RECORD}, "nonempty scratch slot")
        raw = producer.read_pin(journal.stored(folder, scratch.RECORD), pin)
        verify.validate(raw, ctx.grant, *slot.split("-"))


@dataclass(frozen=True)
class Mission:
    ctx: object
    pilot: object
    op: dict
    prefix: journal.Prefix
    permit: dict
    run: object

    @classmethod
    def load(cls, ctx, pilot, pin, *, ignore=None, inspecting=False):
        op = p.operation(p.pinned(ctx.private, pin), pin, ctx.approval, ctx.auth)
        prefix = journal.history(ctx, pilot, op, ignore=ignore, inspecting=inspecting)
        if op["kind"] == p.PROFILE:
            return cls(ctx, pilot, op, prefix, {}, None)
        permit = journal.training_step(ctx, op, prefix.prior)
        run = ctx.roster.run(op["run"])
        check(run.release == ctx.auth["release"] and run.recipe.seed == 45, "wrong run")
        return cls(ctx, pilot, op, prefix, permit, run)

    @property
    def work(self):
        return confined(self.ctx.private, "ledger", self.op["run"], f"{self.prefix.sequence:03d}")

    @property
    def paths(self):
        return gates.layout(self.ctx.root, self.run)

    def prepare(self):
        ctx, op = self.ctx, self.op
        p.fresh(ctx.bounds, op["minutes"])
        ticket = p.artifact(ctx.private, op["permit"])
        if op["kind"] == p.PROFILE:
            scratch_ready(ctx, self.prefix.records)
            role, mode = op["slot"].split("-")
            return command(
                [
                    "transfer_qualify",
                    "run",
                    "--root",
                    ctx.scratch,
                    "--permit",
                    ticket,
                    "--permit-sha256",
                    op["permit"],
                    "--role",
                    role,
                    "--mode",
                    mode,
                ]
            )
        check(config.releases(self.pilot) == self.run.releases, "changed input manifest")
        paths = self.paths
        paths.protect(self.pilot)
        wheel = confined(self.pilot.parent, "runtime", "wheels", ops.TOKENIZERS, file=True)
        check(sha(wheel) == ops.TOKENIZER_WHEEL, "unapproved tokenizer")
        if op["kind"] == p.OBSERVER:
            check(not paths.preflight.exists(), "prior observer output")
            dev131.checked(paths.parent16, paths.parent65, self.permit)
            return command(
                [
                    "long_dev131",
                    "run",
                    "--parent",
                    paths.parent16,
                    "--child",
                    paths.parent65,
                    "--plan",
                    ticket,
                    "--plan-sha256",
                    op["permit"],
                    "--out",
                    paths.preflight,
                    "--data",
                    self.pilot,
                ]
            )
        teacher(ctx.private, self.run)
        receipts.verify(paths, self.run, self.permit, op["permit"])
        return command(
            [
                "transfer_ops.train",
                "--private",
                ctx.private,
                "--pilot",
                self.pilot,
                "--work",
                self.work,
                "--authorization",
                ctx.approval,
                "--operation",
                c.digest(op),
            ]
        )

    def inspect(self, external, bill, manifest):
        op = self.op
        if op["kind"] == p.TRAIN:
            check(external is None, "unexpected measurement pin")
            result = receipts.inspect(self.paths, self.run, self.permit, op["permit"])
            journal.trainer_bill(self.prefix.trainer_hours, result, bill)
            return result
        check(c.is_hash(external), "independently supplied evidence required")
        if op["kind"] == p.OBSERVER:
            from long_dev131.verify import replay

            paths = self.paths
            report = replay(
                paths.parent16,
                paths.parent65,
                paths.preflight,
                expected_sha256=external,
                checkpoint_sha256=self.permit["checkpoint_sha256"],
            )
            check(
                report["plan_sha256"] == op["permit"]
                and 0 < report["evaluation_gpu_hours"] <= bill["running_time_ms"] * 8 / p.HOUR,
                "changed observer plan or accounting",
            )
            return dict(
                status="preflight_passed" if report["passed"] else "blocked",
                run_id=op["run"],
                checkpoint_sha256=self.permit["checkpoint_sha256"],
                step=10882,
                width=65536,
                receipt_sha256=external,
                until=10882,
                evaluation_gpu_hours=report["evaluation_gpu_hours"],
                review_required=True,
            )
        slot = op["slot"]
        scratch_ready(self.ctx, {**self.prefix.records, slot: external})
        rec = producer.read_pin(self.ctx.scratch / slot / scratch.RECORD, external)
        check(
            manifest["created"]
            <= rec["started_unix"]
            < rec["finished_unix"]
            < bill["exit_epoch"] + 1
            and 0 < rec["elapsed_seconds"] <= bill["running_time_ms"] / 1000,
            "calibration outside the paid interval",
        )
        return dict(
            status="calibrated",
            slot=slot,
            run_id=op["run"],
            receipt_sha256=external,
            review_required=True,
        )


def proposal(ctx, run_id, width, until, *, checkpoint=None, clearance=None, qualification=None):
    """Return only an unapproved grant candidate for a registered training arm."""
    check(
        ctx.roster is not None and ctx.auth["kind"] == p.PAIR, "reviewed production pair required"
    )
    run = ctx.roster.run(run_id)
    paths = gates.layout(ctx.root, run)
    grant, _ = receipts._pack(
        paths,
        run,
        width,
        until,
        checkpoint=checkpoint,
        clearance=clearance,
        qualification=qualification,
        policy={"mode": "stream"} if width == 65536 else None,
    )
    return dict(grant=grant, grant_sha256=c.digest(grant), review_required=True)
