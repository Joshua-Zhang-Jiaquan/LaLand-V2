"""Run one synthetic arm/path on an independently reserved H100 node."""

from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import timedelta
import os
import shutil
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from confirmation_training import runtime
from data import check, sha
from long_training import contract as c, evidence, policy
from long_training.worker import primary
from staged_training.worker import local_check
from training import execution, qualification, train
from transfer_readiness import capacity

from . import fixture, protocol as p, scratch


def recipe_for(arm, mode):
    _, recipe = capacity.recipes(arm["label"])
    check(
        mode in p.MODES
        and recipe.policy == [1, 1024, 60]
        and recipe.stream == {}
        and recipe.id == arm["run_id"]
        and recipe.teacher_sha256 == arm["teacher"],
        "wrong full-size recipe",
    )
    return recipe if mode == "packed" else replace(recipe, policy=None)


def environment(env):
    rank = int(env["LOCAL_RANK"])
    check(
        int(env["WORLD_SIZE"]) == int(env["LOCAL_WORLD_SIZE"]) == p.WORLD
        and 0 <= rank == int(env["RANK"]) < p.WORLD
        and int(env.get("GROUP_RANK", 0)) == 0
        and int(env.get("TORCHELASTIC_RESTART_COUNT", 0)) == 0
        and int(env.get("TORCHELASTIC_MAX_RESTARTS", 0)) == 0,
        "one fresh eight-rank node required",
    )
    return rank


def hardware(rank):
    check(
        torch.cuda.is_available()
        and torch.cuda.device_count() == p.WORLD
        and dist.is_nccl_available(),
        "eight CUDA devices with NCCL required",
    )
    torch.cuda.set_device(rank)
    check(torch.cuda.is_bf16_supported(), "BF16 required")
    props = torch.cuda.get_device_properties(rank)
    device = dict(
        rank=rank,
        device=props.name,
        capability=list(torch.cuda.get_device_capability(rank)),
        total_bytes=props.total_memory,
    )
    p.device(device, rank)
    torch.cuda.set_per_process_memory_fraction(0.947, rank)
    return device


class Budget:
    def __init__(self, grant, start, wall):
        self.start = start
        self.wall = wall
        self.deadline = grant.deadline(wall)

    def elapsed(self):
        return time.monotonic() - self.start

    def check(self):
        remaining = self.deadline - max(time.time(), self.wall + self.elapsed())
        check(remaining > p.MARGIN, "reservation margin reached")


def gather_devices(device):
    devices = train.gather(device)
    for rank, item in enumerate(devices):
        p.device(item, rank)
    return devices


class Trial:
    def __init__(self, grant, role, mode, rank, device, slot, budget):
        self.grant, self.role, self.mode = grant, role, mode
        self.arm = grant.arms[role]
        self.rank, self.device, self.slot, self.budget = rank, device, slot, budget
        self.recipe = recipe_for(self.arm, mode)
        self.sender = runtime.Update(capacity.SCHEDULE, rank)
        self.anchor = None
        self.meta = train.consensus(local_check(self.initialize))
        self.net = DDP(
            self.student,
            device_ids=[rank],
            bucket_cap_mb=64,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )

    def initialize(self):
        self.budget.check()
        self.data = fixture.bundle()
        schedule = policy.schedule(self.recipe, {"mode": "stream"})
        check((schedule.segment, schedule.group) == (4096, 16), "unexpected replay schedule")
        self.student = runtime.student(self.recipe, capacity.SCHEDULE, schedule, self.device)
        self.teacher = fixture.generated_teacher(self.device) if self.arm["teacher"] else None
        self.targets = fixture.SyntheticTargets(self.student.cfg, self.teacher)
        self.opt = train.optimizer(self.student, True)
        model_cfg = asdict(self.student.cfg)
        check(
            c.digest(model_cfg) == self.arm["config_sha256"]
            and model_cfg["text_vocab"] == fixture.VOCAB
            and capacity.accounting(self.student).items() <= self.arm["memory"].items(),
            "wrong architecture or optimizer payload",
        )
        return dict(
            protocol=p.RECEIPT,
            permit_sha256=self.grant.pin,
            slot=p.slot(self.role, self.mode),
            step=1,
            input_sha256=p.INPUT,
            recipe_sha256=c.digest(self.recipe.fixed()),
            arm=p.label(self.arm),
            initial_sample_sha256=scratch.stamp(self.student),
            teacher_sample_sha256=scratch.stamp(self.teacher) if self.teacher else None,
            teacher_seed=fixture.TEACHER_SEED if self.teacher else None,
        )

    def advance(self, step, trace=None):
        local_check(self.budget.check)
        for group in self.opt.param_groups:
            group["lr"] = self.recipe.lr(step, c.TOKENS[step])
        with policy.trace_factory(self.recipe) if trace is not None else nullcontext():
            row = self.sender(
                self.net,
                self.opt,
                self.data,
                (step - 1) * fixture.BATCH,
                fixture.WIDTH,
                fixture.BATCH,
                step,
                self.device,
                self.recipe,
                self.targets,
                trace,
            )
        check(
            row["input_sha256"] == fixture.addresses()[step - 1]
            and row["answer_count"] == 512
            and 0 < row["peak_board_fraction"] < evidence.LIMIT,
            "wrong input or unsafe memory",
        )
        return row

    def save(self):
        local_check(self.budget.check)
        self.sample = train.consensus(local_check(lambda: scratch.stamp(self.student, self.opt)))
        states = train.gather(scratch.random_state(self.device))
        self.anchor = primary(lambda: self.slot.save(self.student, self.opt, self.meta, states))

    def restore(self):
        def load():
            self.budget.check()
            scratch.restore(
                self.slot.slot,
                self.anchor,
                self.student,
                self.opt,
                self.recipe,
                self.meta,
                self.rank,
                self.device,
                tensor_bytes=self.arm["memory"]["checkpoint_tensor_bytes"],
            )
            check(scratch.stamp(self.student, self.opt) == self.sample, "restored sample mismatch")

        local_check(load)
        primary(self.slot.drop)

    def second(self):
        def sample():
            return qualification.sample(self.net, self.opt), evidence.gradients(self.net)

        trace = execution.Trace(self.device)
        witness = []
        probe = (
            self.student.write_kv if self.recipe.model == "research" else self.student.projection
        )
        hook = probe.register_forward_hook(lambda _m, _x, out: witness.append(out.dtype))
        try:
            observed = self.advance(2, trace)
        finally:
            hook.remove()

        def collect():
            check(witness and all(x == torch.bfloat16 for x in witness), "missing BF16 projections")
            return trace.finish(self.net, self.opt, self.teacher), sample()

        work, before = local_check(collect)
        self.restore()
        clean = self.advance(2)
        check(observed["input_sha256"] == clean["input_sha256"], "changed replay rows")
        checks = train.gather(
            local_check(lambda: evidence.compare(observed, clean, before, sample()))
        )
        report = execution.combine(train.gather(work), 2, observed, clean)
        replay = dict(
            step=2,
            checks=checks,
            execution_sha256=c.digest(report),
            input_sha256=clean["input_sha256"],
            checkpoint_sha256=self.anchor["sha256"],
        )
        from .verify import replay_gate

        local_check(lambda: replay_gate(self.arm, self.recipe, replay, report))
        return clean, report, replay, train.gather(len(witness))

    def run(self, devices):
        rows = []
        for step in range(1, fixture.STEPS + 1):
            if step == 2:
                row, work, replay, calls = self.second()
            else:
                row = self.advance(step)
            if self.rank == 0:
                rows.append(
                    dict(row, step=step, stage=0, hours=self.budget.elapsed() * p.WORLD / 3600)
                )
            if step == 1:
                self.save()
        local_check(self.budget.check)

        def finish():
            from .verify import validate

            data = dict(
                input_sha256=p.INPUT,
                checkpoint_sha256=self.anchor["sha256"],
                rows=rows,
                profile=qualification.summarize(rows, 0),
                execution=work,
                replay=replay,
            )
            record = dict(
                protocol=p.RECEIPT,
                **self.grant.common(),
                devices=devices,
                meta=self.meta,
                decision_sha256=self.grant.decision_sha256,
                observed_bf16_calls=calls,
                checkpoint_bytes=self.anchor["bytes"],
                restored_sample_sha256=self.sample,
                started_unix=self.budget.wall,
                finished_unix=time.time(),
                elapsed_seconds=self.budget.elapsed(),
                path=data,
            )
            validate(record, self.grant, self.role, self.mode)
            self.budget.check()
            self.slot.assert_slot()
            pin = scratch.publish(self.slot.slot / scratch.RECORD, record)
            return dict(
                slot=self.meta["slot"],
                receipt_sha256=pin,
                calibration_only=True,
                training_authorized=False,
            )

        return primary(finish)


def run(root, permit, pin, role, mode):
    start, wall = time.monotonic(), time.time()
    name = p.slot(role, mode)
    rank = environment(os.environ)
    grant = p.load(permit, pin, root, assemble=False)
    budget = Budget(grant, start, wall)
    budget.check()
    descriptor = hardware(rank)
    device = torch.device("cuda", rank)
    path = scratch.Scratch(root, name)
    dist.init_process_group("nccl", timeout=timedelta(seconds=p.MARGIN))
    try:
        train.consensus([name, pin, c.digest(str(root)), grant.common()])
        devices = gather_devices(descriptor)

        def initialize():
            budget.check()
            need = grant.arms[role]["memory"]["checkpoint_tensor_bytes"] + scratch.MAX_OVERHEAD
            check(shutil.disk_usage(root).free >= need, "insufficient scratch space")

            def previous(key, file):
                from .verify import validate

                # This check only prevents reusing scratch from an unrelated or
                # failed path. Offline acceptance still requires independent pins.
                check(file.stat().st_size <= p.MAX_RECORD, "overlarge earlier receipt")
                rec = p.read_pin(file, sha(file))
                validate(rec, grant, *key.split("-"))
                check(
                    rec["devices"] == devices
                    and max(rec["finished_unix"], rec["started_unix"] + rec["elapsed_seconds"])
                    <= wall,
                    "device changed or overlapping earlier reservation",
                )

            path.acquire(prior=previous)

        primary(initialize)
        result = Trial(grant, role, mode, rank, device, path, budget).run(devices)
        dist.barrier()
        return result if rank == 0 else None
    finally:
        try:
            path.close()
        finally:
            dist.destroy_process_group()
