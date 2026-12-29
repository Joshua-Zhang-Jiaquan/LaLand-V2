"""One authorized stage operation per process group. Never dispatch subsequent work."""

from contextlib import nullcontext
from datetime import timedelta
import fcntl
import hashlib
import math
import os
import shutil
import time

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

from data import Bundle, bundle_path, check, read, save, sha
from confirmation import stages
from long_training import contract as c, evidence as ev, policy
from long_training.worker import primary, decisions, checkpoint
from training import config, execution, qualification, store, train
from training.targets import Targets, load_teacher

from . import contract as ct, evidence as proof


def local_check(fn):
    """Report rank-local validation failures to all peers before the next collective."""
    failure = None
    try:
        result = fn()
    except Exception as exc:
        failure = exc
    errors = train.gather(type(failure).__name__ if failure else None)
    if failure:
        raise failure
    check(not any(errors), "peer validation failed")
    return result


def admission(paths, plan, until, approval):
    """Verify the immutable prefix and recover only uncommitted rows in the child ledger."""
    stage, out = ct.Stage(plan["width"]), paths.out
    stage.require_stop(until, approval)
    chain = proof.rebuild(paths, plan)
    marker = out / f"plan-{stage.width}.json"
    latest = out / "latest.json"
    cursor = read(latest) if latest.exists() else None
    step = c.LAST if not cursor else cursor["step"]
    check(
        stage.first - 1 <= step <= until
        and (
            cursor is None
            or (cursor["file"] == f"step-{step:06d}.pt" and c.is_hash(cursor["sha256"]))
        ),
        "wrong stage cursor",
    )
    if step == stage.first - 1 and cursor:
        check(cursor["sha256"] == plan["checkpoint_sha256"], "changed transition cursor")
    billed = proof.charged(out, plan["origin"], step)
    if not marker.exists():
        check(approval is None and step == stage.first - 1, "missing stage ownership")
        if stage.index == 2:
            check(not any(p.name != ".trainer.lock" for p in out.iterdir()), "nonempty output")
    ct.publish_once(marker, plan)
    history = out / "training.jsonl"
    if not history.exists():
        check(not cursor and stage.index == 2, "lost ledger")
        tmp = out / ".import.part"
        shutil.copyfile(paths.parent65 / "training.jsonl", tmp)
        check(sha(tmp) == plan["origin"]["history_sha256"], "changed parent history")
        tmp.replace(history)
    with history.open("rb") as fp:
        h = hashlib.sha256()
        for _ in range(c.LAST):
            h.update(fp.readline())
        check(h.hexdigest() == plan["origin"]["history_sha256"], "65K prefix changed")
    ev.timeline(out, step, chain.recipe)
    if approval:
        check(step >= stage.profile, "profile review required first")
        proof.verify_profile(out, chain.recipe, plan, approval)
    for name, bound in (("qualification", stage.profile), ("boundary", stage.last)):
        check(
            step >= bound or not (out / f"{name}-{stage.width}.json").exists(),
            "cursor behind committed receipt",
        )
    if cursor:
        state = read(out / f"step-{step:06d}.json")
        check(
            state["sha256"] == cursor["sha256"]
            and billed["trainer_gpu_hours"] >= state["hours"]
            and ct.inheritance(state, stage) == plan["inherited_state_sha256"],
            "uncommitted or changed recovery sidecar",
        )
        if step >= stage.replay:
            proof.replay_files(out, state, plan)
    store.reconcile(out, step)
    return chain, cursor


def restored(out, charge, cursor):
    """Append only after every rank can reload. The first such event seals a prefix."""
    store.append(
        out / "cost.jsonl",
        dict(
            step=cursor["step"],
            checkpoint_sha256=cursor["sha256"],
            event="restored",
            attempt=charge.attempt,
            hours=charge.hours(),
            epoch=time.time(),
        ),
    )


def stopping(out):
    return (out / "pause").exists() or time.time() >= float(os.environ.get("STOP_EPOCH", "inf"))


class Worker:
    def __init__(self, paths, plan, root, teacher, device, until, approval, charge):
        self.paths, self.out, self.root = paths, paths.out, root
        self.s = ct.Stage(plan["width"])
        self.s.require_stop(until, approval)
        self.until, self.approval = until, approval
        self.plan, self.origin, self.charge = plan, plan["origin"], charge
        self.rank, self.device = dist.get_rank(), device

        def start():
            self.chain, cursor = admission(paths, plan, until, approval)
            charge.previous = max(charge.previous, self.origin["inherited_gpu_hours"])
            charge.record(cursor["step"] if cursor else c.LAST, "admitted")
            charge.admitted = True
            return cursor

        cursor = primary(start)

        def initialize():
            self.verified = config.releases(root)
            check(
                ct.sources() == plan["sources"]
                and config.archive_digest() == self.origin["release_sha256"],
                "changed release",
            )
            long_plan = read(paths.parent65 / "continuation.json")
            self.recipe = c.plan_recipe(paths.parent16, long_plan)
            check(
                self.s.stream(self.recipe) == plan["execution"]
                and c.digest(long_plan) == self.origin["long_plan_sha256"],
                "wrong stream or recipe",
            )
            torch.manual_seed(self.recipe.seed)
            with torch.device(device):
                self.model = policy.build(
                    self.recipe, policy.Schedule(**plan["execution"], chunk=0)
                )
            self.teacher = load_teacher(teacher, self.recipe, self.model, device)
            self.extra = Targets(self.model.cfg, self.teacher, root)
            self.opt = train.optimizer(self.model, device.type == "cuda")
            return c.lineage(
                self.recipe, self.model, long_plan, self.origin["release_sha256"], self.verified
            )

        self.base = train.consensus(local_check(initialize))
        self.base.update(
            qualification_sha256=self.origin["qualification_sha256"],
            preflight_sha256=self.origin["preflight_sha256"],
        )
        self.net = DDP(
            self.model,
            device_ids=[self.rank] if device.type == "cuda" else None,
            bucket_cap_mb=64,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )
        if cursor:
            self.state = self.load(cursor)
        else:
            parent = dict(self.base, release_sha256=self.origin["parent_release_sha256"])
            del parent["preflight_sha256"]
            self.state = local_check(
                lambda: c.restore(
                    paths.parent65 / "step-010882.pt",
                    self.origin["checkpoint_sha256"],
                    self.model,
                    self.opt,
                    self.recipe,
                    parent,
                    c.LAST,
                    self.verified,
                )
            )
            check(self.state.pop("pending") == "separate 131072 check", "wrong 65K handoff")
            self.state.update(self.base, stage_plans={}, stage_approvals={})

        def ready():
            check(charge.previous >= self.state["hours"], "lost billing")
            if cursor and cursor["step"] in self.s.pins:
                restored(self.out, charge, cursor)
            store.mark(self.out, "running")

        primary(ready)
        self.state["stage_plans"][str(self.s.index)] = c.digest(plan)
        if approval:
            self.state["stage_approvals"][str(self.s.index)] = approval

    def load(self, cursor):
        step = cursor["step"]
        plans, approvals = dict(self.plan["prior_plans"]), dict(self.plan["prior_approvals"])
        if step >= self.s.first:
            plans[str(self.s.index)] = c.digest(self.plan)
        if step > self.s.profile:
            approvals[str(self.s.index)] = self.approval
        return local_check(
            lambda: ct.restore(
                self.out,
                cursor,
                self.model,
                self.opt,
                self.recipe,
                self.base,
                self.verified,
                plans,
                approvals,
            )
        )

    def bundle(self, start, n, b, count):
        path = bundle_path(self.root, start)
        check(sha(path / "release.json") == self.verified[path.name], "bundle changed")
        data = Bundle(path)
        check(
            data.x.shape == (count * b, n)
            and n == self.s.width
            and b == 2 * dist.get_world_size(),
            "row frontier",
        )
        self.state["data"][path.name] = self.verified[path.name]
        return data

    def advance(self, step, data, begin, trace=None):
        for group in self.opt.param_groups:
            group["lr"] = self.recipe.lr(step, c.TOKENS[step])
        with policy.trace_factory(self.recipe) if trace is not None else nullcontext():
            metrics = train.update(
                self.net,
                self.opt,
                data,
                begin,
                self.s.width,
                c.ROWS,
                step,
                self.device,
                self.recipe,
                self.extra,
                trace,
            )
        check(
            metrics["packed"] is None and 0 < metrics["peak_board_fraction"] < ev.LIMIT,
            "training memory safety",
        )
        return metrics

    def replay(self, step, data, begin):
        trace = execution.Trace(self.device)
        observed = self.advance(step, data, begin, trace)

        def sample():
            return qualification.sample(self.net, self.opt), ev.gradients(self.net)

        work, before = local_check(
            lambda: (trace.finish(self.net, self.opt, self.teacher), sample())
        )
        anchor = primary(lambda: read(self.out / "latest.json"))
        check(anchor["step"] == self.s.first, "replay needs first checkpoint")
        self.load(anchor)
        metrics = self.advance(step, data, begin)
        stats = local_check(lambda: ev.compare(observed, metrics, before, sample()))
        checks, parts = train.gather(stats), train.gather(work)

        def bind():
            report = execution.combine(parts, step, observed, metrics)
            log = self.out / f"execution-{self.s.width}.json"
            save(log, report)
            replay = dict(
                step=step,
                checks=checks,
                execution_sha256=sha(log),
                plan_sha256=c.digest(self.plan),
            )
            proof.replay_check(replay, report, self.base["config"], self.plan)
            save(self.out / f"replay-{self.s.width}.json", replay)
            self.charge.record(step, "replayed")
            return replay

        self.state["replays"][str(self.s.index)] = primary(bind)
        return metrics

    def development(self, step, metrics, retrieve):
        stage = self.s
        report = train.evaluate_dev(self.model, self.root, self.recipe, stage.width, retrieve)
        check(math.isfinite(report["causal"]), "nonfinite development")
        metrics.update(dev_metric="causal", dev=report["causal"])
        if step == stage.last:

            def passed(row, width):
                return stages._gate(row, width, self.chain.reports)["passed"]

            ok = primary(lambda: passed(report, stage.width))
            if ok and stage.index == 3:
                extra = train.evaluate_dev(self.model, self.root, self.recipe, 131072, True)

                def second():
                    result = passed(extra, 131072)
                    save(self.out / f"gate-131072-{step}.json", extra)
                    return result

                ok = primary(second)
            report["promotion"] = ok
            if not ok:
                self.state["blocked"] = step
        if self.device.type == "cuda":
            mem = qualification.memory(self.device)
            check(0 < mem["peak_board_fraction"] < ev.LIMIT, "development memory safety")
            metrics["board_with_dev_gib"] = mem["board_gib"]
        key = str(stage.index)
        if report["causal"] < self.state["best"].get(key, [float("inf")])[0]:
            self.state["best"][key] = [report["causal"], step]
        return report

    def record(self, step, metrics, report, due):
        state = self.state
        state["hours"] = self.charge.hours()
        self.charge.record(step, "update")
        row = dict(
            step=step, stage=self.s.index, tokens=state["tokens"], hours=state["hours"], **metrics
        )
        store.append(self.out / "training.jsonl", row)
        if step == self.s.profile:
            execution.finalize(
                self.out,
                qualification.profile(self.out, self.s.index),
                state["replays"][str(self.s.index)]["execution_sha256"],
            )
        if due or step % 8 == 0:
            print(row, flush=True)
        if due:
            return checkpoint(self.out, self.model, self.opt, state, self.charge, report)

    def update(self, step, data, begin):
        state = self.state
        check(
            step == state["step"] + 1
            and state["tokens"] + self.s.width * c.ROWS == c.TOKENS[step] <= 10**10,
            "skipped or excessive exposure",
        )
        action = self.replay if step == self.s.replay else self.advance
        metrics = action(step, data, begin)
        state.update(step=step, tokens=c.TOKENS[step])
        control = torch.tensor(
            [float(stopping(self.out)), self.charge.hours() if not self.rank else 0.0],
            device=self.device,
            dtype=torch.float64,
        )
        dist.all_reduce(control, op=dist.ReduceOp.MAX)
        pause, hours = control.tolist()
        due, score, retrieve = decisions(
            step, self.until, state, hours, self.recipe.pin_hours, bool(pause)
        )
        report = self.development(step, metrics, retrieve) if score else None
        if step in self.s.pins:
            state["pins"] = sorted(set((*state["pins"], step)))
            due = True
        # Propagate any rank-zero disk failure before peers enter the next update.
        saved = primary(lambda: self.record(step, metrics, report, due))
        if step in self.s.pins:
            self.state = self.load(saved)
            primary(lambda: restored(self.out, self.charge, saved))
        return bool(pause) or (due and any(train.gather(stopping(self.out))))

    def finish(self):
        if self.until == self.s.profile:
            value = proof.profile(self.out, self.recipe, self.plan)
            name, status = "qualification", "awaiting profile review"
        else:
            value = self.chain.boundary(self.s, self.approval)
            name = "boundary"
            status = (
                "held at development gate"
                if not value["passed"]
                else (
                    "10B complete, awaiting review"
                    if value["complete"]
                    else "awaiting next stage clearance"
                )
            )
        digest = ct.publish_once(self.out / f"{name}-{self.s.width}.json", value)
        print(name + "_sha256", digest, flush=True)
        return status

    def execute(self):
        if self.state["step"] == self.until:
            return primary(self.finish)
        check(
            not self.state.get("blocked") and not self.state.get("pending"), "prior gate failed"
        )
        if any(train.gather(stopping(self.out))):
            return "paused before next update"
        for start, n, b, count in self.s.parts():
            if start > self.until or start + count <= self.state["step"] + 1:
                continue
            data = local_check(lambda: self.bundle(start, n, b, count))
            for step in range(
                max(start, self.state["step"] + 1), min(start + count, self.until + 1)
            ):
                pause = self.update(step, data, (step - start) * b)
                if step == self.until:
                    return primary(self.finish)
                if pause:
                    return "paused at checkpoint"
        raise ValueError("incomplete authorized stage")


def run(args, paths, plan):
    rank = int(os.environ["LOCAL_RANK"])
    check(
        int(os.environ["WORLD_SIZE"])
        == int(os.environ["LOCAL_WORLD_SIZE"])
        == torch.cuda.device_count()
        == c.WORLD
        and 0 <= rank == int(os.environ["RANK"]) < c.WORLD,
        "single eight-GPU node required",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),
        "H100 BF16 required",
    )
    torch.cuda.set_per_process_memory_fraction(0.947, rank)
    root = args.data.resolve()
    paths.protect(root)
    out = paths.out
    out.mkdir(parents=True, exist_ok=True)
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    try:
        lock = None

        def acquire():
            nonlocal lock
            lock = (out / ".trainer.lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        primary(acquire)
        plan = train.consensus(plan)
        charge = local_check(lambda: store.Charge(out, c.WORLD) if not rank else None)
        event = "failed"
        try:
            w = Worker(
                paths,
                plan,
                root,
                args.teacher,
                torch.device("cuda", rank),
                args.until,
                args.qualification_sha256,
                charge,
            )
            status = w.execute()
            dist.barrier()
            primary(lambda: store.mark(out, status))
            event = "exit"
        finally:
            if not rank and getattr(charge, "admitted", False):
                latest = out / "latest.json"
                charge.record(read(latest)["step"] if latest.exists() else c.LAST, event)
    finally:
        dist.destroy_process_group()
