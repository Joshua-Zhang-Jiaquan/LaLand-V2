"""One 65,536-position continuation. No scheduling, fallback or model selection."""

from contextlib import nullcontext
from datetime import timedelta
import fcntl
import hashlib
import math
import os
import shutil
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from data import Bundle, bundle_path, check, read, save, sha
from training import config, execution, qualification, store, train
from training.targets import Targets, load_teacher
from . import contract as c, evidence as ev, policy


def primary(fn):
    """Prevent peers entering subsequent collectives after a failed receipt check."""
    packet = [None]
    error = None
    if dist.get_rank() == 0:
        try:
            packet[0] = (True, fn())
        except Exception as exc:
            error = exc
            packet[0] = (False, type(exc).__name__)
    dist.broadcast_object_list(packet, src=0)
    if error:
        raise error
    ok, result = packet[0]
    check(ok, f"rank zero check failed ({result})")
    return result


def admission(out, parent, plan, until, approval):
    """Read-only parent validation precedes any write to the child ledger."""
    check(
        type(until) is int
        and c.FIRST <= until <= c.LAST
        and (c.is_hash(approval) if until > c.PROFILE else approval is None),
        "unapproved stop step",
    )
    check(
        plan == c.parent_plan(parent, plan["parent_sha256"], plan["policy"]),
        "changed import plan",
    )
    recipe = c.plan_recipe(parent, plan)
    hours, _ = ev.parent_evidence(parent, recipe)
    marker = out / "continuation.json"
    if marker.exists():
        check(read(marker) == plan, "different plan already owns output")
    else:
        check(not any(p.name != ".trainer.lock" for p in out.iterdir()), "nonempty output")
        save(marker, plan)
    history = out / "training.jsonl"
    if not history.exists():
        check(not (out / "latest.json").exists(), "missing recovery ledger")
        tmp = out / ".parent-history.part"
        shutil.copyfile(parent / "training.jsonl", tmp)
        check(sha(tmp) == plan["files"]["training.jsonl"], "parent history changed")
        tmp.replace(history)
    latest = out / "latest.json"
    cursor = read(latest) if latest.exists() else None
    step = c.BASE if cursor is None else cursor["step"]
    check(
        c.BASE <= step <= until
        and (
            cursor is None
            or (
                c.FIRST <= step
                and cursor["file"] == f"step-{step:06d}.pt"
                and c.is_hash(cursor["sha256"])
            )
        ),
        "invalid recovery cursor",
    )
    store.reconcile(out, step)
    with history.open("rb") as f:
        h = hashlib.sha256()
        for _ in range(c.BASE):
            h.update(f.readline())
        check(
            h.hexdigest() == plan["files"]["training.jsonl"], "imported training history changed"
        )
    ev.timeline(out, step, recipe)
    if until > c.PROFILE:
        check(step >= c.PROFILE, "first complete and review 120 updates")
        ev.verify_approval(out, recipe, plan, approval)
    return hours, cursor


def decisions(step, until, state, hours, pin_hours, pause):
    """A pause can trigger a checkpoint without selecting a development winner."""
    fresh = [h for h in pin_hours if h <= hours and str(h) not in state["cost_steps"]]
    if fresh:
        state["cost_steps"].update({str(h): step for h in fresh})
        state["pins"] = sorted(set((*state["pins"], step)))
    final = step == until
    retrieve = final or step in state["pins"] or step in (c.PROFILE, c.LAST)
    score = retrieve or step % 128 == 0
    due = score or pause or step in (c.FIRST, c.REPLAY)
    return due, score, retrieve


def checkpoint(out, model, opt, state, charge, report):
    step = state["step"]
    if report is not None:
        save(out / f"dev-{step}.json", dict(report, hours=state["hours"]))
    store.publish(out / f"step-{step:06d}.pt", model, opt, state)
    store.prune(out, state)
    charge.record(step, "checkpoint")
    return read(out / "latest.json")


def record(out, charge, state, metrics, due, model, opt, report):
    step = state["step"]
    state["hours"] = charge.hours()
    charge.record(step, "update")
    row = dict(step=step, tokens=state["tokens"], stage=1, hours=state["hours"], **metrics)
    store.append(out / "training.jsonl", row)
    if step == c.PROFILE:
        execution.finalize(
            out, qualification.profile(out, 1), state["replays"]["1"]["execution_sha256"]
        )
    if due or step % 8 == 0:
        print(row, flush=True)
    if due:
        return checkpoint(out, model, opt, state, charge, report)


def receipt(out, recipe, plan):
    summary = ev.summarize(out, recipe, plan)
    path = out / "qualification-65536.json"
    if path.exists():
        check(read(path) == summary, "review receipt changed")
    else:
        save(path, summary)
    result = sha(path)
    print("qualification_sha256", result, flush=True)
    return result


def execute(
    recipe,
    plan,
    parent,
    root,
    out,
    until,
    approval,
    teacher_path,
    device,
    charge,
    previous,
    cursor,
):
    rank = dist.get_rank()
    verified = config.releases(root)
    torch.manual_seed(recipe.seed)
    with torch.device(device):
        model = policy.build(recipe, policy.schedule(recipe, plan["policy"]))
    teacher = load_teacher(teacher_path, recipe, model, device)
    extra = Targets(model.cfg, teacher, root)
    opt = train.optimizer(model, device.type == "cuda")
    net = DDP(
        model,
        device_ids=[rank] if device.type == "cuda" else None,
        bucket_cap_mb=64,
        gradient_as_bucket_view=True,
        broadcast_buffers=False,
    )
    base = train.consensus(c.lineage(recipe, model, plan, config.archive_digest(), verified))

    def load(cursor):
        step = cursor["step"]
        check(cursor["file"] == f"step-{step:06d}.pt", "cursor mismatch")
        return c.restore(
            out / cursor["file"], cursor["sha256"], model, opt, recipe, base, step, verified
        )

    if cursor:
        state = load(cursor)
    else:
        state = c.restore(
            parent / "step-008834.pt",
            plan["parent_sha256"],
            model,
            opt,
            recipe,
            c.parent_lineage(base),
            c.BASE,
            verified,
        )
        check(not state.get("blocked"), "16K gate closed")
        state.update(base)
    if state["step"] > c.PROFILE:
        check(state["qualification_sha256"] == approval, "profile review changed")
    if approval:
        state["qualification_sha256"] = approval

    def begin():
        charge.previous = max(charge.previous, previous)
        check(charge.previous + 1e-6 >= state["hours"], "missing continuation billing")
        if state["step"] >= c.REPLAY:
            ev.read_replay(out, state, 1)
        save(
            out / "run.json",
            dict(
                **base,
                requested=until,
                params=sum(t.numel() for t in model.parameters()),
                trainable=sum(t.numel() for t in model.parameters() if t.requires_grad),
                teacher_params=sum(t.numel() for t in teacher.parameters()) if teacher else 0,
            ),
        )
        store.mark(out, "running")

    primary(begin)
    if state["step"] == until:
        if until == c.PROFILE:
            primary(lambda: receipt(out, recipe, plan))
        return status(until, state)
    check(not state.get("blocked") and not state.get("pending"), "previous gate closed")

    def stopping():
        return (out / "pause").exists() or time.time() >= float(
            os.environ.get("STOP_EPOCH", "inf")
        )

    if any(train.gather(stopping())):
        return "paused before next update"
    for start, n, b, count in c.PARTS:
        if start > until or start + count <= state["step"] + 1:
            continue
        path = bundle_path(root, start)
        check(sha(path / "release.json") == verified[path.name], "changed bundle release")
        bundle = Bundle(path)
        check(
            bundle.x.shape == (count * b, n)
            and n == policy.WIDTH
            and b == 2 * dist.get_world_size(),
            "row shape",
        )
        state["data"][path.name] = verified[path.name]
        for step in range(max(start, state["step"] + 1), min(start + count, until + 1)):
            check(
                step == state["step"] + 1 and state["tokens"] + n * b == c.TOKENS[step],
                "cursor skip",
            )

            def advance(trace=None):
                for group in opt.param_groups:
                    group["lr"] = recipe.lr(step, c.TOKENS[step])
                context = policy.trace_factory(recipe) if trace is not None else nullcontext()
                with context:
                    metrics = train.update(
                        net,
                        opt,
                        bundle,
                        (step - start) * b,
                        n,
                        b,
                        step,
                        device,
                        recipe,
                        extra,
                        trace,
                    )
                check(
                    metrics["packed"] is None and metrics["peak_board_fraction"] < ev.LIMIT,
                    "long update memory envelope",
                )
                return metrics

            if step == c.REPLAY:
                trace = execution.Trace(device)
                observed = advance(trace)
                costs = trace.finish(net, opt, teacher)
                before = (qualification.sample(net, opt), ev.gradients(net))
                previous_step = train.consensus(read(out / "latest.json"))
                check(previous_step["step"] == c.FIRST, "missing replay anchor")
                load(previous_step)
                metrics = advance()
                stats = ev.compare(
                    observed, metrics, before, (qualification.sample(net, opt), ev.gradients(net))
                )
                checks = train.gather(stats)
                parts = train.gather(costs)

                def bind():
                    work = execution.combine(parts, step, observed, metrics)
                    log = out / "execution-65536.json"
                    save(log, work)
                    replay = dict(
                        step=step,
                        checks=checks,
                        execution_sha256=sha(log),
                        plan_sha256=c.digest(plan),
                    )
                    ev.verify_replay(replay, work, base["config"], 1, plan)
                    save(out / "replay-65536.json", replay)
                    charge.record(step, "replayed")
                    return replay

                state["replays"]["1"] = primary(bind)
                del trace, parts, before, costs
            else:
                metrics = advance()
            state.update(step=step, tokens=c.TOKENS[step])
            control = torch.tensor(
                [float(stopping()), charge.hours() if not rank else 0.0],
                device=device,
                dtype=torch.float64,
            )
            dist.all_reduce(control, op=dist.ReduceOp.MAX)
            pause, hours = control.tolist()
            due, score, retrieve = decisions(
                step, until, state, hours, recipe.pin_hours, bool(pause)
            )
            report = None
            if score:
                report = train.evaluate_dev(model, root, recipe, n, retrieve)
                check(math.isfinite(report["causal"]), "nonfinite development loss")
                metrics.update(dev_metric="causal", dev=report["causal"])
                if device.type == "cuda":
                    mem = qualification.memory(device)
                    check(mem["peak_board_fraction"] < ev.LIMIT, "development memory envelope")
                    metrics["board_with_dev_gib"] = mem["board_gib"]
                if report["causal"] < state["best"].get("1", [float("inf")])[0]:
                    state["best"]["1"] = [report["causal"], step]
                if step == c.LAST:

                    def boundary():
                        api = ev.verify_development(recipe, report, n)
                        check(
                            plan == c.parent_plan(parent, plan["parent_sha256"], plan["policy"]),
                            "changed parent",
                        )
                        ev.verify_approval(out, recipe, plan, approval)
                        return all(api.gate(report, x) for x in ev.references(parent, recipe))

                    passed = primary(boundary)
                    report.update(promotion=False, gate_65536=passed, requires_131072=passed)
                    if passed:
                        state["pending"] = "separate 131072 check"
                    else:
                        state["blocked"] = step
            if step in (c.FIRST, c.REPLAY, c.PROFILE):
                # Keep all transition receipts even after ordinary checkpoint pruning.
                state["pins"] = sorted(set((*state["pins"], step)))
            if due:
                saved = primary(
                    lambda: record(out, charge, state, metrics, True, model, opt, report)
                )
                if step in (c.FIRST, c.REPLAY, c.PROFILE, c.LAST):
                    state = load(saved)
                    dist.barrier()
                    if not rank:
                        charge.record(step, "restored")
            elif not rank:
                record(out, charge, state, metrics, False, model, opt, report)
            if step == c.PROFILE:
                primary(lambda: receipt(out, recipe, plan))
            if step == until:
                return status(until, state)
            if pause:
                return "paused at checkpoint"
    raise ValueError("incomplete stage")


def status(step, state):
    if step == c.LAST:
        return (
            "held at 65K development gate"
            if state.get("blocked")
            else "awaiting separate 131K review"
        )
    if step == c.PROFILE:
        return "awaiting review of 65K qualification"
    return "requested stop reached"


def run(args):
    c.schedule_guard()
    os.umask(0o077)
    rank = int(os.environ["LOCAL_RANK"])
    check(
        int(os.environ["WORLD_SIZE"])
        == int(os.environ["LOCAL_WORLD_SIZE"])
        == torch.cuda.device_count()
        == 8
        and 0 <= rank == int(os.environ["RANK"]) < 8,
        "require a single node with eight ranks",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),
        "expected H100",
    )
    torch.cuda.set_per_process_memory_fraction(0.947, rank)
    parent, root, out = args.parent.resolve(), args.data.resolve(), args.out.resolve()
    check(
        all(not out.is_relative_to(p) and not p.is_relative_to(out) for p in (parent, root)),
        "separate parent, input and output paths required",
    )
    out.mkdir(exist_ok=True, parents=True)
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    try:
        lock = None

        def acquire():
            nonlocal lock
            lock = (out / ".trainer.lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        primary(acquire)
        charge = store.Charge(out, c.WORLD) if not rank else None
        plan = train.consensus(c.checked_plan(args.plan, args.plan_sha256))
        previous, cursor = primary(
            lambda: admission(out, parent, plan, args.until, args.qualification_sha256)
        )
        recipe = c.plan_recipe(parent, plan)
        status_text = execute(
            recipe,
            plan,
            parent,
            root,
            out,
            args.until,
            args.qualification_sha256,
            args.teacher,
            torch.device("cuda", rank),
            charge,
            previous,
            cursor,
        )
        dist.barrier()
        if not rank:
            latest = out / "latest.json"
            charge.record(read(latest)["step"] if latest.exists() else c.BASE, "exit")
            store.mark(out, status_text)
    finally:
        dist.destroy_process_group()
