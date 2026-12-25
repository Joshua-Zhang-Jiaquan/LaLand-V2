"""H/L trainer. All stop steps are cumulative. No training runs on import."""

import argparse
from contextlib import nullcontext
import json
import math
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist

from .hl_checkpoint import (
    exclusive,
    gather,
    loadfile,
    publish,
    publish_pair,
    rank,
    together,
    verify,
    world,
)
from .hl_config import (
    SEGMENT,
    SIZES,
    VARIANTS,
    batch_windows,
    digest,
    identity,
    ownership,
    recipe,
    seed,
)
from .hl_data import (
    DOMAINS,
    Corpus,
    check_validation,
    fixture,
    pack,
    require_scheduled_sources,
    validation_windows,
)
from .hl_model import Low, Pair
from .hl_objective import (
    Objective,
    calibration,
    collate,
    counts,
    group_batch,
    group_parameters,
    rates,
    targets,
)
from .hl_parallel import buckets, full_state, initialize, layout, synchronize_count, wrap
from .hl_recovery import check_rank, check_shards, consumed, local_shapes
from .hl_segments import align, segment_gradients
from .release import agree


def options(p):
    p.add_argument("--size", choices=SIZES, required=True)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--history", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--stride", type=int, choices=[4, 8, 16], default=8)
    p.add_argument("--rounds", type=int, choices=[1, 2, 4], default=2)
    p.add_argument("--context", type=int)
    p.add_argument("--larger-low", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--micro", type=int, default=1)
    p.add_argument("--ce-chunk", type=int, choices=(64, 512, 1024, 2048, 4096, 8192), default=64)
    p.add_argument("--scan-group", type=int, choices=(1, 4, 8, 16), default=1)
    p.add_argument("--scan-tile", type=int, choices=(32, 48), default=32)
    p.add_argument("--defer-sync", action="store_true")
    p.add_argument("--activation-gib", type=int, choices=(0, 24, 32, 38, 40, 44, 46), default=0)
    p.add_argument("--ce-live-gib", type=int, choices=(0, 54, 57, 59), default=0)
    p.add_argument("--min-power", type=int, choices=(0, 7, 8), default=0)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--foundation", type=Path)
    p.add_argument("--extension", type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--probe", type=Path)
    p.add_argument("--profile", type=Path)
    p.add_argument("--horizon", type=int, default=3815)
    p.add_argument("--steps", type=int, default=3815)
    p.add_argument("--save-every", type=int)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--no-velocity", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def configuration(a):
    c = recipe(a.size, stride=a.stride, rounds=a.rounds, capacity=8192 // a.stride)
    if a.context:
        if a.context not in (4096, 16384, 65536, 131072, 262144, 524288, 1048576):
            raise ValueError("Unsupported context")
        c.update(context=a.context, capacity=max(c["capacity"], a.context // (16 * a.stride)))
    c["windows"] = batch_windows(c["context"])
    if getattr(a, "ce_chunk", 64) != 64:
        c["ce_chunk"] = a.ce_chunk
    if getattr(a, "defer_sync", False):
        if a.size != "pilot" or c["context"] != 4096 or a.variant not in ("low", "iterative"):
            raise ValueError("Deferred DDP sync is for 4096 pilot stages only")
        c.update(scan_group=a.scan_group, scan_tile=a.scan_tile, defer_sync=True)
    if getattr(a, "activation_gib", 0) or getattr(a, "min_power", 0):
        if not c.get("defer_sync") or c["scan_tile"] != 32 or a.larger_low:
            raise ValueError("Activation retention requires the standard pilot with tile 32")
        c.update(activation_gib=a.activation_gib, min_power=a.min_power)
    if getattr(a, "ce_live_gib", 0):
        if not c.get("activation_gib") or c.get("ce_chunk") != 4096:
            raise ValueError("CE retention requires the 4096-row pilot execution path")
        c["ce_live_gib"] = a.ce_live_gib
    if a.larger_low:
        if a.variant != "low":
            raise ValueError("Larger causal control only")
        c["low"][1] += max(2, c["low"][1] // 2)
    if a.no_velocity and a.variant != "diffusion":
        raise ValueError("Velocity loss applies to diffusion only")
    if a.variant == "low" and a.history:
        raise ValueError("L-only bypasses H")
    if not (1 <= a.steps <= a.horizon) or (a.save_every is not None and a.save_every < 1):
        raise ValueError("Invalid horizon or cadence")
    if a.fixture and (a.size != "tiny" or a.data):
        raise ValueError("Fixture requires tiny and no other data")
    return c


def prepare(a, phase):
    device, target = initialize(a.size == "tiny")
    if device.type == "cuda" and a.size == "pilot":
        # Budget for CUDA context and NCCL outside the allocator on each H100.
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 71.25 * 2**30 / total), device)
    c = together(lambda: configuration(a))
    shape = together(lambda: layout(c, a.micro))
    cadence = a.save_every if a.save_every is not None else (500 if a.size == "full" else 250)
    source = together(identity)
    agree(
        config=digest(c),
        save_every=cadence,
        phase=phase,
        out=str(a.out),
        resume=str(a.resume),
        until=a.steps,
        probe=str(a.probe),
        profile=str(a.profile),
        fixture=a.fixture,
        seed=a.seed,
        variant=a.variant,
        layout=digest(shape),
        target=digest(target),
        source=source,
    )
    if phase in ("probe", "profile") and (a.size == "tiny" or a.fixture):
        raise ValueError("Use a fresh GPU experiment output")
    if a.fixture:
        if a.out is None:
            raise ValueError("Need an output root")
        path = a.out / "fixture"

        def build():
            if not path.exists():
                pack(fixture(a.out / "raw"), path, c["context"], a.seed)

        together(build, True)
    else:
        path = a.data
    # Keep all filesystem-dependent work between the same two collectives.
    # A failed mount or incompatible local store must veto launch on every rank.
    corpus, run = together(
        lambda: local_run(a, phase, c, device, target, shape, cadence, path, source)
    )
    agree(run=digest(run))
    return c, device, corpus, run


def compatible_fork(old, run):
    # Only the L -> iterative fork can rebatch on the same eight DDP workers.
    # Exact resume and release proof matching still include every layout field.
    if old["layout"] == run["layout"]:
        return True
    if run["variant"] != "iterative" or old["variant"] != "low":
        return False
    for r in (old, run):
        c, x = r["config"], r["layout"]
        if (c["size"], c["windows"], c["context"], r["world"]) != ("pilot", 128, 4096, 8):
            return False
        if x["micro"] not in (4, 8, 16) or x != dict(
            world=8, local=8, sharded=False, micro=x["micro"], accumulation=16 // x["micro"]
        ):
            return False
    return True


def local_run(a, phase, c, device, target, shape, cadence, path, source):
    """Rank-local checks only. Never issue a collective from here."""
    if path is None:
        raise ValueError("Need a released H/L corpus")
    corpus = Corpus(path)
    if (
        corpus.width != c["context"]
        or corpus.report["splits"]["train"]["batch_windows"] != c["windows"]
        or corpus.report["vocab"] != c["vocab"]
        or corpus.report["fixture"] != (a.size == "tiny")
    ):
        raise ValueError("Wrong token store or context")
    hist = a.variant in ("iterative", "diffusion") if a.history is None else a.history
    c["text_vocab"] = corpus.text_vocab
    run = dict(
        config=c,
        variant=a.variant,
        history=hist,
        seed=a.seed,
        data=corpus.digest,
        tokenizer=digest(corpus.manifest.get("tokenizer")),
        origin=0,
        target=target,
        source=source,
        precision="fp32" if device.type == "cpu" else "bf16-fp32-scan",
        dtype="<u4",
        horizon=a.horizon,
        velocity=a.variant == "diffusion" and not a.no_velocity,
        world=world(),
        layout=shape,
        phase=phase,
        save_every=cadence,
        track="base",
        foundation=None,
        branch=0,
    )
    if a.foundation:
        base = verify(a.foundation, training=True)
        old = base["run"]
        if (
            old["variant"] != "low"
            or old["phase"] != "train"
            or (not a.parent and not compatible_fork(old, run))
            or any(
                old[k] != run[k]
                for k in (
                    ("tokenizer", "target", "seed", "horizon")
                    if a.parent
                    else ("data", "target", "seed", "horizon")
                )
            )
            or old["config"]["low"] != c["low"]
            or old["config"]["split"] != c["split"]
        ):
            raise ValueError("Incompatible L foundation")
        run.update(foundation=base["files"]["L.pt"], branch=base["step"])
    if run["velocity"] and not a.foundation and not a.fixture:
        raise ValueError("Diffusion requires a frozen L foundation")
    if a.variant != "low" and a.size != "tiny" and not a.foundation:
        raise ValueError("Branch H from the shared L foundation")
    if c["context"] > 4096:
        from .hl_context import extension

        run["extension"] = extension(a, corpus, run)
        run["origin"] = run["extension"]["origin"]
    elif a.extension or a.parent:
        raise ValueError("Context extension requires a new length")
    return corpus, run


def state_rng(device):
    return dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def restore_rng(s, device):
    torch.set_rng_state(s["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(s["cuda"], device)


def restore_optimizer(opt, stored, fork):
    if not fork:
        opt.load_state_dict(stored)
        return
    # Preserve the L moments exactly. H and interface parameters have no prior state.
    fresh = opt.state_dict()
    for source in stored["param_groups"]:
        if source["owner"] != "L":
            continue
        target = next(
            g
            for g in fresh["param_groups"]
            if g["owner"] == "L" and g["weight_decay"] == source["weight_decay"]
        )
        for src, dest in zip(source["params"], target["params"], strict=True):
            if src in stored["state"]:
                fresh["state"][dest] = stored["state"][src]
    opt.load_state_dict(fresh)


def continuation(checkpoint, run, corpus, *, resume, parent=False):
    """Load the local rank metadata with memory mapping, without creating an optimizer."""
    prior = verify(checkpoint, run if resume else None, training=True)
    saved = loadfile(checkpoint / f"rank-{rank()}.pt")
    step = prior["step"]
    if type(step) is not int or not prior["run"]["origin"] < step <= run["horizon"]:
        raise ValueError("Wrong checkpoint step")
    if parent and digest(prior) != run["extension"]["parent"]:
        raise ValueError("Parent checkpoint changed")
    if not resume and not parent and prior["files"]["L.pt"] != run["foundation"]:
        raise ValueError("Foundation checkpoint changed")
    cursor = (step - prior["run"]["origin"]) * prior["run"]["config"]["windows"]
    if (
        not isinstance(saved, dict)
        or type(saved.get("cursor")) is not int
        or saved["cursor"] != cursor
        or saved.get("scheduler") != [step, run["horizon"]]
        or any(type(x) is not int for x in saved["scheduler"])
    ):
        raise ValueError("Sampler or scheduler mismatch")
    tokens = consumed(run, corpus, step, parent)
    saved["_expected_numels"] = check_rank(saved, prior, tokens)
    return prior, saved


def instance(a, c, device, corpus, run, resume_state):
    torch.manual_seed(seed("weights", a.seed))
    pair = Pair(c, a.variant, run["history"])
    owners = ownership(pair)
    checkpoint = a.resume or a.parent or a.foundation
    start = cursor = spent = 0
    saved = None
    if checkpoint:
        prior, saved = resume_state
        pair.low.load_state_dict(loadfile(checkpoint / "L.pt"))
        if a.resume or a.parent:
            pair.high.load_state_dict(loadfile(checkpoint / "H.pt"))
        start = prior["step"]
        cursor, spent = saved["cursor"], saved["tokens"]
        if a.parent and not a.resume:
            cursor = 0
    sharded = run["layout"]["sharded"]
    groups = group_parameters(pair)
    model = wrap(Objective(pair), device, sharded)
    if saved:

        def check_views():
            previous = groups if a.resume or a.parent else [g for g in groups if g["owner"] == "L"]
            if local_shapes(previous) != saved["param_shapes"]:
                raise ValueError("Optimizer checkpoint does not match live parameter shards")

        together(check_views)
    optimizer = torch.optim.AdamW(
        groups, lr=0.0, betas=(0.9, 0.999), eps=1e-8, fused=device.type == "cuda"
    )
    if saved:
        restore_optimizer(optimizer, saved["optimizer"], not (a.resume or a.parent))
    teacher = pca = None
    if run["velocity"]:
        low = Low(c)
        if a.foundation:
            low.load_state_dict(loadfile(a.foundation / "L.pt"))
        else:
            low.load_state_dict(
                loadfile(a.out / "fixture-teacher.pt") if a.resume else pair.low.state_dict()
            )
        if not a.foundation and not a.resume:
            together(lambda: torch.save(low.state_dict(), a.out / "fixture-teacher.pt"), True)
        teacher = wrap(low.requires_grad_(False).eval(), device, sharded, True)
        if a.resume or a.parent:
            pca = loadfile(checkpoint / "pca.pt")
        else:
            pca = calibration(teacher, corpus, c, device, 256 if a.fixture else 32768)
            pca["teacher"] = run["foundation"]
        if pca["teacher"] != run["foundation"] or (not a.parent and pca["data"] != corpus.digest):
            raise ValueError("Wrong teacher calibration")
        pca = {k: v.to(device) if torch.is_tensor(v) else v for k, v in pca.items()}
        if world() > 1:
            for key in ("mean", "scale", "basis"):
                dist.broadcast(pca[key], 0)
    if saved:
        restore_rng(saved["rng"], device)
    return pair, owners, model, optimizer, teacher, pca, start, cursor, spent


def batch_args(pieces, device, run, draw):
    return (
        *collate(pieces, device),
        [p["document"] for p in pieces],
        [p["offset"] for p in pieces],
        seed("plan", run["seed"]),
        draw,
    )


@torch.no_grad()
def validate(model, corpus, device, run):
    model.eval()
    sums = Counter()
    denom = Counter()
    # Same dev subset on every worker, including FSDP collectives.
    for i in validation_windows(corpus, "dev", 32):
        for group in group_batch(corpus.window(i, "dev"), bounded=True).values():
            args = batch_args(group, device, run, 0)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                losses = model(*args)[0]
            for p, loss in zip(group, losses.tolist()):
                by = counts([p])
                denom.update(by)
                sums[next(iter(by))] += loss
    model.train()
    metrics = {k: sums[k] / n for k, n in denom.items() if n}
    check_validation(metrics)
    return metrics


def reduce_stats(data, op, device):
    t = torch.tensor(data, dtype=torch.float64, device=device)
    if world() > 1:
        dist.all_reduce(t, op)
    return t.tolist()


def update(pair, model, opt, teacher, pca, device, run, pieces, step):
    c = run["config"]
    layout = run["layout"]
    labels = counts(pieces)
    total = synchronize_count(sum(labels.values()), device)
    if not total:
        raise ValueError("No active targets")
    # DDP/FSDP average across ranks. Each microbatch contributes its sum exactly once.
    factor = world() / total
    lr_l, lr_h = rates(step, run["horizon"], run["branch"])
    pair.gate_scale = min(1.0, (step - run["branch"]) / 200)
    for g in opt.param_groups:
        g["lr"] = lr_l if g["owner"] == "L" else lr_h
    opt.zero_grad(set_to_none=True)
    amounts = Counter()
    cached_rows = 0
    aux_sum = plan_sum = hit_sum = calls = teacher_work = anchor_count = 0
    for index in range(layout["accumulation"]):
        bucket = [p for p in pieces if p["acc"] == index]
        bounded = c["context"] > SEGMENT
        groups = group_batch(bucket, bounded=bounded, min_power=c.get("min_power", 0))
        batches = list(buckets(groups, layout["sharded"]))
        for pos, (batch, real) in enumerate(batches):
            args = batch_args(batch, device, run, step)
            if bounded:
                args = align(args)
            clean = targets(teacher, pca, args[0]) if teacher is not None else None
            if args[0].size(1) > SEGMENT:
                ce, aux, pnorm, hits = segment_gradients(model, args, clean, factor, c["stride"])
            else:
                defer = (
                    c.get("defer_sync", False)
                    and isinstance(model, torch.nn.parallel.DistributedDataParallel)
                    and (index + 1 < layout["accumulation"] or pos + 1 < len(batches))
                )
                # All ranks visit identical bucket keys, including dummy batches.
                with model.no_sync() if defer else nullcontext():
                    with torch.autocast(
                        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        ce, aux, pnorm, hits = model(*args, clean)
                        loss = ce.sum() * factor + 0.1 * aux * factor
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite H/L objective")
                    loss.backward()
            if real:
                if c.get("ce_live_gib"):
                    cached_rows += getattr(model, "module", model).cached_ce_rows
                for p, lval in zip(batch, ce.detach().tolist()):
                    amounts[next(iter(counts([p])))] += lval
                aux_sum += float(aux.detach())
                plan_sum += float(pnorm)
                hit_sum += float(hits)
                calls += 1
                if run["variant"] != "low":
                    anchor_count += sum(math.ceil(len(p["ids"]) / c["stride"]) for p in batch)
                if clean is not None:
                    teacher_work += args[0].numel()
    squares = Counter()
    for group in opt.param_groups:
        entries = [
            g.grad.detach().float().norm().square() for g in group["params"] if g.grad is not None
        ]
        if entries:
            squares[group["owner"]] += float(torch.stack(entries).sum())
    keys = ["L", "H", "interface"]
    grad = reduce_stats([squares[k] for k in keys], dist.ReduceOp.SUM, device)
    copies = world() / (8 if layout["sharded"] else 1)
    grad = {k: math.sqrt(v / copies) for k, v in zip(keys, grad)}
    if any(not math.isfinite(v) for v in grad.values()):
        raise FloatingPointError("Nonfinite gradient")
    if layout["sharded"]:
        model.clip_grad_norm_(1.0)
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    sums = reduce_stats(
        [amounts[d] for d in DOMAINS]
        + [labels.get(d, 0) for d in DOMAINS]
        + [aux_sum, plan_sum, hit_sum, calls, teacher_work, anchor_count, cached_rows],
        dist.ReduceOp.SUM,
        device,
    )
    losses = {d: sums[i] / sums[4 + i] for i, d in enumerate(DOMAINS) if sums[4 + i]}
    return dict(
        ce_by_domain=losses,
        ce=sum(sums[:4]) / total,
        aux=sums[8] / total,
        plan_norm=sums[9] / sums[11],
        history_read_rate=sums[10] / sums[11],
        teacher_positions=int(sums[12]),
        anchors=int(sums[13]),
        cached_ce_rows=int(sums[14]),
        grad=grad,
        active_targets=total,
        lr_L=lr_l,
        lr_H=lr_h,
    )


def bounds(run, corpus):
    first = max(run["branch"], run["origin"])
    stop = run["origin"] + corpus.windows("train") // run["config"]["windows"]
    return first, min(run["horizon"], stop, run.get("extension", {}).get("limit", stop))


def restored_step(start, step):
    """Only the first row after an actual resume, parent or foundation load."""
    return start if start > 0 and step == start + 1 else None


def scheduled_exposure(a, run, corpus, recovery):
    """Separate the cumulative trajectory, remaining work and unused inventory."""
    origin = run["origin"]
    start = (recovery[0]["step"] if recovery else origin) - origin
    stop = a.steps - origin
    train = corpus.report["splits"]["train"]
    return dict(
        start_batch=start,
        stop_batch=stop,
        cumulative=corpus.exposure(0, stop),
        remaining=corpus.exposure(start, stop),
        unused=corpus.exposure(stop, train["batches"]),
        tail=train["tail"],
    )


def check_destination(a, run, corpus, *, locked=False):
    """Read-only launch contract, also checked inside the trainer's writer lock."""
    out = a.out
    if out is None:
        raise ValueError("Need --out")
    first, last = bounds(run, corpus)
    if not first < a.steps <= last:
        raise ValueError("Incomplete inventory or invalid cumulative stop")
    # Require coverage across the trajectory, never independently per worker,
    # per short probe, or over a possibly one-step resume suffix.
    if run["config"]["size"] != "tiny" and run.get("phase", "train") == "train":
        require_scheduled_sources(corpus.exposure(first - run["origin"], a.steps - run["origin"]))
    if out.exists() and not out.is_dir():
        raise ValueError("Output must be a directory")
    if not locked and (out / ".writer").exists():
        raise ValueError("Output already active")
    record = out / "run.json"
    if not a.resume:
        if any(
            (out / name).exists()
            for name in ("run.json", "checkpoints.json", "train.jsonl", "receipt.json")
        ) or any(out.glob("step-*")):
            raise ValueError("Use an empty run directory")
        parent = a.parent or a.foundation
        if parent is None:
            return None
        state, saved = continuation(parent, run, corpus, resume=False, parent=a.parent is not None)
        if state["step"] != first:
            raise ValueError("Parent step changed")
        return state, saved
    resume = a.resume.resolve()
    if (
        resume.parent != out.resolve()
        or not record.is_file()
        or json.loads(record.read_text()) != run
    ):
        raise ValueError("Resume in the original output root")
    steps = [p.parent for p in out.glob("step-*/complete.json") if p.parent.name[5:].isdigit()]
    if not steps or max(steps, key=lambda p: int(p.name[5:])).resolve() != resume:
        raise ValueError("Resume latest complete pair")
    state, saved = continuation(resume, run, corpus, resume=True)
    if resume.name != f"step-{state['step']:08d}" or not first < state["step"] < a.steps:
        raise ValueError("Wrong checkpoint step or no remaining updates")
    return state, saved


def launch_state(a, run, corpus, *, locked=False):
    """Wait for every worker's local checks before reporting a successful launch check."""

    def inspect():
        return check_destination(a, run, corpus, locked=locked)

    recovery = together(inspect) if world() > 1 else inspect()
    agree(
        snapshot=digest(recovery[0]) if recovery else None,
        tokens=recovery[1]["tokens"] if recovery else 0,
    )
    if recovery and run["layout"]["sharded"]:
        saved = recovery[1]
        check_shards(saved["param_shapes"], saved["_expected_numels"])
    return recovery


def run_steps(a, phase="train", attempt=None):
    c, device, corpus, run = prepare(a, phase)
    if a.out is None:
        raise ValueError("Need --out")
    stop = a.steps
    if phase == "train" and a.size != "tiny":
        from .hl_release import require

        together(lambda: require(a, run))
    attempt = gather(attempt or uuid4().hex)[0]
    out = a.out
    with exclusive(out, attempt):
        resume_state = launch_state(a, run, corpus, locked=True)
        together(
            lambda recovery=resume_state: publish(
                out / f"schedule-{attempt}-{stop}.json",
                scheduled_exposure(a, run, corpus, recovery),
            ),
            True,
        )
        if not a.resume:
            together(lambda: publish(out / "run.json", run), True)
        pair, owners, model, opt, teacher, pca, start, cursor, spent = instance(
            a, c, device, corpus, run, resume_state
        )
        del resume_state
        if start >= stop:
            raise ValueError("No remaining updates")
        snapshot = None
        for step in range(start + 1, stop + 1):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                if step > start + 1:
                    torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            parts = []
            for j in range(rank(), c["windows"], world()):
                for piece in corpus.window(cursor + j):
                    parts.append(dict(piece, acc=j // (world() * a.micro)))
            cursor += c["windows"]
            sources = Counter()
            for p in parts:
                sources[p["source"]] += len(p["ids"])
            combined = Counter()
            sync_start = time.perf_counter()
            for stats in gather(sources):
                combined.update(stats)
            source_sync = time.perf_counter() - sync_start
            n = sum(combined.values())
            spent += n
            stats = update(pair, model, opt, teacher, pca, device, run, parts, step)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            board_estimate = 0
            if device.type == "cuda":
                free, total_bytes = torch.cuda.mem_get_info(device)
                external = max(0, total_bytes - free - torch.cuda.memory_reserved(device))
                board_estimate = external + torch.cuda.max_memory_reserved(device)
            elapsed, peak, board_estimate = reduce_stats(
                [
                    time.perf_counter() - t0,
                    torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
                    board_estimate,
                ],
                dist.ReduceOp.MAX,
                device,
            )
            if phase == "screen" and board_estimate > 73 * 2**30:
                raise ValueError("Screen exceeded 73 GiB board estimate")
            if elapsed <= 0:
                raise ValueError("Invalid update time")
            val = step == stop or step % (1000 if a.size == "full" else 250) == 0
            metrics = validate(model, corpus, device, run) if val else {}
            score = sum(metrics.values()) / len(metrics) if metrics else None
            save = phase != "screen" and (val or step % run["save_every"] == 0)
            gate = reduce_stats(
                [float(pair.high.gate.detach().float().abs().sum())], dist.ReduceOp.SUM, device
            )[0] / (world() / (8 if run["layout"]["sharded"] else 1))
            record = dict(
                step=step,
                attempt=attempt,
                restored=restored_step(start, step),
                **stats,
                positions=n,
                total=spent,
                sources=combined,
                padding=c["windows"] * c["context"] - n,
                seconds=elapsed,
                peak_reserved=peak,
                validation=metrics,
                gate=gate * pair.gate_scale,
                examples_per_second=synchronize_count(len(parts), device) / elapsed,
                tokens_per_second=n / elapsed,
            )
            if save:
                local = dict(
                    rank=rank(),
                    param_shapes=local_shapes(opt.param_groups),
                    cursor=cursor,
                    tokens=spent,
                    optimizer=opt.state_dict(),
                    rng=state_rng(device),
                    scheduler=[step, a.horizon],
                )
                snapshot = publish_pair(
                    out,
                    run,
                    step,
                    full_state(model),
                    local,
                    owners,
                    pair.gate_scale,
                    run["foundation"] if pca else None,
                    pca,
                    score,
                    step == stop,
                )
            if device.type == "cuda":
                free, total_bytes = torch.cuda.mem_get_info(device)
                external = max(0, total_bytes - free - torch.cuda.memory_reserved(device))
                board_estimate = max(board_estimate, external + torch.cuda.max_memory_reserved(device))
            wall, peak_all, sync, board_estimate, peak_allocated = reduce_stats(
                [
                    time.perf_counter() - t0,
                    torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
                    source_sync,
                    board_estimate,
                    torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                ],
                dist.ReduceOp.MAX,
                device,
            )
            record.update(
                wall_seconds=wall,
                peak_board_estimate=board_estimate,
                peak_allocated=peak_allocated,
                source_gather_seconds=sync,
                peak_reserved=max(peak_all, peak),
                gpu_hours=wall * world() / 3600 if device.type == "cuda" else 0.0,
                gradient_payload_bytes=sum(
                    p.numel() * p.element_size() for p in model.parameters() if p.grad is not None
                ),
            )
            if phase == "screen" and board_estimate > 73 * 2**30:
                raise ValueError("Screen validation exceeded 73 GiB board estimate")
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                record["ddp_backward_comm_ns"] = model._get_ddp_logging_data().get(
                    "backward_comm_time"
                )
            if not rank():
                with (out / "train.jsonl").open("a") as f:
                    f.write(json.dumps(record, allow_nan=False) + "\n")
                if step % 10 == 0 or save:
                    print(json.dumps(record), flush=True)
        return snapshot


def main():
    a = options(argparse.ArgumentParser(description=__doc__)).parse_args()
    if a.dry_run:
        from .hl_audit import audit

        print(
            json.dumps(audit(configuration(a), variant=a.variant, history=a.history is not False))
        )
        return
    try:
        run_steps(a)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
