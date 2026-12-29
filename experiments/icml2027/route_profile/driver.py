"""Generated-only, reservation-bound profile. Run one treatment per fresh process group."""

from dataclasses import asdict
from datetime import timedelta
import os
from pathlib import Path
import shutil
import sys
import time
import weakref

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from architecture import preset
from data import check, sha
from long_training import contract as c
from long_training.worker import primary
from projection_profile.driver import reclaim
from staged_training.worker import local_check
from stream_cast.candidate import Research
from stream_update import profile, evidence as old
from stream_update.adapter import SyntheticUpdate
from training import train
from transfer_qualify import fixture, scratch, worker, protocol as p
from transfer_readiness import capacity

from . import evidence as ev, probe
from .student import Student, MODES

ROOT = Path(__file__).resolve().parents[3]
FILE = "lexical-comparison.json"


def source(release):
    """Extend the existing archive, config and software checks to all added packages."""
    pins = profile.source(release)
    check(ROOT == profile.ROOT, "mixed release roots")
    entries = {
        k: v
        for v, k in (s.split("  ", 1) for s in (ROOT / "files.sha256").read_text().splitlines())
    }
    local = {}
    packages = ("route_profile", "route_replay", "projection_profile", "projection_grad")
    for name in packages:
        folder = profile.HERE.parent / name
        prefix = str(folder.relative_to(ROOT)) + "/"
        files = {str(q.relative_to(ROOT)): sha(q) for q in folder.glob("*.py") if q.resolve() == q}
        check(
            files
            and files
            == {k: v for k, v in entries.items() if k.startswith(prefix) and k.endswith(".py")},
            "missing lexical profile source",
        )
        local.update(files)
    for key, module in tuple(sys.modules.items()):
        if module and (
            key.split(".")[0] in packages or getattr(module, "__package__", None) in packages
        ):
            path = Path(module.__file__).resolve()
            check(
                path.is_relative_to(ROOT) and local.get(str(path.relative_to(ROOT))) == sha(path),
                "foreign imported profile source",
            )
    with torch.device("meta"):
        cfg = preset(**old.recipe().architecture)
        memory = capacity.accounting(Research(cfg))
        check(
            c.digest(asdict(cfg)) == pins["config"]
            and pins["tensors"] == 270
            and pins["state_bytes"] == 12138812868
            and (cfg.text_vocab, cfg.ce_chunk, fixture.WIDTH, fixture.BATCH)
            == (248070, 256, 16384, 32)
            and all(capacity.accounting(Student(cfg, m)) == memory for m in MODES),
            "different generated architecture",
        )
    return dict(pins, study=ev.VERSION, treatments=list(MODES), routing=c.digest(local))


def build(mode, device):
    if mode == "baseline":
        return profile.build("reuse", device)
    cfg = preset(**old.recipe().architecture)
    torch.manual_seed(capacity.SCHEDULE.root("initialization"))
    with torch.device(device):
        return Student(cfg, mode).float()


def room(root, pins):
    check(
        shutil.disk_usage(root).free > pins["state_bytes"] + scratch.MAX_OVERHEAD + p.MAX_RECORD,
        "insufficient scratch space",
    )


def trajectory(rank, device, store, pins, ticket, deadline, refs, baseline=None):
    """Three-step prerequisite or 120-step treatment with a replay of update two."""
    reference = baseline is None
    mode = "baseline" if reference else ticket["mode"]
    recipe = old.recipe()
    addresses = fixture.addresses()

    def init():
        deadline()
        model = build(mode, device)
        check(
            type(model) is (Research if reference else Student)
            and (reference or (model.mode == mode and not model.visits))
            and c.digest(asdict(model.cfg)) == pins["config"]
            and capacity.accounting(model)["checkpoint_tensor_bytes"] == pins["state_bytes"],
            "different initialization or route",
        )
        return (
            model,
            train.optimizer(model, True),
            fixture.bundle(),
            fixture.SyntheticTargets(model.cfg, None),
        )

    model, opt, data, targets = local_check(init)
    net = DDP(
        model,
        device_ids=[rank],
        bucket_cap_mb=64,
        gradient_as_bucket_view=True,
        broadcast_buffers=False,
    )
    update = SyntheticUpdate(rank, True)
    states = dict(initial=profile.record(model, opt, 0, False))
    trace = []

    def advance(step):
        local_check(deadline)
        for group in opt.param_groups:
            group["lr"] = recipe.lr(step, c.TOKENS[step])
        row = update(
            net,
            opt,
            data,
            (step - 1) * fixture.BATCH,
            fixture.WIDTH,
            fixture.BATCH,
            step,
            device,
            recipe,
            targets,
            None,
        )
        row["step"] = step

        def verify():
            deadline()
            old.validate_update(row, step, addresses[step - 1])
            stats = update.bound.observations
            check(len(stats) == 4, "missing streamed rows")
            route = None if reference else model.take(4, fixture.WIDTH, probe.CUT)
            check(reference or route == ev.ROUTES[mode], "route changed")
            trace.append(
                [
                    sum(q.casts for q in stats),
                    sum(q.forward for q in stats),
                    sum(q.replay for q in stats),
                    sum(q.projections for q in stats),
                    route,
                ]
            )

        local_check(verify)
        train.consensus(old.loss_digest(row))
        return row

    seen = []
    token = model.write_kv.register_forward_hook(lambda _m, _args, out: seen.append(out.dtype))
    try:
        first = advance(1)
    finally:
        token.remove()
    local_check(lambda: check(seen and all(t == torch.bfloat16 for t in seen), "missing BF16"))
    states["one"] = profile.record(model, opt, 1, True)
    rng = train.gather(scratch.random_state(device))
    meta = dict(protocol=ev.VERSION, permit=c.digest(ticket), software=pins, mode=mode, step=1)

    def save():
        deadline()
        room(store.root, pins)
        return store.save(model, opt, meta, rng)

    snapshot = primary(save)
    second = advance(2)
    states["two"] = profile.record(model, opt, 2, True)
    local_check(deadline)
    local_check(
        lambda: scratch.restore(
            store.slot,
            snapshot,
            model,
            opt,
            recipe,
            meta,
            rank,
            device,
            tensor_bytes=pins["state_bytes"],
        )
    )
    states["restored"] = profile.record(model, opt, 1, False)
    check(states["restored"] == dict(states["one"], gradients=None), "restore drift")
    primary(store.drop)
    replay = advance(2)
    states["repeated"] = profile.record(model, opt, 2, True)
    local_check(
        lambda: check(
            states["two"] == states["repeated"]
            and trace[1] == trace[2]
            and old.loss_digest(replay) == old.loss_digest(second),
            "self-replay changed",
        )
    )
    receipt = dict(rows=[first, second], state=states, snapshot=snapshot, edges=train.gather(trace))
    if reference:
        receipt["rows"].append(replay)
        ev.counts(receipt["edges"], True)
    else:
        receipt["replayed"] = replay
        ev.prefix(receipt, baseline)
        for i in range(3, old.STEPS + 1):
            receipt["rows"].append(advance(i))
        states["final"] = profile.record(model, opt, old.STEPS, True)
        receipt["edges"] = train.gather(trace)
        receipt["row_casts"] = [sum(r[0] for r in table) for table in receipt["edges"]]
    refs.extend(weakref.ref(x) for x in (model, net, opt, *model.parameters(), *model.buffers()))
    refs.extend(weakref.ref(q.grad) for q in model.parameters() if q.grad is not None)
    refs.extend(weakref.ref(x) for state in opt.state.values() for x in state.values())
    return receipt


def run(ticket, pin, release, out):
    ev.permit(ticket, pin, release)
    clock = profile.Deadline(ticket["deadline"])
    mode = ticket["mode"]
    check(
        clock.start >= ticket["not_before"] * ev.NANO
        and clock.start + (ticket["preflight_seconds"] + old.MARGIN) * ev.NANO < clock.deadline
        and out.is_absolute()
        and out.resolve() == out
        and not out.is_relative_to(ROOT)
        and c.digest(str(out)) == ticket["output"],
        "wrong time or destination",
    )

    def preflight():
        clock.check()
        check(
            time.monotonic_ns() - clock.t0 < ticket["preflight_seconds"] * ev.NANO,
            "preflight expired",
        )

    os.umask(0o077)
    rank = worker.environment(os.environ)
    info = worker.hardware(rank)
    device = torch.device("cuda", rank)
    uuid = getattr(torch.cuda.get_device_properties(rank), "uuid", None)
    check(uuid, "device identity missing")
    store = scratch.Scratch(out, "control-stream" if mode == "native" else "candidate-stream")
    dist.init_process_group("nccl", timeout=timedelta(seconds=old.MARGIN))
    try:
        train.consensus([pin, release])
        devices = worker.gather_devices(info)
        ids = train.gather(c.digest(str(uuid)))
        check(len(set(ids)) == old.CARD_COUNT, "reused accelerator")
        pins = train.consensus(local_check(lambda: source(release)))

        def start():
            preflight()
            scratch.private(out.parent, True)
            room(out.parent, pins)
            out.mkdir(mode=0o700)
            store.acquire()

        primary(start)
        direct = train.gather(local_check(lambda: probe.run(rank, device, preflight)))
        ev.probes(direct, devices)
        refs = []
        local_check(lambda: reclaim(device, refs))
        baseline = trajectory(rank, device, store, pins, ticket, preflight, refs)
        local_check(lambda: reclaim(device, refs))
        dist.barrier()
        local_check(preflight)
        elapsed = time.monotonic_ns() - clock.t0
        measured = trajectory(rank, device, store, pins, ticket, clock.check, refs, baseline)
        local_check(lambda: reclaim(device, refs))
        check(train.consensus(local_check(lambda: source(release))) == pins, "changed release")

        def finish():
            clock.check()
            report = dict(
                **measured,
                version=ev.VERSION,
                software=pins,
                mode=mode,
                permit=ticket,
                allocation=ticket["allocation"],
                deadline=ticket["deadline"],
                devices=devices,
                cuda_uuid_sha256=ids,
                bf16=True,
                probe=direct,
                preflight_ns=elapsed,
                baseline=baseline,
                start_ns=clock.start,
                end_ns=time.time_ns(),
                duration_ns=time.monotonic_ns() - clock.t0,
            )
            ev.validate(report, pins, fixture.addresses())
            store.assert_slot()
            check(store.anchor_inode is None, "unexpected retained state")
            clock.check()
            return scratch.publish(store.slot / FILE, report)

        receipt = primary(finish)
        if rank == 0:
            print("lexical replay receipt", receipt)
    finally:
        try:
            if rank == 0:
                store.close()
        finally:
            dist.destroy_process_group()
