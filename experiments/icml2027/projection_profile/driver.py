"""One reviewed path in a pre-existing eight-card allocation. Generated inputs only."""

import gc
import os
import shutil
import sys
import time
import weakref
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from architecture import preset
from data import check, sha
from long_training import contract as c
from long_training.worker import primary
from staged_training.worker import local_check
from stream_cast.candidate import Research
from stream_update import evidence as old
from stream_update import profile
from stream_update.adapter import SyntheticUpdate
from torch.nn.parallel import DistributedDataParallel as DDP
from training import train
from transfer_qualify import fixture, scratch, worker
from transfer_qualify import protocol as p
from transfer_readiness import capacity

from . import evidence as ev
from . import projection as op

ROOT = Path(__file__).resolve().parents[3]
FILE = "projection-comparison.json"


def source(release):
    pins = profile.source(release)
    check(ROOT == profile.ROOT, "mixed source roots")
    files = {
        name: pin
        for pin, name in (
            row.split("  ", 1) for row in (ROOT / "files.sha256").read_text().splitlines()
        )
    }
    origins = {}
    for name in ("projection_profile", "projection_grad"):
        folder = profile.HERE.parent / name
        prefix = str(folder.relative_to(ROOT)) + "/"
        paths = list(folder.glob("*.py"))
        actual = {str(path.relative_to(ROOT)): sha(path) for path in paths}
        check(
            paths
            and all(x.resolve() == x for x in paths)
            and actual
            == {k: v for k, v in files.items() if k.startswith(prefix) and k.endswith(".py")},
            "incomplete projection archive",
        )
        origins.update(actual)
        for key, module in tuple(sys.modules.items()):
            if module is not None and (
                key.split(".", 1)[0] == name or getattr(module, "__package__", None) == name
            ):
                path = Path(module.__file__).resolve()
                check(
                    path.parent == folder and actual.get(str(path.relative_to(ROOT))) == sha(path),
                    "foreign projection module",
                )
    with torch.device("meta"):
        cfg = preset(**old.recipe().architecture)
        reference = capacity.accounting(Research(cfg))
        check(
            c.digest(asdict(cfg)) == pins["config"]
            and (cfg.vocab_size, cfg.text_vocab, cfg.embed_width, cfg.ce_chunk)
            == (op.FULL, op.ACTIVE, op.WIDTH, 256)
            and all(capacity.accounting(op.Student(cfg, k)) == reference for k in op.MODES),
            "unexpected projection inventory",
        )
    return dict(pins, study=ev.VERSION, treatments=list(op.MODES), projection=c.digest(origins))


def build(mode, device):
    if mode == "baseline":
        return profile.build("reuse", device)
    r = old.recipe()
    torch.manual_seed(capacity.SCHEDULE.root("initialization"))
    with torch.device(device):
        return op.Student(preset(**r.architecture), mode).float()


def reclaim(device, refs):
    torch.cuda.synchronize(device)
    gc.collect()
    check(all(x() is None for x in refs), "retained student, gradient or optimizer")
    refs.clear()
    torch.cuda.empty_cache()


def trajectory(rank, device, store, pins, ticket, budget_check, refs, baseline=None):
    """Run the same restart sequence in the reference and both measurement modes."""
    mode = "baseline" if baseline is None else ticket["mode"]
    r = old.recipe()
    addresses = fixture.addresses()

    def init():
        budget_check()
        m = build(mode, device)
        check(
            type(m) is (Research if baseline is None else op.Student)
            and (baseline is None or (m.mode == mode and not m.witness))
            and c.digest(asdict(m.cfg)) == pins["config"]
            and capacity.accounting(m)["checkpoint_tensor_bytes"] == pins["state_bytes"],
            "unrecognized or stale model",
        )
        return m, train.optimizer(m, True), fixture.bundle(), fixture.SyntheticTargets(m.cfg, None)

    m, opt, data, extra = local_check(init)
    net = DDP(
        m,
        device_ids=[rank],
        bucket_cap_mb=64,
        gradient_as_bucket_view=True,
        broadcast_buffers=False,
    )
    sender = SyntheticUpdate(rank, True)
    states = dict(initial=profile.record(m, opt, 0, False))
    trace = []

    def advance(step):
        local_check(budget_check)
        for group in opt.param_groups:
            group["lr"] = r.lr(step, c.TOKENS[step])
        before = m.witness["backward"] if baseline is not None else None
        row = sender(
            net,
            opt,
            data,
            (step - 1) * fixture.BATCH,
            fixture.WIDTH,
            fixture.BATCH,
            step,
            device,
            r,
            extra,
            None,
        )
        row["step"] = step

        def verify():
            budget_check()
            old.validate_update(row, step, addresses[step - 1])
            stats = sender.bound.observations
            calls = sum(q.forward for q in stats)
            edges = None if before is None else m.witness["backward"] - before
            check(len(stats) == 4 and (edges is None or edges == calls), "missed projection")
            trace.append(
                [
                    sum(q.casts for q in stats),
                    calls,
                    sum(q.replay for q in stats),
                    sum(q.projections for q in stats),
                    edges,
                ]
            )

        local_check(verify)
        train.consensus(old.loss_digest(row))
        return row

    seen = []
    hook = m.write_kv.register_forward_hook(lambda layer, args, out: seen.append(out.dtype))
    try:
        first = advance(1)
    finally:
        hook.remove()
    local_check(lambda: check(seen and all(x == torch.bfloat16 for x in seen), "missing BF16"))
    states["one"] = profile.record(m, opt, 1, True)
    rng = train.gather(scratch.random_state(device))
    meta = dict(protocol=ev.VERSION, permit=c.digest(ticket), software=pins, mode=mode, step=1)

    def save():
        budget_check()
        check(
            shutil.disk_usage(store.root).free
            > pins["state_bytes"] + scratch.MAX_OVERHEAD + p.MAX_RECORD,
            "insufficient scratch for one checkpoint and the final receipt",
        )
        return store.save(m, opt, meta, rng)

    snapshot = primary(save)
    second = advance(2)
    states["two"] = profile.record(m, opt, 2, True)
    local_check(budget_check)
    local_check(
        lambda: scratch.restore(
            store.slot, snapshot, m, opt, r, meta, rank, device, tensor_bytes=pins["state_bytes"]
        )
    )
    states["restored"] = profile.record(m, opt, 1, False)
    check(states["restored"] == dict(states["one"], gradients=None), "restore drift")
    primary(store.drop)
    repeated = advance(2)
    states["repeated"] = profile.record(m, opt, 2, True)
    local_check(
        lambda: check(
            states["two"] == states["repeated"]
            and old.loss_digest(second) == old.loss_digest(repeated)
            and trace[1] == trace[2],
            f"{mode} failed its own step-two replay",
        )
    )
    part = dict(rows=[first, second], state=states, snapshot=snapshot, edges=train.gather(trace))
    if baseline is None:
        part["rows"].append(repeated)
        ev.counts(part["edges"], True)
    else:
        part["replayed"] = repeated
        ev.prefix(part, baseline)
        for step in range(3, old.STEPS + 1):
            part["rows"].append(advance(step))
        states["final"] = profile.record(m, opt, old.STEPS, True)
        part["edges"] = train.gather(trace)
        part["row_casts"] = [sum(row[0] for row in table) for table in part["edges"]]
    # Only weak references cross the return. Check the last live set in each leg.
    refs.extend(weakref.ref(x) for x in (m, net, opt, *m.parameters(), *m.buffers()))
    refs.extend(weakref.ref(p.grad) for p in m.parameters() if p.grad is not None)
    refs.extend(weakref.ref(x) for group in opt.state.values() for x in group.values())
    return part


def run(ticket, pin, release, out):
    """The deadline includes both preflight checks and both serial checkpoint writes."""
    ev.permit(ticket, pin, release)
    budget = profile.Deadline(ticket["deadline"])
    mode = ticket["mode"]
    check(
        budget.start >= ticket["not_before"] * ev.NANO
        and budget.start + (ticket["preflight_seconds"] + old.MARGIN) * ev.NANO < budget.deadline
        and out.is_absolute()
        and out.resolve() == out
        and not out.is_relative_to(ROOT)
        and c.digest(str(out)) == ticket["output"],
        "unapproved output or start",
    )

    def preflight():
        budget.check()
        check(
            time.monotonic_ns() - budget.t0 < ticket["preflight_seconds"] * ev.NANO,
            "preflight time exceeded",
        )

    os.umask(0o077)
    rank = worker.environment(os.environ)
    device_info = worker.hardware(rank)
    device = torch.device("cuda", rank)
    uuid = getattr(torch.cuda.get_device_properties(rank), "uuid", None)
    check(uuid, "missing device identifier")
    store = scratch.Scratch(out, "control-stream" if mode == "cast" else "candidate-stream")
    dist.init_process_group("nccl", timeout=timedelta(seconds=old.MARGIN))
    try:
        train.consensus([pin, release])
        devices = worker.gather_devices(device_info)
        ids = train.gather(c.digest(str(uuid)))
        check(len(set(ids)) == old.CARD_COUNT, "device reused across ranks")
        pins = train.consensus(local_check(lambda: source(release)))

        def start():
            preflight()
            scratch.private(out.parent, True)
            check(
                shutil.disk_usage(out.parent).free
                > pins["state_bytes"] + scratch.MAX_OVERHEAD + p.MAX_RECORD,
                "scratch space",
            )
            out.mkdir(mode=0o700)
            store.acquire()

        primary(start)
        refs = []
        local_check(preflight)
        probe = train.gather(local_check(lambda: op.probe(device, refs)))
        ev.probes(probe, devices)
        local_check(lambda: reclaim(device, refs))
        baseline = trajectory(rank, device, store, pins, ticket, preflight, refs)
        local_check(lambda: reclaim(device, refs))
        dist.barrier()
        local_check(preflight)
        preflight_ns = time.monotonic_ns() - budget.t0
        measured = trajectory(rank, device, store, pins, ticket, budget.check, refs, baseline)
        local_check(lambda: reclaim(device, refs))
        check(train.consensus(local_check(lambda: source(release))) == pins, "source drift")

        def finish():
            budget.check()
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
                probe=probe,
                preflight_ns=preflight_ns,
                baseline=baseline,
                start_ns=budget.start,
                end_ns=time.time_ns(),
                duration_ns=time.monotonic_ns() - budget.t0,
            )
            ev.validate(report, pins, fixture.addresses())
            store.assert_slot()
            check(store.anchor_inode is None, "checkpoint retained")
            budget.check()
            return scratch.publish(store.slot / FILE, report)

        receipt = primary(finish)
        if rank == 0:
            print("projection receipt", receipt)
    finally:
        try:
            if rank == 0:
                store.close()
        finally:
            dist.destroy_process_group()
