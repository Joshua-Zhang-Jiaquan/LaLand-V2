"""Disposable S17 generated-row comparison inside an existing operator allocation only."""

from dataclasses import asdict
from datetime import timedelta
import os
from pathlib import Path
import shutil
import sys
import time

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

from architecture import preset, Model
from data import check, sha
from long_training import contract as c
from long_training.worker import primary
from staged_training.worker import local_check
from stream_cast.candidate import Research
from training import train
from transfer_qualify import fixture, protocol as p, scratch, worker
from transfer_readiness import capacity
from . import evidence as e, state
from .adapter import SyntheticUpdate
from .evidence import recipe

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
MARGIN = e.MARGIN


def source(release):
    p.release(release, assemble=False)
    manifest = (ROOT / "files.sha256").read_text()
    files = {name: pin for pin, name in (row.split("  ", 1) for row in manifest.splitlines())}
    origins = {}
    for name in ("stream_update", "stream_cast", "vocab_qualify"):
        folder = HERE.parent / name
        actual = {str(q.relative_to(ROOT)): sha(q) for q in folder.glob("*.py") if q.resolve() == q}
        prefix = str(folder.relative_to(ROOT)) + "/"
        check(
            actual
            and actual
            == {k: v for k, v in files.items() if k.startswith(prefix) and k.endswith(".py")},
            "missing comparison files",
        )
        origins.update(actual)
    for key, module in tuple(sys.modules.items()):
        if module is None or key.split(".", 1)[0] not in (
            "stream_update",
            "stream_cast",
            "vocab_qualify",
            "training",
            "architecture",
            "confirmation_training",
            "confirmation_schedule",
            "long_training",
            "staged_training",
            "transfer_readiness",
            "transfer_qualify",
            "data",
        ):
            continue
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            check(
                path.is_relative_to(ROOT) and files.get(str(path.relative_to(ROOT))) == sha(path),
                "different imported source",
            )
    check(ROOT == p.ROOT and torch.get_num_threads() == 1, "invalid source root or thread count")
    r = recipe()
    with torch.device("meta"):
        base = r.build()
        variant = Research(preset(**r.architecture))
    memory = capacity.accounting(base)
    check(
        asdict(base.cfg) == asdict(variant.cfg) and memory == capacity.accounting(variant),
        "model changed",
    )
    return dict(
        release=release,
        software=p.software(),
        operator=c.digest(origins),
        recipe=c.digest(r.fixed()),
        state_bytes=memory["checkpoint_tensor_bytes"],
        tensors=memory["trainable_tensors"],
        min_allocated_bytes=memory["with_gradients_bytes"] - memory["buffers_bytes"],
        config=c.digest(asdict(base.cfg)),
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
    )


def build(mode, device):
    check(mode in e.MODES, "unknown treatment")
    r = recipe()
    torch.manual_seed(capacity.SCHEDULE.root("initialization"))
    with torch.device(device):
        net = r.build() if mode == "original" else Research(preset(**r.architecture)).float()
    check(
        type(net) is (Model if mode == "original" else Research)
        and net.cfg.refinement != "diffusion",
        "unexpected model type or latent teacher",
    )
    return net


class Deadline:
    def __init__(self, stop):
        check(type(stop) is int and stop > 0, "need an integer reservation end")
        self.start = time.time_ns()
        self.t0 = time.monotonic_ns()
        self.deadline = stop * 10**9
        self.check()

    def check(self):
        wall = max(time.time_ns(), self.start + time.monotonic_ns() - self.t0)
        check(wall + MARGIN * 10**9 < self.deadline, "end of reviewed reservation")


def record(net, opt, step, grads):
    return train.consensus(local_check(lambda: state.state(net, opt, step, grads)))


def run(mode, out, allocation, release, deadline):
    """One path per process group. Require fresh external storage and source pin."""
    os.umask(0o077)
    rank = worker.environment(os.environ)
    budget = Deadline(deadline)
    check(
        mode in e.MODES
        and c.is_hash(allocation)
        and c.is_hash(release)
        and out.is_absolute()
        and out.resolve() == out
        and not out.is_relative_to(ROOT),
        "external directory and pins required",
    )
    device_info = worker.hardware(rank)
    device = torch.device("cuda", rank)
    uuid = getattr(torch.cuda.get_device_properties(rank), "uuid", None)
    check(uuid, "missing physical device identity")
    local_id = c.digest(str(uuid))
    dist.init_process_group("nccl", timeout=timedelta(seconds=MARGIN))
    store = scratch.Scratch(out, "candidate-stream" if mode == "reuse" else "control-stream")
    try:
        train.consensus([mode, allocation, release, c.digest(str(out)), deadline])
        devices = worker.gather_devices(device_info)
        uuids = train.gather(local_id)
        check(len(set(uuids)) == 8, "duplicate H100 rank")
        pins = train.consensus(local_check(lambda: source(release)))
        addresses = fixture.addresses()

        def start():
            budget.check()
            scratch.private(out.parent, True)
            check(
                shutil.disk_usage(out.parent).free > pins["state_bytes"] + scratch.MAX_OVERHEAD,
                "scratch space",
            )
            out.mkdir(mode=0o700)
            store.acquire()

        primary(start)
        r = recipe()

        def init():
            m = build(mode, device)
            check(
                c.digest(asdict(m.cfg)) == pins["config"]
                and capacity.accounting(m)["checkpoint_tensor_bytes"] == pins["state_bytes"],
                "model inventory",
            )
            return (
                m,
                train.optimizer(m, True),
                fixture.bundle(),
                fixture.SyntheticTargets(m.cfg, None),
            )

        m, opt, data, extra = local_check(init)
        net = DDP(
            m,
            device_ids=[rank],
            bucket_cap_mb=64,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )
        sender = SyntheticUpdate(rank, mode == "reuse")
        states = dict(initial=record(m, opt, 0, False))
        casts = 0

        def advance(i):
            nonlocal casts
            local_check(budget.check)
            for group in opt.param_groups:
                group["lr"] = r.lr(i, c.TOKENS[i])
            v = sender(net, opt, data, (i - 1) * 32, 16384, 32, i, device, r, extra, None)
            casts += sum(q.casts for q in sender.bound.observations)
            v["step"] = i
            local_check(lambda: e.validate_update(v, i, addresses[i - 1]))
            train.consensus(e.loss_digest(v))
            return v

        seen = []
        witness = m.write_kv.register_forward_hook(lambda mod, args, out: seen.append(out.dtype))
        try:
            first = advance(1)
        finally:
            witness.remove()
        local_check(
            lambda: check(seen and all(v == torch.bfloat16 for v in seen), "BF16 witness missing")
        )
        states["one"] = record(m, opt, 1, True)
        rng = train.gather(scratch.random_state(device))
        meta = dict(protocol=e.VERSION, allocation=allocation, mode=mode, software=pins, step=1)
        snapshot = primary(lambda: store.save(m, opt, meta, rng))
        second = advance(2)
        states["two"] = record(m, opt, 2, True)
        local_check(
            lambda: scratch.restore(
                store.slot,
                snapshot,
                m,
                opt,
                r,
                meta,
                rank,
                device,
                tensor_bytes=pins["state_bytes"],
            )
        )
        states["restored"] = record(m, opt, 1, False)
        check(states["restored"] == dict(states["one"], gradients=None), "step-one restore drift")
        primary(store.drop)
        repeated = advance(2)
        states["repeated"] = record(m, opt, 2, True)
        check(
            states["two"] == states["repeated"]
            and e.loss_digest(second) == e.loss_digest(repeated),
            f"{mode} failed its own step-two replay. No cross-mode inference.",
        )
        rows = [first, second]
        for step in range(3, e.STEPS + 1):
            rows.append(advance(step))
        states["final"] = record(m, opt, e.STEPS, True)
        counts = train.gather(casts)
        check(train.consensus(local_check(lambda: source(release))) == pins, "source drift")

        def finish():
            budget.check()
            report = dict(
                version=e.VERSION,
                software=pins,
                mode=mode,
                allocation=allocation,
                deadline=deadline,
                devices=devices,
                rows=rows,
                replayed=repeated,
                state=states,
                snapshot=snapshot,
                bf16=True,
                row_casts=counts if mode == "reuse" else None,
                cuda_uuid_sha256=uuids,
                start_ns=budget.start,
                end_ns=time.time_ns(),
                duration_ns=time.monotonic_ns() - budget.t0,
            )
            e.validate(report, pins, addresses)
            store.assert_slot()
            return scratch.publish(store.slot / "stream-comparison.json", report)

        receipt = primary(finish)
        if rank == 0:
            print("operator receipt", receipt)
    finally:
        try:
            if rank == 0:
                store.close()
        finally:
            dist.destroy_process_group()
