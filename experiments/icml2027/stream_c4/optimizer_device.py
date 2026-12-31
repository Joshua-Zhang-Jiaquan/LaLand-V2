"""In-memory comparison inside an already authorized, isolated NCCL worker.

No launch, process group creation, scheduler, training output or filesystem writes.
Receipts returned here include private timings. Publish only checked aggregates.
"""

from dataclasses import dataclass, asdict
import math
import os
from pathlib import Path
import secrets
import time
from uuid import UUID

import numpy as np
import torch
from torch import distributed as dist

from confirmation_training.binding import bind
from cycle_two.replay import fixed_ddp
from donor_65.members import read, sha
from staged_training.worker import local_check
from stream_cast import candidate
from stream_update.state import state
from training import train
from transfer_qualify import worker
from window_gain import digest

from . import MODES, make, require
from . import optimizer as updates, optimizer_pair as pair
from . import optimizer_reference as ref, optimizer_restore as restore

HERE = Path(__file__).parent
RESTORED = "c3f378901e510ab513517e2b4e9083f1719810e5405ec85abbd4338ebfc8edda"
HISTORY = "d945da4a16a554ae3e8d419e913a4ce8df9c415c654111e7bb9270d8d046dbbb"
BEGIN = updates.START
USED = False


def pin(value):
    return (
        type(value) is str
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def code():
    # The training source and full immutable release are verified separately.
    return digest(
        [
            sha(Path(p))
            for p in (
                __file__,
                HERE / "OPTIMIZER.md",
                make.__code__.co_filename,
                updates.__file__,
                pair.__file__,
                restore.__file__,
                restore.materials.__file__,
                restore.materials.plan.__file__,
                ref.__file__,
                candidate.__file__,
                state.__code__.co_filename,
                bind.__code__.co_filename,
                worker.__file__,
                local_check.__code__.co_filename,
            )
        ]
    )


def starting_state():
    r = read(HERE / "optimizer_restore.json", RESTORED)
    require(
        r["inputs"] == restore.STAMP
        and r["steps_after_restore"] == 0
        and r["starting_state"]["step"] == BEGIN
        and tuple(r["modes"]) == MODES,
        "different CPU restore",
    )
    return r["starting_state"]


def original():
    r = read(HERE / "optimizer_reference.json", HISTORY)
    require(
        r["code"] == sha(Path(ref.__file__))
        and r["plan"] == restore.materials.PIN
        and r["verification"]["clipped"] == 2,
        "different training reference",
    )
    return r


@dataclass(frozen=True)
class Attempt:
    allocation: str
    reviewed_code: str
    deadline: int
    phase: str
    position: int

    def check(self):
        require(
            pin(self.allocation)
            and self.reviewed_code == code()
            and type(self.deadline) is int
            and self.deadline > 0
            and self.phase in ("proof", "timed")
            and type(self.position) is int
            and 0 <= self.position < 8
            and MODES == pair.MODES
            and updates.POSITIONS == pair.POSITIONS,
            "unreviewed attempt",
        )

    @property
    def mode(self):
        return pair.ORDER[self.position]


def full_state(result, step):
    require(
        set(result)
        == {"step", "parameter_tensors", "model", "moments", "groups", "gradients"}
        and type(result["step"]) is int
        and result["step"] == step
        and result["parameter_tensors"] == 237
        and all(pin(result[k]) for k in ("model", "moments", "groups", "gradients")),
        "missing model, gradients or Adam state",
    )


def board_id(value):
    """Use one encoding for CUDA and independent NVML samples."""
    return digest(UUID(str(value).removeprefix("GPU-")).hex)


def clock_id():
    """Bind both sides to a host boot and the same monotonic clock. Keep this private."""
    return digest(
        [
            Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            time.get_clock_info("monotonic").implementation,
        ]
    )


def group(profiles, phase, proof=None):
    """Require both orders, the identical physical node and a single software build."""
    require(
        phase in ("proof", "timed")
        and len(profiles) == 8
        and ((phase == "proof" and proof is None) or (phase == "timed" and pin(proof))),
        "incomplete crossover",
    )
    known = set()
    initial = starting_state()
    last = 0.0
    for i, r in enumerate(profiles):
        ticket = Attempt(**r["attempt"])
        ticket.check()
        full_state(r["final"], BEGIN + (2 if phase == "proof" else 120))
        full_state(r["at_two"], BEGIN + 2)
        require(
            ticket.position == i
            and ticket.phase == phase
            and r["proof"] == proof
            and r["origin"] == profiles[0]["origin"]
            and r["origin"]["source"] == ticket.reviewed_code
            and pin(r["origin"]["hardware"])
            and pin(r["origin"]["clock_id"])
            and r["at_two"] == profiles[0]["at_two"]
            and (phase == "timed" or r["at_two"] == r["final"])
            and ticket.deadline == profiles[0]["attempt"]["deadline"]
            and r["mode"] == ticket.mode
            and len(r["schedule"]) == 120
            and digest(r["schedule"]) == r["origin"]["sequence"]
            and [a["step"] for a in r["schedule"]]
            == list(range(BEGIN + 1, updates.END + 1))
            and len(r["losses"]) == len(r["scores"])
            and r["attempt"]["allocation"] == profiles[0]["attempt"]["allocation"]
            and pin(r["nonce"])
            and r["nonce"] not in known
            and last < r["begin"] < r["end"]
            and r["initial"] == initial
            and len(r["origin"]["boards"]) == len(set(r["origin"]["boards"])) == 8
            and all(map(pin, r["origin"]["boards"]))
            and r["origin"]["sequence"] == original()["sequence"]
            and r["origin"]["training_plan"] == restore.materials.PIN
            and r["final"] == profiles[0]["final"]
            and r["final"]["step"] == BEGIN + (2 if phase == "proof" else 120)
            and r["scores"] == profiles[0]["scores"]
            and len(r["scores"]) == (2 if phase == "proof" else 120)
            and all(map(pin, r["scores"]))
            and len(r["clock"]) == len(r["scores"]) == len(r["metrics"]),
            "unmatched training or timing evidence",
        )
        for actual, expected, key in zip(
            r["losses"], r["schedule"][: len(r["scores"])], r["scores"], strict=True
        ):
            require(
                ref.loss(dict(actual, step=expected["step"]), expected) == key
                and digest(actual) == key,
                "changed per-step loss, denominator or learning rate",
            )
        known.add(r["nonce"])
        last = r["end"]
        previous = r["begin"]
        for ticks, stats in zip(r["clock"], r["metrics"], strict=True):
            check_metrics(stats)
            values = pair.time_check(ticks, stats["seconds"])
            require(
                previous <= values[:, 0].min() and values[:, 1].max() <= last,
                "unordered intervals",
            )
            previous = values[:, 1].max()
        if phase == "proof":
            require(
                len(r["checks"]) == 2
                and r["checks"] == profiles[0]["checks"]
                and r["checks"][-1]["post"] == r["final"],
                "proof has a gradient or optimizer mismatch",
            )
            for j, v in enumerate(r["checks"]):
                p = v["post"]
                full_state(p, BEGIN + j + 1)
                require(
                    p["step"] == BEGIN + j + 1
                    and p["parameter_tensors"] == 237
                    and all(
                        pin(p[k]) for k in ("model", "moments", "groups", "gradients")
                    )
                    and pin(v["pre_clip"])
                    and v["pre_clip"] != p["gradients"]
                    and v["loss"]["grad"] > 1
                    and digest(v["loss"]) == r["scores"][j],
                    "missing active clipping or optimizer tensors",
                )
        else:
            require(r["checks"] == [], "fingerprinting within timed updates")
    return digest(profiles)


def check_metrics(v):
    require(
        all(type(n) in (int, float) and math.isfinite(n) for n in v.values())
        and 0 < v["allocated_gib"] <= v["reserved_gib"] <= v["board_gib"] <= 81
        and 0 < v["mean_board_fraction"] <= v["peak_board_fraction"] < 0.968
        and v["seconds"] > 0
        and math.isclose(
            v["throughput"] * v["seconds"], updates.POSITIONS, rel_tol=1e-10
        ),
        "invalid duration or memory headroom",
    )


class Capture:
    """Observe the two existing monotonic readings without inserting a new timer."""

    def __init__(self, update):
        self.call = bind(update, time=self)
        self.times = []
        self.stats = None

    def monotonic(self):
        self.times.append(time.monotonic())
        return self.times[-1]

    def __call__(self, *args, **kwargs):
        self.times = []
        self.stats = self.call(*args, **kwargs)
        require(len(self.times) == 2, "native timing boundary changed")
        return self.stats


def training_only(root, pilot):
    """Open a flat checkpoint directory and the two authenticated packet directories only."""
    record = restore.materials.registered()
    restore.materials.source(record)
    inputs = read(HERE / "optimizer_material.json", restore.STAMP)
    require(
        inputs["implementation"] == sha(Path(restore.materials.__file__))
        and inputs["plan"] == restore.materials.PIN
        and root == root.resolve()
        and pilot == pilot.resolve(),
        "unexpected replay material or redirected root",
    )
    recipe = updates.campaign.Recipe(**updates.campaign.design("F2", 10882))
    path = root / "step-008954.pt"
    meta = read(path.with_suffix(".json"), record["sidecar"])
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == inputs["checkpoint_bytes"]
        and meta["sha256"] == record["checkpoint"] == inputs["payload"]
        and meta["step"] == BEGIN
        and meta["source"] == record["training_source"]
        and meta["recipe"] == recipe.fixed()
        and meta["release_sha256"] == record["training_release"],
        "different training checkpoint",
    )
    data = {}
    for packet, d in record["packets"].items():
        start = int(packet)
        folder = train.bundle_path(pilot, start)
        require(
            folder.resolve() == folder
            and all(
                not (folder / v).is_symlink()
                for v in ("rows.json", "tokens.u32", "release.json")
            ),
            "redirected packet",
        )
        info = read(folder / "release.json", d)
        require(
            info["dev"] is None
            and all(info[k] == v for k, v in inputs["packets"][packet].items()),
            "wrong training rows",
        )
        item = train.Bundle(folder)
        require(
            item.info == info
            and item.x.shape == (2048, updates.SIZE)
            and not item.x.flags.writeable,
            "wrong training dimensions",
        )
        data[start] = item
    return path, meta, recipe, data


def fixed(net):
    require(
        not getattr(net, "_has_rebuilt_buckets", False),
        "DDP changed the reduction layout",
    )


def init(root, pilot, mode, device):
    path, meta, recipe, data = training_only(root, pilot)
    schedule = ref.layout(recipe, {k: v.rows for k, v in data.items()})
    require(
        digest(schedule) == original()["sequence"], "denominator or rank order changed"
    )
    model, opt = restore.build(mode, device, recipe)
    extra = train.Targets(model.cfg, None, pilot)
    require(not extra.labels and extra.teacher is None, "unexpected targets")
    return path, meta, recipe, data, schedule, model, opt, extra


def trial(root, pilot, attempt, *, proofs=None):
    """One treatment in a fresh disposable process. The owner supplies the resource lease."""
    global USED
    attempt.check()
    require(
        not USED
        and torch.get_num_threads() == 1
        and dist.is_initialized()
        and dist.get_backend() == "nccl"
        and dist.get_world_size() == 8
        and torch.cuda.is_available()
        and torch.cuda.device_count() == 8,
        "requires a fresh, separately allocated NCCL comparison worker",
    )
    USED = True
    rank = worker.environment(os.environ)
    require(
        rank == dist.get_rank() and torch.cuda.current_device() == rank, "wrong rank"
    )
    train.consensus(asdict(attempt))
    begin = time.monotonic()
    wall = time.time()

    def budget():
        require(
            max(time.time(), wall + time.monotonic() - begin) + 300 < attempt.deadline,
            "outside the reviewed comparison window",
        )

    local_check(budget)
    proof = attempt.phase == "proof"
    require(
        (proofs is None) == proof, "supply all eight verified proof receipts for timing"
    )
    certificate = (
        None if proof else train.consensus(local_check(lambda: group(proofs, "proof")))
    )
    info = local_check(lambda: worker.hardware(rank))
    boards = worker.gather_devices(info)
    uuid = getattr(torch.cuda.get_device_properties(rank), "uuid", None)
    ids = train.gather(board_id(uuid) if uuid else None)
    require(all(ids) and len(set(ids)) == 8, "expected eight unique physical H100s")
    origin = train.consensus(
        dict(
            boards=ids,
            hardware=digest(boards),
            clock_id=clock_id(),
            training_plan=restore.materials.PIN,
            sequence=original()["sequence"],
            torch=str(torch.__version__),
            cuda=str(torch.version.cuda),
            nccl=list(torch.cuda.nccl.version()),
            source=attempt.reviewed_code,
            deterministic=torch.are_deterministic_algorithms_enabled(),
            matmul=torch.get_float32_matmul_precision(),
        )
    )
    if not proof:
        require(
            origin == proofs[0]["origin"]
            and begin > proofs[-1]["end"]
            and attempt.allocation == proofs[0]["attempt"]["allocation"]
            and attempt.deadline == proofs[0]["attempt"]["deadline"],
            "changed devices, settings or allocation after qualification",
        )
    device = torch.device("cuda", rank)
    mode = attempt.mode
    path, meta, recipe, data, schedule, model, opt, extra = local_check(
        lambda: init(root, pilot, mode, device)
    )
    net = fixed_ddp(
        model,
        device_ids=[rank],
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
        bucket_cap_mb=64,
    )
    initial = train.consensus(
        local_check(lambda: restore.recover(model, opt, path, meta))
    )
    require(
        initial == starting_state(), "loaded state differs from the verified restore"
    )
    update = updates.ScopedUpdate(mode, proof=proof)
    capture = Capture(update.native)
    update.native = capture
    records = []
    clock = []
    metrics = []
    scores = []
    losses = []
    for row in schedule[: 2 if proof else 120]:
        local_check(budget)
        step = row["step"]
        start, offset = updates.indices(step)
        fixed(net)
        result = update.apply(
            net,
            opt,
            data[start],
            offset,
            updates.SIZE,
            updates.BATCH,
            step,
            device,
            recipe,
            extra,
        )
        fixed(net)
        stats = dict(capture.stats, step=step)
        scores.append(train.consensus(ref.loss(stats, row)))
        losses.append(updates.loss_record(stats))
        readings = train.gather(capture.times)
        pair.time_check(readings, stats["seconds"])
        clock.append(readings)
        compact = {
            k: stats[k]
            for k in (
                "allocated_gib",
                "reserved_gib",
                "board_gib",
                "mean_board_fraction",
                "peak_board_fraction",
                "seconds",
                "throughput",
            )
        }
        check_metrics(compact)
        metrics.append(train.consensus(compact))
        if proof:
            require(stats["grad"] > 1, "expected active clipping")
            records.append(
                train.consensus({k: result[k] for k in ("pre_clip", "post", "loss")})
            )
        elif len(scores) <= 2:
            require(
                scores[-1] == proofs[0]["scores"][len(scores) - 1],
                "timing left qualified trajectory",
            )
        if step == BEGIN + 2:
            at_two = (
                records[-1]["post"]
                if proof
                else train.consensus(local_check(lambda: state(model, opt, step, True)))
            )
            require(
                proof or at_two == proofs[0]["final"],
                "post-update state left the qualified trajectory",
            )
    final = (
        records[-1]["post"]
        if proof
        else train.consensus(local_check(lambda: state(model, opt, updates.END, True)))
    )
    local_check(budget)
    train.consensus(local_check(code))
    require(code() == attempt.reviewed_code, "changed comparison code")
    return dict(
        attempt=asdict(attempt),
        mode=mode,
        schedule=schedule,
        losses=losses,
        origin=origin,
        proof=certificate,
        nonce=digest(train.gather(secrets.token_hex(16))),
        begin=min(train.gather(begin)),
        end=max(train.gather(time.monotonic())),
        scores=scores,
        initial=initial,
        final=final,
        at_two=at_two,
        metrics=metrics,
        clock=clock,
        checks=records,
    )


def comparison(proofs, timings, periodic):
    """Private paired timing plus independent per-device samples. No automatic promotion."""
    cert = group(proofs, "proof")
    receipt = group(timings, "timed", cert)
    require(
        len(periodic) == 8
        and timings[0]["origin"] == proofs[0]["origin"]
        and timings[0]["at_two"] == proofs[0]["final"]
        and timings[0]["attempt"]["deadline"] == proofs[0]["attempt"]["deadline"]
        and timings[0]["begin"] > proofs[-1]["end"]
        and timings[0]["attempt"]["allocation"] == proofs[0]["attempt"]["allocation"]
        and timings[0]["scores"][:2] == proofs[0]["scores"]
        and not ({r["nonce"] for r in proofs} & {r["nonce"] for r in timings}),
        "changed hardware, timing order, proof or data",
    )
    durations = np.zeros((2, 4, 100))
    diagnostics = []
    for i, r in enumerate(timings):
        rows = r["metrics"]
        monitor = periodic[i]
        require(
            monitor["clock_id"] == r["origin"]["clock_id"]
            and monitor["attempt"] == r["attempt"],
            "unmatched monitor origin or treatment",
        )
        durations[i // 4, MODES.index(pair.ORDER[i])] = [
            v["seconds"] for v in rows[20:]
        ]
        diagnostics.append(
            dict(
                mode=pair.ORDER[i],
                position=i,
                warmup=sum(v["seconds"] for v in rows[:20]),
                worker_seconds=r["end"] - r["begin"],
                maximum={
                    key: max(v[key] for v in rows)
                    for key in (
                        "allocated_gib",
                        "reserved_gib",
                        "board_gib",
                        "peak_board_fraction",
                    )
                },
                monitor=pair.telemetry(
                    r["clock"][20:], r["origin"]["boards"], monitor["samples"]
                ),
            )
        )
    return dict(
        proof_receipt=cert,
        monitor_receipt=digest([receipt, periodic]),
        timing_receipt=receipt,
        hardware=timings[0]["origin"]["hardware"],
        history_match=digest(timings[0]["losses"]) == original()["all"]["losses"],
        treatments=diagnostics,
        synchronized_updates=pair.summarize(durations),
        credited_hours=0,
        requires_external_accounting=True,
    )
