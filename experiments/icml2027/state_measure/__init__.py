"""Offline paired full-update accounting for the fixed-width student candidate."""

from collections import Counter
import math
from statistics import mean

from state_trace import SAMPLE_VALUES, _digest as digest, _shape
from stream_outer.geometry import check as geometry
from vocab_qualify.protocol import check, pin
from vocab_qualify.verify import bootstrap, hardware
from width_checks import INVENTORY, LOSSES, WORLD, _geometry, _number, _same

TEACHER = "ed09f4eb31e1fe0490e01094bb3aa9702f1280c7fe48bdcd06ee869d1786b5d2"
SIDECAR = "ac335c824233735d76f0e307f69e4b24fb03c9c874679cbc8853dc8ea87d0195"
MODES = ("native", "state_device")
START = {131072: 10882, 262144: 11394, 524288: 11650}
SCALARS = sorted(LOSSES | {"background"})
PARAMS, TRAINABLE, FROZEN = 200_693_443, 200_527_043, 199_635_840
# FP32 parameters, teacher, gradients and both moments. Excludes counters and buffers.
LIVE_FLOOR = 4 * (PARAMS + FROZEN + 3 * TRAINABLE)
EVENTS = [("probe", 1), ("probe", 2), ("credit", 1), ("trace", 2)] + [
    ("credit", i) for i in range(2, 121)
]


def spec(arm, width):
    """Expected observed settings. Worker receipts must obtain these from the live objects."""
    geometry("200m", width, 4096, 16, 256)
    check(arm in ("P1", "P2", "D1", "D2") and width in START, "unregistered student or width")
    start = START[width]
    _, first, n, tokens = _geometry(start, start + 120)
    check(first == start + 1 and n == width and _shape(start)["tokens"] == tokens, "schedule")
    return dict(
        version="state-measure-v1",
        arm=arm,
        width=width,
        start=start,
        seed=42,
        batch=16,
        world=WORLD,
        warmup=20,
        timed=100,
        segment=4096,
        group=16,
        tile=256,
        model="200m",
        params=PARAMS,
        trainable=TRAINABLE,
        d_model=640,
        latent=160,
        vocab=[248320, 248070, 256],
        decoder="ar",
        query="fixed",
        rounds=int(arm[1]),
        retrieval="lexical",
        alignment=True,
        copy_dim=64,
        block=32,
        page=16,
        teacher_frozen=True,
        answer_norm=True,
        answer_weight=0.05,
        state_weight=0.01,
        router_weight=0.0,
        gradient_as_bucket_view=True,
        find_unused_parameters=True,
        dynamics="ddim" if arm[0] == "D" else "residual",
        teacher=TEACHER,
        teacher_receipt=SIDECAR,
        teacher_params=FROZEN,
        inventory=INVENTORY,
        bucket_mib=64,
        packed=None,
        master="fp32",
        autocast="bf16",
        cache=False,
        optimizer="fused AdamW",
        decay=[0.0, 0.1],
        betas=[0.9, 0.95],
        clip=1.0,
        sample_values=SAMPLE_VALUES,
        gradient_values=235 * 16 + 2,
        default_stream=True,
        native_bf16=True,
        allocator_fraction=0.947,
    )


def _fields(record, names):
    check(type(record) is dict and set(record) == set(names.split()), "unexpected record fields")


def _state(value, step, gradients):
    _fields(value, "step parameter_tensors model groups moments gradients")
    check(
        _same([value["step"], value["parameter_tensors"]], [step, 237])
        and all(pin(value[k]) for k in ("model", "groups", "moments"))
        and (pin(value["gradients"]) if gradients else value["gradients"] is None),
        "invalid state or AdamW cursor",
    )


def _plan(plan):
    _fields(plan, "kind order identity initial sampler")
    check(plan["kind"] in ("synthetic", "worker") and pin(plan["sampler"]), "unwitnessed inputs")
    check(plan["order"] in (list(MODES), list(reversed(MODES))), "missing paired modes")
    identity = plan["identity"]
    pins = "allocation release software recipe config checkpoint teacher_state review"
    _fields(identity, "spec devices " + pins)
    check(all(pin(identity[k]) for k in pins.split()), "missing external binding")
    hardware(identity["devices"])
    check(all(_same(d["cc"], [9, 0]) for d in identity["devices"]), "SM90 required")
    prefix = "mock H100" if plan["kind"] == "synthetic" else "NVIDIA H100"
    check(all(d["device"].startswith(prefix) for d in identity["devices"]), "hardware receipt type")
    c = identity["spec"]
    check(_same(c, spec(c["arm"], c["width"])), "unregistered contract")
    _state(plan["initial"], c["start"], False)
    return c


def _memory(rank, total):
    mem = rank["memory"]
    keys = "allocated active reserved current used"
    _fields(mem, keys + " busy")
    allocated, active, reserved, current, used = (mem[k] for k in keys.split())
    busy = mem["busy"]
    check(
        all(type(mem[k]) is int for k in keys.split())
        and LIVE_FLOOR <= allocated <= active <= reserved <= total
        and current <= reserved
        and LIVE_FLOOR <= current <= used <= total
        and (busy is None or (_number(busy) and 0 <= busy <= 1)),
        "invalid active or resident memory",
    )
    board = reserved + max(0, used - current)
    return (
        allocated,
        active,
        reserved,
        reserved / total,
        board,
        board / total,
        total - board,
        used / total,
        busy,
    )


def _rank(worker, rank, device, step, n, mode, boundary):
    _fields(worker, "rank uuid seconds memory labels inputs work candidate sample")
    check(
        type(worker["rank"]) is int
        and worker["rank"] == rank
        and worker["uuid"] == device["uuid"]
        and _number(worker["seconds"])
        and worker["seconds"] > 0
        and pin(worker["inputs"])
        and (pin(worker["sample"]) if boundary else worker["sample"] is None),
        "rank, device, sample or time mismatch",
    )
    labels = worker["labels"]
    check(
        type(labels) is list
        and len(labels) == 2
        and all(type(x) is int and (x == 0 or 16 <= x <= 16 * 22) for x in labels),
        "invalid linked targets",
    )
    # build.py puts all 16 answers in the last 2048 positions. Only the
    # final segment is nonempty, and it may need more than one 256 tile.
    empty = sum(x > 0 for x in labels) * (n // 4096 - 1)
    tiles = sum(((x or n) + 255) // 256 for x in labels)
    targets = sum(x or n for x in labels)
    members = [rank, rank + WORLD]
    expected = dict(
        members=members,
        seeds=[42 + 64 * step + i for i in members],
        sync=[False, True],
        teacher_positions=2 * n,
        ce_targets=targets,
        nonempty_tiles=tiles,
        empty_tiles=empty,
    )
    check(_same(worker["work"], expected), "ordered rows or forward work mismatch")
    counters = None
    if mode == "state_device":
        counters = dict(
            casts=2,
            backward=2,
            forward=tiles + empty,
            replay=tiles + empty,
            projections=2 * targets,
            derivatives=tiles,
            empty=empty,
            empty_replay=empty,
        )
    check(_same(worker["candidate"], counters), "missing or incorrect candidate treatment")
    return _memory(worker, device["memory"])


def _event(row, kind, offset, identity, mode):
    _fields(
        row,
        "kind width batch packed step tokens packet begin lr scores answer_count seconds throughput elapsed_ns workers state",
    )
    c = identity["spec"]
    n, step = c["width"], c["start"] + offset
    size = (1 << 27) // (16 * n)
    packet = step - (offset - 1) % size
    tokens = _shape(step)["tokens"]
    address = [step, tokens, packet, (step - packet) * 16]
    t = (tokens - 64 * 524288) / (10**10 - 64 * 524288)
    check(
        row["kind"] == kind
        and _same([row["width"], row["batch"], row["packed"]], [n, 16, None])
        and _same([row[k] for k in ("step", "tokens", "packet", "begin")], address)
        and _number(row["lr"])
        and math.isclose(row["lr"], 0.0003 * (0.55 + 0.45 * math.cos(math.pi * t)), rel_tol=1e-12),
        "wrong sampler or optimizer schedule",
    )
    s = row["scores"]
    check(
        type(s) is dict
        and sorted(s) == SCALARS
        and all(_number(v) and 0 <= v < 2**128 for v in s.values())
        and s["router"] == 0
        and s["background"] <= 1
        and s["grad"] > 0
        and math.isclose(
            s["objective"],
            0.95 * s["denoise"] + 0.05 * s["answers"] + 0.01 * s["state_loss"],
            rel_tol=1e-12,
        ),
        "incorrect global loss",
    )
    boundary = offset in (1, 2, 120)
    if boundary:
        _state(row["state"], step, True)
    else:
        check(row["state"] is None, "unexpected boundary")
    workers = row["workers"]
    check(type(workers) is list and len(workers) == WORLD, "missing rank evidence")
    memory = [
        _rank(w, i, identity["devices"][i], step, n, mode, boundary) for i, w in enumerate(workers)
    ]
    labels = [x for w in workers for x in w["labels"] if x]
    # Only math slots (13..16 out of 20) can differ from 16 four-token spans.
    maths = sum(13 <= (4 * (step - 1) + j) % 20 < 17 for j in range(4))
    check(
        len(labels) == 4
        and sum(x != 64 for x in labels) <= maths
        and type(row["answer_count"]) is int
        and row["answer_count"] == sum(labels),
        "wrong global answer denominator",
    )
    check(
        _number(row["seconds"])
        and row["seconds"] == max(w["seconds"] for w in workers)
        and _number(row["throughput"])
        and math.isclose(row["throughput"] * row["seconds"], 16 * n, rel_tol=1e-10),
        "wrong synchronized position rate",
    )
    address.append([[w["inputs"], w["labels"]] for w in workers])
    return address, memory


def _work(rows, n):
    counts = Counter()
    for row in rows:
        for w in row["workers"]:
            for k in ("teacher_positions", "ce_targets", "empty_tiles", "nonempty_tiles"):
                counts[k] += w["work"][k]
    return dict(
        updates=len(rows),
        positions=16 * n * len(rows),
        plain_targets=12 * n * len(rows),
        answer_targets=sum(r["answer_count"] for r in rows),
        **counts,
    )


def _peaks(memory):
    alloc, active, reserved, cap, peak, board, free, used, busy = zip(*memory, strict=True)
    present = [x for x in busy if x is not None]
    return dict(
        allocated_peak_bytes=max(alloc),
        active_peak_bytes=max(active),
        reserved_peak_bytes=max(reserved),
        max_reserved_fraction=max(cap),
        peak_board_estimate_bytes=max(peak),
        peak_board_fraction=max(board),
        minimum_headroom_bytes=min(free),
        mean_end_board_fraction=mean(used),
        busy_rank_samples=len(present),
        rank_samples=len(busy),
        mean_busy_fraction=mean(present) if len(present) == len(busy) else None,
    )


def _differences(pairs):
    values = {k: 0.0 for k in SCALARS}
    tolerance = 0.0
    mismatch = Counter()
    for a, b in pairs:
        check(a["lr"] == b["lr"], "different learning rates")
        for k in values:
            x, y = a["scores"][k], b["scores"][k]
            values[k] = max(values[k], abs(x - y))
            tolerance = max(tolerance, abs(x - y) / max(1e-5, 0.002 * max(abs(x), abs(y))))
        mismatch["scores"] += not _same(a["scores"], b["scores"])
        if a["state"] is not None:
            for key in ("model", "groups", "moments", "gradients"):
                mismatch[key] += a["state"][key] != b["state"][key]
            mismatch["rank_samples"] += sum(
                x["sample"] != y["sample"] for x, y in zip(a["workers"], b["workers"], strict=True)
            )
    return dict(
        exact=not any(mismatch.values()),
        mismatches=dict(mismatch),
        max_abs=values,
        max_scalar_tolerance_fraction=tolerance,
    )


def _audit(record, plan, mode):
    _fields(
        record,
        "plan mode identity initial reset loaded snapshot teacher_after events start_ns end_ns duration_ns",
    )
    identity = plan["identity"]
    check(
        record["plan"] == digest(plan)
        and record["mode"] == mode
        and _same(record["loaded"], [identity["checkpoint"]] * 2)
        and _same(record["identity"], identity)
        and record["teacher_after"] == identity["teacher_state"]
        and _same(record["initial"], plan["initial"])
        and _same(record["reset"], plan["initial"]),
        "different allocation, checkpoint, teacher or treatment",
    )
    start, end, duration = (record[k] for k in ("start_ns", "end_ns", "duration_ns"))
    check(
        all(type(x) is int and 0 < x < 2**63 for x in (start, end, duration))
        and end > start
        and abs(end - start - duration) < 2 * 10**9,
        "invalid worker clocks",
    )
    events = record["events"]
    check(type(events) is list and len(events) == len(EVENTS), "missing updates or probes")
    addresses, memory, credits = [], [], []
    previous = 0
    for row, (kind, offset) in zip(events, EVENTS, strict=True):
        address, ranks = _event(row, kind, offset, identity, mode)
        elapsed = row["elapsed_ns"]
        check(
            type(elapsed) is int
            and previous < elapsed <= duration
            and elapsed - previous + 1 >= row["seconds"] * 1e9,
            "insufficient trainer time",
        )
        previous = elapsed
        if kind == "credit":
            addresses.append(address)
            credits.append(row)
        memory.extend(ranks)
    check(
        digest(addresses) == plan["sampler"]
        and len({p[0] for a in addresses for p in a[-1]}) == 120 * WORLD,
        "wrong inputs or repeated addresses",
    )
    repeats = [(events[i], credits[offset - 1]) for i, offset in ((0, 1), (1, 2), (3, 2))]
    for a, b in repeats:
        check(
            [(w["inputs"], w["labels"]) for w in a["workers"]]
            == [(w["inputs"], w["labels"]) for w in b["workers"]],
            "replay changed inputs",
        )
    checkpoint = record["snapshot"]
    _fields(checkpoint, "saved loaded restored")
    check(
        pin(checkpoint["saved"])
        and checkpoint["saved"] == checkpoint["loaded"]
        and checkpoint["saved"] != identity["checkpoint"]
        and _same(checkpoint["restored"], dict(credits[0]["state"], gradients=None))
        and all(
            len({plan["initial"][k], *(credits[i]["state"][k] for i in (0, 1, -1))}) == 4
            for k in ("model", "moments")
        ),
        "stale or mismatched checkpoint",
    )
    n = identity["spec"]["width"]
    measured = credits[20:]
    work = _work(measured, n)
    seconds = sum(r["seconds"] for r in measured)
    wall = (measured[-1]["elapsed_ns"] - credits[19]["elapsed_ns"]) / 1e9
    peaks = _peaks(memory)
    timing = dict(
        timed_update_seconds=seconds,
        timed_window_seconds=wall,
        positions_per_second=work["positions"] / seconds,
        ce_targets_per_second=work["ce_targets"] / seconds,
        window_positions_per_second=work["positions"] / wall,
        worker_h100_hours=duration * WORLD / 3.6e12,
        all_update_seconds=sum(r["seconds"] for r in events),
        discarded_update_seconds=sum(a["seconds"] for a, _ in repeats),
        memory_all_updates=peaks,
        memory_timed=_peaks(memory[-100 * WORLD :]),
        below_memory_limits=peaks["peak_board_fraction"] < 0.968
        and peaks["max_reserved_fraction"] <= 0.947,
        restart=_differences(repeats[:2]),
        trace_replay=_differences(repeats[2:]),
    )
    return credits, timing


def compare(plan, first, second, *, pins):
    """Compare one chronological pair against three independently witnessed canonical SHA256s."""
    try:
        check(tuple(pins) == tuple(map(digest, (plan, first, second))), "wrong witness")
        c = _plan(plan)
        pair = {m: _audit(r, plan, m) for m, r in zip(plan["order"], (first, second), strict=True)}
        check(
            max(first["end_ns"], first["start_ns"] + first["duration_ns"]) <= second["start_ns"],
            "overlapping worker windows",
        )
        check(
            first["snapshot"]["saved"] != second["snapshot"]["saved"],
            "snapshot metadata must identify one mode",
        )
        (a, left), (b, right) = (pair[k] for k in MODES)
        drift = _differences(zip(a, b, strict=True))
        x, y = ([r["seconds"] for r in rows[20:]] for rows in (a, b))
        n = c["width"]
        return dict(
            kind=plan["kind"],
            arm=c["arm"],
            width=n,
            first=first["mode"],
            warmup=20,
            timed=100,
            native=left,
            state_device=right,
            cross_mode=drift,
            paired_worker_h100_hours=left["worker_h100_hours"] + right["worker_h100_hours"],
            work_per_mode=dict(
                timed=_work(a[20:], n), credited=_work(a, n), discarded=_work([a[0], a[1], a[1]], n)
            ),
            positions_per_second_ratio=sum(x) / sum(y),
            window_rate_ratio=left["timed_window_seconds"] / right["timed_window_seconds"],
            active_peak_change_bytes=right["memory_all_updates"]["active_peak_bytes"]
            - left["memory_all_updates"]["active_peak_bytes"],
            paired_block_interval95=[1 + v for v in bootstrap(x, y, 20271229)],
            observed_exact=drift["exact"]
            and all(d[k]["exact"] for d in (left, right) for k in ("restart", "trace_replay")),
            approved=False,
        )
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError("malformed state measurement") from error
