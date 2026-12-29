"""Recompute a pinned aggregate on CPU. No torch import or scheduling interface."""

from pathlib import Path
import json
import math
import random
from . import protocol as p
from .protocol import check

ERRORS = (
    "deadline",
    "oom",
    "runtime",
    "nonfinite",
    "shape",
    "native_drift",
    "candidate_drift",
    "board_limit",
    "memory_regression",
    "inactive_copy",
)


def integer(x):
    return type(x) is int and x > 0


def hardware(workers):
    check(type(workers) is list and len(workers) == p.WORLD, "incomplete worker set")
    ids = set()
    for rank, w in enumerate(workers):
        check(
            set(w)
            == {
                "rank",
                "device",
                "memory",
                "cc",
                "uuid",
                "node",
                "torch",
                "cuda",
                "triton",
                "bf16_reduced",
                "tf32",
            }
            and type(w["rank"]) is int
            and w["rank"] == rank
            and all(
                type(w[k]) is str and 0 < len(w[k]) <= 120
                for k in ("device", "torch", "cuda", "triton")
            )
            and "H100" in w["device"]
            and "MIG" not in w["device"]
            and w["cc"] == [9, 0]
            and integer(w["memory"])
            and 75 << 30 <= w["memory"] <= 81 << 30
            and p.pin(w["uuid"])
            and p.pin(w["node"])
            and all(type(w[k]) is bool for k in ("bf16_reduced", "tf32")),
            "unqualified H100",
        )
        check(
            all(v == workers[0][k] for k, v in w.items() if k not in ("rank", "uuid", "memory")),
            "mixed hardware or software",
        )
        ids.add(w["uuid"])
    check(len(ids) == p.WORLD, "duplicate GPU")


def safety(case, rows):
    check(type(rows) is list and len(rows) == p.WORLD, "missing safety rank")
    for rank, record in enumerate(rows):
        lay = p.layouts(case, rank)
        expected = dict(
            rank=rank,
            seed=lay["seed"],
            counts=p.counts(case, rank),
            pointer=None if case[0] == "scores" else p.pointer_counts(lay["rows"], rank),
            comparisons=len(p.TILES) + 1,
            bit_mismatches=0,
            nonfinite=0,
        )
        check(p.encoded(record) == p.encoded(expected), "unverified parity evidence")


def memory(layout, workers, cell):
    """Reconstruct isolated peaks and every per-rank projection replay count."""
    tag, b, c, tile = layout
    check(
        set(cell) == {"layout", "records"}
        and cell["layout"] == list(layout)
        and len(cell["records"]) == p.WORLD,
        "memory sweep order",
    )
    peaks = []
    regressions = []
    for rank, (pair, w) in enumerate(zip(cell["records"], workers, strict=True)):
        n = p.rank_rows(rank)
        check(set(pair) == {"baseline", "candidate"}, "missing memory arm")
        values = []
        for side, keep in (("baseline", b), ("candidate", c)):
            item = pair[side]
            original = side == "baseline"
            size = keep * p.CHUNK * p.VOCAB * (4 if original else 2)
            check(
                set(item) == {"calls", "allocated", "reserved", "external"}
                and item["calls"] == p.calls(n, keep, original=original)
                and integer(item["allocated"])
                and integer(item["reserved"])
                and size
                <= item["allocated"]
                <= item["reserved"]
                <= int(w["memory"] * p.ALLOCATOR_FRACTION)
                and type(item["external"]) is list
                and len(item["external"]) == 2
                and all(type(x) is int and 0 <= x <= w["memory"] for x in item["external"]),
                "inconsistent allocator or replay observation",
            )
            board = (max(item["external"]) + item["reserved"]) / w["memory"]
            check(board < p.BOARD, "board safety limit")
            values.append((item["allocated"], item["reserved"], board))
        # Compare isolated live and allocator peaks, without attributing changes
        # in external allocations to the operator.
        if any(values[1][i] > values[0][i] for i in (0, 1)):
            regressions.append(rank)
        peaks.append(values)
    out = dict(
        layout=tag, tile=tile, no_memory_regression=not regressions, regressed_ranks=regressions
    )
    for i, (side, keep) in enumerate((("baseline", b), ("candidate", c))):
        alloc, res, board = map(max, zip(*(row[i] for row in peaks), strict=True))
        saved = p.WORLD * keep * p.CHUNK
        replay = p.TARGETS - saved
        out[side] = dict(
            peak_allocated=alloc,
            peak_reserved=res,
            board_fraction=board,
            retained_targets=saved,
            replayed_targets=replay,
            vocabulary_matrix_flops=2 * p.VOCAB * 256 * (3 * p.TARGETS + replay),
        )
    return out


def bootstrap(a, b, seed):
    """Paired whole blocks with replacement, using wall-time rank maxima."""
    check(len(a) == len(b) == p.PAIRS and len(a) % p.BLOCK == 0, "incomplete paired timings")
    blocks = [(sum(a[k : k + p.BLOCK]), sum(b[k : k + p.BLOCK])) for k in range(0, len(a), p.BLOCK)]
    rng = random.Random(seed)
    trials = []
    for _ in range(p.RESAMPLES):
        sa = sb = 0
        for _ in blocks:
            x, y = blocks[rng.randrange(len(blocks))]
            sa += x
            sb += y
        trials.append(sa / sb - 1)
    trials.sort()
    return [trials[math.floor(0.025 * len(trials))], trials[math.ceil(0.975 * len(trials)) - 1]]


def timing(index, cell):
    check(
        set(cell) == {"layout", "pairs"}
        and cell["layout"] == list(p.TIMINGS[index])
        and type(cell["pairs"]) is list
        and len(cell["pairs"]) == p.WARMUP + p.PAIRS,
        "incomplete timing sweep",
    )
    maximum = []
    spent = 0
    for i, (first, rows) in enumerate(cell["pairs"]):
        check(
            type(first) is int
            and first == i % 2
            and type(rows) is list
            and len(rows) == p.WORLD
            and all(len(row) == 4 and all(integer(x) for x in row) for row in rows),
            "unpaired timing sample",
        )
        # Events are recorded inside the synchronized host interval. Allow
        # one microsecond plus 0.1% for event quantization and clock skew.
        for row in rows:
            for offset in (0, 2):
                wall, stream = row[offset : offset + 2]
                check(stream <= wall + 1000 + wall // 1000, "CUDA interval exceeds wall time")
        values = list(map(max, zip(*rows, strict=True)))
        spent += values[0] + values[2]
        if i >= p.WARMUP:
            maximum.append(values)
    base, base_cuda, candidate, candidate_cuda = zip(*maximum, strict=True)
    avg = lambda xs: sum(xs) / p.PAIRS / 1e6
    return (
        dict(
            baseline_wall_ms=avg(base),
            candidate_wall_ms=avg(candidate),
            baseline_stream_ms=avg(base_cuda),
            candidate_stream_ms=avg(candidate_cuda),
            speedup=sum(base) / sum(candidate) - 1,
            paired_95_interval=bootstrap(base, candidate, 101979 + index),
        ),
        spent,
    )


def assess(trace, mode, release_sha256):
    check(
        set(trace)
        == {"source", "manifest", "workers", "safety", "memory", "timing", "elapsed_ns", "failure"},
        "trace shape",
    )
    identity = p.source(mode, release_sha256, trace["manifest"])
    check(trace["source"] == identity, "source mismatch")
    hardware(trace["workers"])
    check(
        mode != "fused_anchor" or trace["workers"][0]["triton"] != "unavailable", "missing Triton"
    )
    elapsed = trace["elapsed_ns"]
    check(integer(elapsed) and elapsed <= p.CAP * 10**9, "invalid worker duration")
    checks, measured, times = trace["safety"], trace["memory"], trace["timing"]
    check(
        all(type(x) is list for x in (checks, measured, times))
        and len(checks) <= len(p.CASES)
        and len(measured) <= len(p.TIMINGS)
        and len(times) <= len(p.TIMINGS)
        and (not measured or len(checks) == len(p.CASES))
        and (not times or len(measured) == len(p.TIMINGS)),
        "phase ordering",
    )
    for i, item in enumerate(checks):
        check(set(item) == {"case", "records"} and item["case"] == list(p.CASES[i]), "safety order")
        safety(p.CASES[i], item["records"])
    cells = [memory(p.TIMINGS[i], trace["workers"], m) for i, m in enumerate(measured)]
    bad = [i for i, m in enumerate(cells) if not m["no_memory_regression"]]
    failure = trace["failure"]
    if failure is not None:
        check(
            set(failure) == {"reason", "ranks"}
            and failure["reason"] in ERRORS
            and failure["ranks"]
            and failure["ranks"] == sorted(set(failure["ranks"]))
            and all(type(r) is int and 0 <= r < p.WORLD for r in failure["ranks"]),
            "invalid failure report",
        )
    else:
        check(
            len(times) == len(p.TIMINGS) and elapsed < p.SOFT * 10**9,
            "incomplete operator evidence",
        )
    if bad:
        check(
            bad == [len(measured) - 1]
            and not times
            and failure is not None
            and failure["reason"] == "memory_regression"
            and failure["ranks"] == cells[bad[0]]["regressed_ranks"],
            "unsafe measurement",
        )
    else:
        check(
            failure is None or failure["reason"] != "memory_regression",
            "unwitnessed memory regression",
        )
    spent = 0
    for i, t in enumerate(times):
        cells[i]["timing"], ns = timing(i, t)
        spent += ns
    check(spent <= elapsed, "timing exceeds bounded run")
    incomplete = None
    if failure is not None:
        if len(checks) < len(p.CASES):
            incomplete = dict(stage="parity", case=list(p.CASES[len(checks)]))
        elif bad or len(measured) < len(p.TIMINGS):
            incomplete = dict(
                stage="memory", case=list(p.TIMINGS[bad[0] if bad else len(measured)])
            )
        elif len(times) < len(p.TIMINGS):
            incomplete = dict(stage="timing", case=list(p.TIMINGS[len(times)]))
        else:
            incomplete = dict(stage="finalization")
    return dict(
        **identity,
        device=trace["workers"][0]["device"],
        world=p.WORLD,
        incomplete_at=incomplete,
        stack={
            k: trace["workers"][0][k] for k in ("torch", "cuda", "triton", "bf16_reduced", "tf32")
        },
        seconds=elapsed / 1e9,
        passed=failure is None,
        scope="synthetic_operator_only",
        failure=failure,
        exact_cases_per_rank=len(checks),
        measured_cells=len(times),
        cells=cells,
        training_authorized=False,
        full_update_verified=False,
        dram_bytes=None,
        tensor_core_activity=None,
        ce_kernel_ms=None,
    )


def directory(out):
    root = Path(out)
    check(
        root.is_absolute()
        and root == root.resolve()
        and not root.is_relative_to(p.ROOT)
        and root.is_dir()
        and (root.stat().st_mode & 0o077) == 0,
        "private output required",
    )
    return root


def write(root, name, item):
    raw = p.encoded(item)
    check(0 < len(raw) <= p.TRACE_MAX, "receipt length")
    with (root / name).open("xb") as handle:
        handle.write(raw)
    return p.sha(raw)


def read(root, name, pin):
    file = root / name
    check(
        p.pin(pin)
        and file.resolve() == file
        and file.is_file()
        and 0 < file.stat().st_size <= p.TRACE_MAX,
        "missing external pin or record",
    )
    raw = file.read_bytes()
    check(p.sha(raw) == pin, "record changed")
    parsed = json.loads(raw)
    check(p.encoded(parsed) == raw, "noncanonical receipt")
    return parsed


def publish(out, trace, mode, release_sha256):
    root = directory(out)
    aggregate = assess(trace, mode, release_sha256)
    key = write(root, "trace.json", trace)
    return write(root, "complete.json", dict(trace_sha256=key, aggregate=aggregate))


def replay(out, *, expected, release_sha256, mode):
    root = directory(out)
    stamp = read(root, "complete.json", expected)
    check(set(stamp) == {"trace_sha256", "aggregate"}, "receipt fields")
    trace = read(root, "trace.json", stamp["trace_sha256"])
    result = assess(trace, mode, release_sha256)
    check(p.encoded(result) == p.encoded(stamp["aggregate"]), "aggregate reconstruction")
    return dict(**result, verified=True, complete_sha256=expected)
