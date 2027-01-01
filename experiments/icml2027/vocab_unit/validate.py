"""Standard-library verification of aggregate-only observations."""

from hashlib import sha256
import json
from pathlib import Path

DESIGN = "9da6048302d3196597acf4dd8e8e7762b92fcdd29f1158ab34fb617b1e5dd313"
ARMS = ("native", "scratch")
WARMUP, PAIRS = 4, 16
COUNTS = ("faster", "tied", "slower")
TIMES = ("forward_ns", "backward_ns", "wall_ns")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _json(x):
    return json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":"))


def protocol(kind):
    require(kind in ("cpu", "h100"), "unknown device")
    cpu = kind == "cpu"
    d, e, v, full = (32, 16, 96, 100) if cpu else (640, 256, 248070, 248320)
    return dict(
        version="vocab-unit-v1",
        design=DESIGN,
        device=kind,
        policy="cpu-mirror" if cpu else "strict-d2-v1",
        clock="host" if cpu else "cuda-events-and-host",
        generated=True,
        training_credit=False,
        approved=False,
        warmup=WARMUP,
        pairs=PAIRS,
        dimensions=dict(hidden=d, alignment=32, embed=e, vocab=v, padded=full),
        segment=dict(
            rows=4096, tile=256, forward=16, replay=16, derivatives=16, casts=1,
            logit_bf16_bytes=256 * v * 2,
            scratch_bytes=2 * 256 * v * 4,
            padded_fp32_gradient_bytes=16 * full * e * 4,
        ),
    )


def combine(groups):
    """Add disjoint records. Ratios use the summed synchronized host times."""
    totals = {k: sum(g[k] for g in groups) for k in COUNTS}
    for name in ARMS:
        totals[name] = {k: sum(g[name][k] for g in groups) for k in TIMES}
    totals["native_over_scratch"] = totals["native"]["wall_ns"] / totals["scratch"]["wall_ns"]
    return totals


def _fields(obj, names):
    require(type(obj) is dict and set(obj) == set(names), "wrong aggregate fields")


def _group(record, n, cpu):
    _fields(record, (*ARMS, *COUNTS, "native_over_scratch"))
    require(
        all(type(record[k]) is int and 0 <= record[k] <= n for k in COUNTS)
        and sum(record[k] for k in COUNTS) == n,
        "wrong order coverage",
    )
    for name in ARMS:
        clock = record[name]
        _fields(clock, TIMES)
        require(
            all(type(x) is int and 0 < x < 2**63 for x in clock.values()),
            "invalid clock",
        )
        if cpu:
            require(clock["forward_ns"] + clock["backward_ns"] == clock["wall_ns"], "clock sum")
    diff = record["native"]["wall_ns"] - record["scratch"]["wall_ns"]
    require(
        (record["faster"] or diff <= -record["slower"])
        and (record["slower"] or diff >= record["faster"])
        and _json(record) == _json(combine([record])),
        "inconsistent wins or ratio",
    )


def _design():
    # Worker inventories carry JSON, Python and shell files only. Verify the
    # byte-identical protocol there too. In a checkout also check the Markdown.
    root = Path(__file__).parent
    text = json.loads((root / "design.json").read_bytes())
    require(type(text) is list and all(type(t) is str for t in text), "design lines")
    data = "".join(text).encode()
    original = root / "DESIGN.md"
    return (sha256(data).hexdigest() == DESIGN
            and (not original.exists() or original.read_bytes() == data))


def verify(report):
    """Accept only a complete aggregate. This cannot authenticate a worker or its clocks."""
    _fields(report, ("protocol", "checks", "orders", "all", "memory"))
    info = report["protocol"]
    require(type(info) is dict, "protocol")
    kind = info.get("device")
    require(
        _json(info) == _json(protocol(kind))
        and _design(),
        "design or geometry drift",
    )
    expected = dict(
        signed_targets=[0, 64, 256], checkpoint_targets=[0, 64, 256], adam_steps=2,
        restored_after=1, repeated_segment=True, exact_pairs=WARMUP + PAIRS,
        finite=True, owned=True, unchanged=True, scratch_clear=True,
    )
    require(_json(report["checks"]) == _json(expected), "missing exact controls")
    cpu = kind == "cpu"
    orders = report["orders"]
    _fields(orders, ARMS)
    for group in orders.values():
        _group(group, PAIRS // 2, cpu)
    _group(report["all"], PAIRS, cpu)
    require(_json(report["all"]) == _json(combine(list(orders.values()))), "wrong totals")
    memory = report["memory"]
    if cpu:
        require(memory is None, "CPU has no board observation")
    else:
        _fields(memory, ("allocated", "active", "reserved", "current", "used", "capacity", "board"))
        require(all(type(v) is int and 0 < v < 2**63 for v in memory.values()), "memory type")
        a, b, r = memory["allocated"], memory["active"], memory["reserved"]
        used, cap, current = memory["used"], memory["capacity"], memory["current"]
        require(
            a >= info["segment"]["scratch_bytes"] and a <= b <= r <= cap
            and current <= r and used <= cap
            and memory["board"] == r + max(0, used - current)
            and 1000 * r <= 947 * cap and 1000 * memory["board"] < 968 * cap,
            "memory evidence outside limits",
        )
    return report
