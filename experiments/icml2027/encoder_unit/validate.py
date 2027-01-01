"""Offline arithmetic and cross-card consistency. The caller authenticates the records."""

from math import fsum, isfinite
from re import fullmatch
from statistics import median

from decoder_unit.validate import policy

VERSION = "encoder-unit-v1"
CPU, GPU = "cpu_mirror", "cuda_graph"
RANKS = (0, 2, 4, 6)
PATHS = ("native", "cast", "staged", "captured")
CLOCKS = ("wall_ms", "event_ms")
SETUP = ("fixture", "staged", "captured", "initial", "final", "close")
MEMORY = ("peak_allocated_bytes", "peak_reserved_bytes", "live_allocated_bytes",
          "live_reserved_bytes")
DATA = "47725158446f985f2481a2ca91d0c854615da2d0a557fbe9d62495db1287a035"
TEACHER = "ce631749e26245a2f58904a79bf7d094d07d60accb29d45d1fc1c648cd284c7f"
FLAGS = ("frozen", "inputs_unchanged", "distinct_storage", "rng_unchanged",
         "references_unchanged", "sessions_closed")


def require(ok, message="invalid encoder unit evidence"):
    if not ok:
        raise ValueError(message)


def keys(obj, names):
    require(type(obj) is dict and obj.keys() == set(names))


def same(got, expected):
    require(type(got) is type(expected))
    if type(expected) is dict:
        keys(got, expected)
        for k, value in expected.items():
            same(got[k], value)
    elif type(expected) is list:
        require(len(got) == len(expected))
        for x, y in zip(got, expected):
            same(x, y)
    else:
        require(got == expected)


def shape(mode):
    require(mode in (CPU, GPU))
    width, hidden, layers, params, tensors = (
        (131072, 640, 20, 199635840, 208) if mode == GPU else (12288, 32, 2, 44704, 40)
    )
    return dict(width=width, hidden=hidden, layers=layers, parameters=params,
                tensors=tensors, cuts=width // 4096, row_bytes=width * 8,
                target_bytes=width * hidden * 2)


def orders(rank):
    require(type(rank) is int and rank in RANKS, "expected an even local rank")
    return [
        [PATHS[(rank // 2 + r + i) % 4] for i in (0, 1, 3, 2)]
        for r in range(4)
    ]


def counters(mode):
    gpu = mode == GPU
    calls = 14 if gpu else 6
    cuts = calls * (shape(mode)["cuts"] - 1)
    record = dict(rows=calls, first=calls, continuations=cuts, replays=0)
    result = dict(staged=record)
    if gpu:
        result["captured"] = dict(record, replays=cuts)
    return result


def _time(x):
    require(type(x) is float and isfinite(x) and x > 0, "invalid timer")


def summary(windows):
    out = {}
    for name in PATHS:
        path = [w["paths"][name] for w in windows]
        values = {k: max(r[k] for r in path) for k in MEMORY[:2]}
        for clock in CLOCKS:
            times = [r[clock] for r in path]
            reference = fsum(w["paths"]["native"][clock] for w in windows)
            elapsed = fsum(times)
            values[clock + "_per_row"] = dict(
                mean=elapsed / (2 * len(path)), median=median(times) / 2,
                native_over_path=reference / elapsed,
            )
            for x in values[clock + "_per_row"].values():
                require(isfinite(x) and x > 0, "invalid summary")
        out[name] = values
    return out


def _memory(obs, capacity, floor, window=False):
    keys(obs, (*MEMORY, "wall_ms", *(("event_ms", "calls", "exact") if window else ())))
    _time(obs["wall_ms"])
    if window:
        _time(obs["event_ms"])
        same(obs["calls"], 2)
        same(obs["exact"], 2)
    require(all(type(obs[k]) is int for k in MEMORY))
    pa, pr, a, r = (obs[k] for k in MEMORY)
    require(floor <= a <= pa <= pr and a <= r <= pr and pr * 1000 <= capacity * 947,
            "invalid allocator evidence")


def _identity(obj, mode):
    keys(obj, ("source", "teacher", "rows", "targets"))
    same(obj["source"], DATA if mode == GPU else "tiny-42")
    if mode == GPU:
        same(obj["teacher"], TEACHER)
    for k in ("rows", "targets"):
        require(type(obj[k]) is list and len(obj[k]) == 2)
    pins = [obj["teacher"], *obj["rows"], *obj["targets"]]
    require(all(type(x) is str and fullmatch("[0-9a-f]{64}", x) for x in pins))
    require(len(set(pins)) == len(pins), "repeated content identity")


def validate(record, rank):
    """Return the checked record. CPU mirrors occupy a separate untimed format."""
    keys(record, ("version", "rank", "mode", "seed", "precision", "policy", "capacity",
                  "shape", "identity", "checks", "setup", "windows", "counts", "summary"))
    expected = orders(rank)
    same(record["version"], VERSION)
    same(record["rank"], rank)
    same(record["seed"], 42)
    same(record["precision"], "frozen_fp32_uncached_bf16")
    mode = record["mode"]
    require(type(mode) is str and mode in (CPU, GPU))
    dim = shape(mode)
    same(record["shape"], dim)
    same(record["counts"], counters(mode))
    _identity(record["identity"], mode)
    x, y = record["identity"]["targets"]
    pins = {name: [x, y, x] for name in (PATHS if mode == GPU else PATHS[:3])}
    same(record["checks"], dict.fromkeys(FLAGS, True) | dict(initial=pins, final=pins))
    if mode == CPU:
        same(record["windows"], [])
        require(all(record[k] is None for k in ("policy", "capacity", "setup", "summary")))
        return record
    flags = record["policy"]
    keys(flags, ("cuda", "bf16_reduction"))
    same(flags["cuda"], policy())
    require(type(flags["bf16_reduction"]) is bool)
    size = record["capacity"]
    require(type(size) is int and 75 << 30 <= size <= 81 << 30)
    floor = 4 * dim["parameters"] + 2 * dim["row_bytes"]
    setup = record["setup"]
    keys(setup, SETUP)
    for name in SETUP:
        _memory(setup[name], size, floor)
    windows = record["windows"]
    require(type(windows) is list and len(windows) == 4)
    for i, window in enumerate(windows):
        keys(window, ("order", "rows", "paths"))
        same(window["order"], expected[i])
        same(window["rows"], [i % 2, 1 - i % 2])
        keys(window["paths"], PATHS)
        for obs in window["paths"].values():
            _memory(obs, size, floor + 4 * dim["target_bytes"], window=True)
    same(record["summary"], summary(windows))
    return record


def validate_group(records):
    """Require authenticated rank-ordered H100 results with identical generated content."""
    require(type(records) is list and len(records) == len(RANKS))
    for rank, record in zip(RANKS, records):
        validate(record, rank)
        same(record["mode"], GPU)
        for key in ("identity", "capacity", "policy"):
            same(record[key], records[0][key])
    return records
