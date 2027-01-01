"""Offline structural and arithmetic checks. No tensor or runtime dependencies."""

from math import isfinite
from statistics import median

from decoder_unit.validate import CPU, GPU, _keys, _match, _memory, policy, shape as cut_shape


DESIGN = "0f7a73ce74e41d3aeeeb3db8639141b136671f1f5fb0dbda87382dce8d925583"
VERSION = "refresh-unit-v1"
ARMS = ("graph", "refresh")
TIMERS = ("wall_ms", "event_ms")
LIMIT_SECONDS = 17 * 60
CHECKS = dict(
    exact_hidden=True, exact_mass=True, exact_input_gradients=True,
    exact_master_gradients=True, exact_payloads=True, independent_storage=True,
    shared_masters=True, distinct_rows=True, updated_read=True, restored_read=True,
    no_accumulation=True, inputs_unchanged=True, rng_unchanged=True, policy_unchanged=True,
)


def _require(test):
    if not test:
        raise ValueError("invalid projection refresh evidence")


def orders(rank):
    _require(type(rank) is int and rank in (1, 3, 5, 7))
    first = ARMS if rank in (1, 5) else ARMS[::-1]
    return first, first[::-1], first[::-1], first


def shape(mode):
    _require(mode in (CPU, GPU))
    unit = cut_shape(mode)
    cuts = 32 if mode == GPU else 4
    hidden = 640 if mode == GPU else 32
    # Exclude gamma, both per-layer RMS weights and the final RMS weight.
    projections = unit["parameters"] - (3 * unit["layers"] + 1) * hidden
    segment = unit.pop("width")
    return dict(**unit, width=cuts * segment, segment=segment, segments=cuts,
                projection_tensors=unit["layers"] * 4, payload_bytes=2 * projections)


def checks(mode):
    spec = shape(mode)
    count = spec["segments"]
    warmups, windows = (2, 4) if mode == GPU else (0, 0)
    rows = 4 + warmups + windows
    return dict(**CHECKS, compared_segments=4 * count,
                compared_gradients=4 * count * (4 + spec["parameter_tensors"]),
                warmup_rows=warmups, measured_rows=windows,
                counts=dict(rows=rows, initial=count * rows, backward=count * rows,
                            refreshes=spec["projection_tensors"] * rows))


def summary(pairs):
    """Report both paired and total ratios. A slower result remains valid evidence."""
    result = {}
    for key in TIMERS:
        a = [p["graph"][key] for p in pairs]
        b = [p["refresh"][key] for p in pairs]
        xy = list(zip(a, b, strict=True))
        try:
            stats = dict(graph_median=median(a), refresh_median=median(b),
                         median_graph_over_refresh=median(x / y for x, y in xy),
                         median_graph_minus_refresh=median(x - y for x, y in xy),
                         total_graph_over_refresh=sum(a) / sum(b),
                         wins=sum(x > y for x, y in xy), ties=sum(x == y for x, y in xy),
                         losses=sum(x < y for x, y in xy))
        except ArithmeticError as exc:
            raise ValueError("invalid paired arithmetic") from exc
        _require(all(isfinite(v) for v in stats.values()))
        result[key] = stats
    return result


def _stage(row, extra, minimum):
    _memory(row, extra)
    _require(minimum <= row["live_allocated_bytes"] <= row["peak_reserved_bytes"] < 2**63)
    for key in extra:
        v = row[key]
        _require(type(v) is float and 0 < v < LIMIT_SECONDS * 1000)


def validate(record, rank):
    """Return the checked record. The enclosing runner authenticates hardware and release."""
    schedule = orders(rank)
    _keys(record, "version", "design", "rank", "mode", "seed", "shape", "cuda_policy",
          "checks", "setup", "verification_memory", "paired", "summary")
    mode = record["mode"]
    _require(type(mode) is str and mode in (CPU, GPU))
    for key, expected in (("version", VERSION), ("design", DESIGN), ("seed", 42),
                          ("rank", rank), ("shape", shape(mode)), ("checks", checks(mode)),
                          ("cuda_policy", policy() if mode == GPU else None)):
        _match(record[key], expected)
    pairs = record["paired"]
    _require(type(pairs) is list)
    if mode == CPU:
        _require(not pairs and all(record[k] is None for k in
                                   ("setup", "verification_memory", "summary")))
        return record
    setup = record["setup"]
    _keys(setup, "common", *ARMS)
    # Both generated rows and the decoder masters remain live throughout.
    spec = record["shape"]
    minimum = 4 * spec["parameters"] + 2 * spec["segments"] * spec["input_bytes"]
    for stage in ("common", "graph"):
        _stage(setup[stage], ("wall_ms",), minimum)
    minimum += spec["payload_bytes"]
    _stage(setup["refresh"], ("wall_ms",), minimum)
    _stage(record["verification_memory"], (), minimum)
    _require(len(pairs) == len(schedule))
    for i, (pair, order) in enumerate(zip(pairs, schedule, strict=True)):
        _keys(pair, "order", "row", *ARMS)
        _match(pair["row"], i % 2)
        _match(pair["order"], list(order))
        for name in ARMS:
            _stage(pair[name], TIMERS, minimum)
    _require(sum(s["wall_ms"] for s in setup.values())
             + sum(p[k]["wall_ms"] for p in pairs for k in ARMS) < LIMIT_SECONDS * 1000)
    _match(record["summary"], summary(pairs))
    return record
