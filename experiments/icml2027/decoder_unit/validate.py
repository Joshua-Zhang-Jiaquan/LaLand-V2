"""Public arithmetic checks only. The caller authenticates the origin of the report."""

from math import isfinite
from statistics import median


CPU, GPU = "cpu_mirror", "cuda_graph"
TIMERS = ("wall_ms_per_unit", "event_ms_per_unit")
ORDERS = (("eager", "graph"), ("graph", "eager")) * 2
WARMUPS = 3
CALLS = 4
MEMORY = ("peak_allocated_bytes", "peak_reserved_bytes", "live_allocated_bytes",
          "live_reserved_bytes")


def _check(ok):
    if not ok:
        raise ValueError("invalid decoder unit evidence")


def _keys(row, *keys):
    _check(type(row) is dict and row.keys() == set(keys))


def _match(row, expected):
    _check(type(row) is type(expected))
    if type(row) is dict:
        _keys(row, *expected)
        for k in row:
            _match(row[k], expected[k])
    else:
        _check(row == expected)


def _positive(value, minimum=0):
    _check(type(value) is float and isfinite(value) and value > minimum)


def policy():
    """Required CUDA flags for this arithmetic and dispatch-only experiment."""
    return dict(workspace=":4096:8", deterministic=True, warn_only=False, fill=True,
                cudnn_deterministic=True, cudnn_benchmark=False, tf32=False, gemm="highest")


def shape(mode):
    _check(mode in (CPU, GPU))
    cuda = mode == GPU
    return dict(
        width=4096 if cuda else 64, layers=28 if cuda else 4,
        parameters=134730880 if cuda else 37280, parameter_tensors=197 if cuda else 29,
        input_bytes=35340416 if cuda else 37378, owned_output_bytes=571560452 if cuda else 173956,
        upstream_pitch=672 if cuda else 64,
    )


CHECKS = dict(
    exact=True, replay_exact=True, fresh_input=True, changed_cotangent=True,
    distinct_storage=True, inputs_unchanged=True, rng_unchanged=True, policy_unchanged=True,
    updated_read=True, updates=2, restored_second=True, eager_entries=2,
)


def summary(pairs):
    out = {}
    for metric in TIMERS:
        xy = [(p["eager"][metric], p["graph"][metric]) for p in pairs]
        delta = median(a - b for a, b in xy)
        out[metric] = dict(
            eager_median=median(a for a, b in xy),
            graph_median=median(b for a, b in xy),
            median_eager_over_graph=median(a / b for a, b in xy),
            median_eager_minus_graph=delta,
            hypothetical_decoder_only_ms_saved_64_units=64 * delta,
        )
        _check(all(isfinite(x) for x in out[metric].values()))
    return out


def _memory(row, extras=()):
    _keys(row, *MEMORY, *extras)
    _check(all(type(row[k]) is int and row[k] > 0 for k in MEMORY))
    pa, pr, a, r = (row[k] for k in MEMORY)
    _check(a <= pa <= pr and a <= r <= pr)


def verify(report, *, expected_mode=None):
    """Return a complete checked report, or reject malformed or contradictory data."""
    _keys(report, "version", "mode", "seed", "shape", "precision", "cuda_policy",
          "checks", "setup", "paired", "summary", "verification_memory")
    mode = report["mode"]
    _check(type(mode) is str and mode in (CPU, GPU))
    _check(expected_mode is None or mode == expected_mode)
    _match(report["version"], "decoder-unit-v1")
    _match(report["seed"], 42)
    _match(report["shape"], shape(mode))
    _match(report["precision"], "fp32_masters_uncached_bf16")
    _match(report["cuda_policy"], policy() if mode == GPU else None)
    checks = report["checks"]
    _keys(checks, *CHECKS, "preclip_norms")
    for key, value in CHECKS.items():
        _match(checks[key], value)
    norms = checks["preclip_norms"]
    _check(type(norms) is list and len(norms) == 2)
    for value in norms:
        _positive(value, 1)
    pairs = report["paired"]
    _check(type(pairs) is list)
    if mode == CPU:
        _check(not pairs and all(report[k] is None for k in
                                 ("setup", "summary", "verification_memory")))
        return report
    setup = report["setup"]
    _keys(setup, "capture_warmups", "paired_warmups", "eager_before_graph", "capture")
    for k in ("capture_warmups", "paired_warmups"):
        _match(setup[k], WARMUPS)
    _memory(setup["eager_before_graph"])
    _memory(setup["capture"], ("wall_ms",))
    _positive(setup["capture"]["wall_ms"])
    _memory(report["verification_memory"])
    _check(len(pairs) == len(ORDERS))
    for row, order in zip(pairs, ORDERS, strict=True):
        _keys(row, "order", *order)
        _match(row["order"], list(order))
        for key in order:
            measurement = row[key]
            _memory(measurement, ("calls", *TIMERS))
            _match(measurement["calls"], CALLS)
            for t in TIMERS:
                _positive(measurement[t])
    _match(report["summary"], summary(pairs))
    return report
