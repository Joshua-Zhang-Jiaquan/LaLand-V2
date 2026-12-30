"""Compare one complete decoder and shape using counted work and sampled tensor bytes.

Native is a separate comparison because matrix operations omit vocabulary conversions.
Neither metric establishes execution time, hardware memory safety or eligibility.
"""

from collections.abc import Mapping


# Pin the protocol independently of the model and tracing implementation.
_SCHEDULES = ("native", "cast", "ce2", "layer1", "local", "head", "body", "both")
_FIELDS = ("matrix_flops", "forward_matrix_flops", "sampled_peak_bytes", "forward_peak_bytes")


def _metrics(name, row):
    if not isinstance(row, Mapping) or not all(field in row for field in _FIELDS):
        raise ValueError(f"{name} requires all four shape measurements")
    metrics = {field: row[field] for field in _FIELDS}
    if any(type(value) is not int or value <= 0 for value in metrics.values()):
        raise ValueError(f"{name} requires positive integer measurements")
    backward = metrics["matrix_flops"] - metrics["forward_matrix_flops"]
    if backward <= 0:
        raise ValueError(f"{name} must include positive backward matrix work")
    if metrics["forward_peak_bytes"] > metrics["sampled_peak_bytes"]:
        raise ValueError(f"{name} has a forward peak above the sampled peak")
    return dict(metrics, backward_matrix_flops=backward)


def _contrasts(row, cast):
    delta = {key: value - cast[key] for key, value in row.items()}
    try:
        fractions = {key: change / cast[key] for key, change in delta.items()}
    except OverflowError as exc:
        raise ValueError("relative difference too large to report") from exc
    return dict(row, delta_vs_cast=delta, fraction_vs_cast=fractions)


def _dominates(a, b):
    return a != b and a[0] <= b[0] and a[1] <= b[1]


def compare(rows):
    """Return exact Pareto relations for one caller-matched shape and accounting.

    Minimize total matrix FLOPs and sampled peak bytes. Groups in ties share both
    integer objectives, including ties outside the frontier. Each difference is
    schedule minus cast, divided by the corresponding cast value for fractions.
    """
    if not isinstance(rows, Mapping) or set(rows) != set(_SCHEDULES):
        raise ValueError("supply exactly the eight registered schedules")
    metrics = {name: _metrics(name, rows[name]) for name in _SCHEDULES}
    cast = metrics["cast"]
    if any(row["forward_matrix_flops"] != cast["forward_matrix_flops"] for row in metrics.values()):
        raise ValueError("forward matrix work must be identical across all schedules")

    native = _contrasts(metrics.pop("native"), cast)
    objectives = {
        name: (row["matrix_flops"], row["sampled_peak_bytes"]) for name, row in metrics.items()
    }
    groups = {}
    candidates = {}
    for name, point in objectives.items():
        groups.setdefault(point, []).append(name)
        candidates[name] = dict(
            _contrasts(metrics[name], cast),
            dominates=[k for k, other in objectives.items() if _dominates(point, other)],
            dominated_by=[k for k, other in objectives.items() if _dominates(other, point)],
        )
    return dict(
        reference="cast",
        forward_matrix_flops=cast["forward_matrix_flops"],
        frontier=[name for name, row in candidates.items() if not row["dominated_by"]],
        ties=[members for members in groups.values() if len(members) > 1],
        rows=candidates,
        native=native,
    )
