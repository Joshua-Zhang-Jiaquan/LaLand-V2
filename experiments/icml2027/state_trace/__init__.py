"""Read-only evidence for one noninitial predictive-student allocation."""

import hashlib
import json
import re
from itertools import islice
from pathlib import Path

# Inclusive last step, stage, width and global batch from hl-block200/data.schedule.
_SEGMENTS = (
    (8833, 0, 16384, 32),
    (8834, 0, 15936, 16),
    (10882, 1, 65536, 16),
    (11394, 2, 131072, 16),
    (11650, 3, 262144, 16),
    (11778, 4, 524288, 16),
)
_ENDS = tuple(row[0] for row in _SEGMENTS[1:])
_STOPS = tuple(k for a, b in zip((0, *_ENDS[:-1]), _ENDS, strict=True) for k in (a + 120, b))
_LOSSES = {"denoise", "answers", "router", "state_loss", "objective", "grad"}

# 200M P1/P2/D1/D2. Base, layers, local mixer, state reader and aligned copy head.
# Only the two scalar copy biases contribute fewer than 16 values per tensor.
_TENSORS = 9 + (20 + 8) * 7 + 3 + 17 + 12
SAMPLE_VALUES = (_TENSORS - 2) * (3 * 16 + 1) + 2 * (3 + 1)


def _check(value, message):
    if not value:
        raise ValueError(message)


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _unique(pairs):
    result = dict(pairs)
    _check(len(result) == len(pairs), "duplicate field")
    return result


def _parse(raw):
    value = json.loads(raw, object_pairs_hook=_unique)
    _check(type(value) is dict, "expected record")
    return value


def _file(path):
    _check(path.is_file() and not path.is_symlink(), "missing or redirected evidence")
    return path


def _shape(step):
    total = last = 0
    for limit, stage, width, batch in _SEGMENTS:
        total += (min(limit, step) - last) * width * batch
        if step <= limit:
            return dict(step=step, stage=stage, width=width, batch=batch, tokens=total)
        last = limit
    raise ValueError("outside student schedule")


def _finite(value):
    # Every measured loss, gradient and sampled tensor originates in finite FP32.
    return type(value) in (float, int) and abs(value) < 2**128


def _ranks(checks, row):
    _check(type(checks) is list and len(checks) == 8, "missing restart rank")
    for entry in checks:
        _check(
            type(entry) is dict
            and entry.keys() == {"values", "max_abs", "loss_differences", "exact"}
            and type(entry["values"]) is int
            and entry["values"] == SAMPLE_VALUES,
            "invalid sample inventory",
        )
        maximum = entry["max_abs"]
        diffs = entry["loss_differences"]
        _check(
            type(diffs) is dict
            and diffs.keys() == _LOSSES
            and all(_finite(x) and x >= 0 for x in (maximum, *diffs.values()))
            and entry["exact"] is (maximum == 0 and not any(diffs.values())),
            "invalid numerical diagnostics",
        )
        # A lexical selector has no router supervision. For the other scalars
        # only b and d=abs(a-b) survive. abs(a) <= abs(b)+d is a necessary bound.
        _check(row["router"] == diffs["router"] == 0, "unexpected router loss")
        for key, delta in diffs.items():
            _check(delta <= max(1e-5, 0.002 * (abs(row[key]) + delta)), "impossible scalar replay")


def verify(out: Path, *, start: int, stop: int, end: int, cursor_pin: str) -> str:
    """Hash the validated restart record. The caller authenticates both allocation boundaries.

    The trace covers at most two credited updates. Unsigned differences and a
    sample maximum cannot independently reproduce all relative tolerance tests.
    """
    _check(
        type(start) is type(stop) is type(end) is int
        and _STOPS[0] <= start < end <= stop
        and stop in _STOPS
        and not any(start < k < stop for k in _STOPS),
        "wrong restart interval",
    )
    _check(out.is_dir() and out.resolve() == out.absolute(), "redirected run")
    record = _parse(_file(out / f"restart-{start}.json").read_bytes())
    _check(
        record.keys()
        == {
            "checkpoint",
            "world",
            "bucket_cap_mb",
            "discarded_positions",
            "credited_positions",
            "updates",
        },
        "wrong restart fields",
    )
    cursor = record["checkpoint"]
    _check(
        type(cursor) is dict
        and cursor.keys() == {"step", "file", "sha256"}
        and type(cursor["step"]) is int
        and cursor["step"] == start
        and cursor["file"] == f"step-{start:06d}.pt"
        and isinstance(cursor["sha256"], str)
        and re.fullmatch("[0-9a-f]{64}", cursor["sha256"])
        and type(cursor_pin) is str
        and _digest(cursor) == cursor_pin,
        "invalid parent checkpoint",
    )
    # The two probes are executed before the first credited update. A final
    # step reached twice has two comparisons but receives credit only once.
    probes = (start + 1, min(start + 2, stop))
    compared = [k for k in probes if k <= end]
    shapes = {step: _shape(step) for step in probes}
    counts = dict(
        world=8,
        bucket_cap_mb=64,
        discarded_positions=sum(shapes[k]["width"] * shapes[k]["batch"] for k in probes),
        credited_positions=shapes[compared[-1]]["tokens"] - _shape(start)["tokens"],
    )
    _check(
        all(type(record[k]) is int and record[k] == v for k, v in counts.items()),
        "incorrect replay accounting",
    )
    updates = record["updates"]
    _check(type(updates) is list and len(updates) == len(compared), "incomplete restart")
    rows = {}
    with _file(out / "training.jsonl").open("rb") as stream:
        for step, raw in enumerate(islice(stream, start, compared[-1]), start + 1):
            row = _parse(raw)
            _check(
                raw.endswith(b"\n")
                and all(type(row.get(k)) is int and row[k] == v for k, v in shapes[step].items())
                and all(_finite(row.get(k)) for k in _LOSSES),
                "invalid credited row",
            )
            rows[step] = row
    for step, update in zip(compared, updates, strict=True):
        _check(
            type(update) is dict
            and update.keys() == {"step", "checks"}
            and type(update["step"]) is int
            and update["step"] == step
            and step in rows,
            "unmatched probe",
        )
        _ranks(update["checks"], rows[step])
    return _digest(record)
