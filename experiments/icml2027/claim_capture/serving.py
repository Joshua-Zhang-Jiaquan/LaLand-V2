"""Private serving witnesses. Keep prediction capture separate from answer-side grading."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch

from claim_audit import cost, protocol as p
from confirmation_training.binding import bind
from data import check
from evaluation import serving
from evaluation.long_context import digest, is_hash


_SOURCE = Path(__file__).resolve().parents[1] / "evaluation" / "serving.py"
_SHA256 = "2ec16a7f4c1b2e7538dd043c0467fa30169a5c7d06e935b9bedc09570c43f61a"
_BODY = serving.measure.__wrapped__
_METER = serving._meter
# Retain the protocol's exact spec validation, row seeds and timing settings. The
# blind run receives no references, so its workload commits to a null target.
_blind_workload = bind(p.workload, digest=lambda record: digest(dict(record, target=None)))


def _source():
    check(
        Path(serving.__file__).resolve() == _SOURCE
        and sha256(_SOURCE.read_bytes()).hexdigest() == _SHA256
        and getattr(serving.measure, "__wrapped__", None) is _BODY
        and serving._meter is _METER
        and all(
            fn.__globals__ is vars(serving) and Path(fn.__code__.co_filename).resolve() == _SOURCE
            for fn in (_BODY, _METER)
        ),
        "unrecognized serving source",
    )


def _platform(cell, total):
    info = cell["hardware"]
    p.keys(info, ("device", "gpus", "precision", "torch", "cuda"))
    check(
        p.integer(info["gpus"]) and p.integer(cell["process_peak_rss_bytes"], 1),
        "invalid serving hardware or RSS",
    )
    alloc, reserved = cell["peak_allocated_bytes"], cell["peak_reserved_bytes"]
    meter = cell["meter"]
    if info["gpus"]:
        # The later claim audit checks independent hardware and routing commitments.
        cost._hardware(info, dict(hardware=digest(info), fixture=info["device"] == "H100 fixture"))
        check(p.integer(alloc, 1) and p.integer(reserved, alloc), "invalid device peaks")
        cost._meter(meter, total, routed=False)
        return True
    # CPU rehearsals remain CPU records and cannot pass the accelerator claim gate.
    check(
        info["device"] == "cpu"
        and info["precision"] == "fp32"
        and type(info["torch"]) is str
        and info["torch"].strip()
        and (info["cuda"] is None or type(info["cuda"]) is str)
        and alloc is reserved is None
        and type(meter) is dict
        and cost.BASE <= meter.keys()
        and meter.keys() <= cost.BASE | cost.READS | cost.INDEX | cost.COPY | {"copy_candidates"}
        and all(p.integer(v) for v in meter.values())
        and meter["committed_tokens"] == total
        and all(
            meter.get(name + "_host_bytes", 0) <= meter["state_host_bytes"]
            for name in ("kv", "archive", "index", "copy_id")
        )
        and all(v == 0 for k, v in meter.items() if k.endswith("_device_bytes")),
        "invalid CPU serving rehearsal",
    )
    return False


def validate_blind(raw_cell, output, *, checkpoint, spec):
    """Verify one private unscored workload and its full predictions without answer access."""
    _source()
    workload = _blind_workload(spec)
    c = raw_cell
    p.keys(
        c,
        (
            "version",
            "checkpoint",
            "hardware",
            "workload",
            "batch",
            "span",
            "request_tokens",
            "output_tokens",
            "warmups",
            "repeats",
            "samples",
            "summary",
            "meter",
            "output_sha256",
            *cost.PEAKS,
        ),
    )
    b, n = spec["batch"], spec["span"]
    check(
        is_hash(checkpoint)
        and c["checkpoint"] == checkpoint
        and c["version"] == serving.VERSION
        and c["workload"] == workload
        and all(
            p.integer(c[k], 1) and c[k] == spec[k] for k in ("batch", "span", "warmups", "repeats")
        )
        and p.integer(c["request_tokens"])
        and c["request_tokens"] == n - p.LIMIT
        and p.integer(c["output_tokens"])
        and c["output_tokens"] == p.LIMIT
        and type(c["samples"]) is list
        and len(c["samples"]) == spec["repeats"],
        "unmatched blind serving cell",
    )
    cost._matrix(output, b, p.LIMIT)
    check(digest(output) == c["output_sha256"], "changed serving predictions")
    accelerator = _platform(c, b * n)
    for sample in c["samples"]:
        cost._sample(sample)
        check(accelerator or all(sample[k] is None for k in cost.POWER), "unexpected CPU power")
    unscored = serving.summary(c["samples"], b, p.LIMIT, None, accelerator)
    p.keys(c["summary"], unscored)
    check(digest(c["summary"]) == digest(unscored), "changed unscored summary")


def capture(m, full, *, checkpoint, spec):
    """Measure once. Retain the existing first output at the untimed accounting replay."""
    _source()
    p.workload(spec)
    check(
        is_hash(checkpoint)
        and torch.is_tensor(full)
        and full.device.type in ("cpu", "cuda")
        and full.dtype == torch.long
        and full.shape == (spec["batch"], spec["span"])
        and bool(((full >= 0) & (full < p.TEXT_VOCAB)).all())
        and serving._tensor_identity(full) == spec["full"],
        "wrong checkpoint or serving input",
    )
    seen = []

    def observe(model, prompt, seeds, limit, expected):
        check(
            not seen
            and model is m
            and limit == p.LIMIT
            and prompt.shape == (spec["batch"], spec["span"] - p.LIMIT),
            "unexpected accounting replay",
        )
        result = _METER(model, prompt, seeds, limit, expected)
        seen.append(expected)
        return result

    measure = bind(_BODY, _meter=observe)
    with torch.inference_mode():
        cell = measure(
            m,
            full,
            checkpoint=checkpoint,
            limit=p.LIMIT,
            warmups=spec["warmups"],
            repeats=spec["repeats"],
            seed=spec["seed"],
            references=None,
        )
    check(
        len(seen) == 1 and serving._tensor_identity(full) == spec["full"],
        "missing replay or changed workload",
    )
    validate_blind(cell, seen[0], checkpoint=checkpoint, spec=spec)
    return cell, seen[0]


def grade(raw_cell, output, target, *, checkpoint, spec):
    """Reviewer only. Supply the independently locked spec, including the answer width."""
    validate_blind(raw_cell, output, checkpoint=checkpoint, spec=spec)
    b, width = spec["batch"], spec["width"]
    cost._matrix(target, b, width)
    check(
        serving._tensor_identity(torch.tensor(target, dtype=torch.long, device="cpu"))
        == spec["target"],
        "changed serving tokens",
    )
    correct = sum(row[:width] == gold for row, gold in zip(output, target, strict=True))
    cell = deepcopy(raw_cell)
    cell["workload"] = p.workload(spec)
    cell["summary"] = serving.summary(
        cell["samples"], b, p.LIMIT, correct, bool(cell["hardware"]["gpus"])
    )
    return cell
