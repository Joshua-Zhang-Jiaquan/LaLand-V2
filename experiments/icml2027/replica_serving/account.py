"""Supplementary common-clock accounting for five synchronized serving repetitions."""

import math

REPEATS = 5
OUTPUT = 256
FIELDS = {"full_seconds", "prompt_seconds", "request_seconds", "first_seconds", "joules"}


def _positive(x):
    return type(x) is float and math.isfinite(x) and x > 0


def _checked(x):
    if not _positive(x):
        raise ValueError("invalid aggregate cost or power")
    return x


def _total(xs):
    try:
        return _checked(math.fsum(xs))
    except OverflowError as exc:
        raise ValueError("aggregate exceeds finite range") from exc


def _quantiles(xs):
    # Linear interpolation for exactly five observations at indices 2 and 3.8.
    _, _, median, left, right = sorted(xs)
    return dict(p50=median, p95=left + 0.8 * (right - left))


def summarize(samples, *, batch, devices, correct=None):
    """Charge every allocated replica through the group's final return on every repeat.

    All first returns are relative to the shared request start, including prompt prefill.
    Energy covers that request only. The independent full prefill contributes to timed
    totals. Correct counts describe one identical batch. Device IDs stay private.
    """
    if type(batch) is not int or batch not in (1, 8):
        raise ValueError("expected global batch one or eight")
    ranks = 1 if batch == 1 else 4
    if not (
        type(devices) is tuple
        and len(devices) == ranks
        and all(
            type(d) is str and d and d.isprintable() and not any(c.isspace() for c in d)
            for d in devices
        )
        and len({d.casefold() for d in devices}) == ranks
    ):
        raise ValueError("missing or repeated rank device UUID")
    if correct is not None and (type(correct) is not int or not 0 <= correct <= batch):
        raise ValueError("invalid correct count per repeat")
    if type(samples) is not list or len(samples) != REPEATS:
        raise ValueError("five complete samples required")

    first, generation, energy = [], [], []
    for row in samples:
        if type(row) is not dict or set(row) != FIELDS:
            raise ValueError("unexpected sample fields")
        prompt, request = row["prompt_seconds"], row["request_seconds"]
        times, readings = row["first_seconds"], row["joules"]
        if not (
            _positive(row["full_seconds"])
            and _positive(prompt)
            and _positive(request)
            and type(times) is list
            and len(times) == ranks
            and all(_positive(t) and prompt < t <= request for t in times)
        ):
            raise ValueError("invalid common-clock timings or rank coverage")
        if not (
            type(readings) is list
            and len(readings) == ranks
            and all(x is None or _positive(x) for x in readings)
        ):
            raise ValueError("invalid energy delta or rank coverage")
        first.append(max(times))
        generation.append(request - prompt)
        if None not in readings:
            energy.append(_total(readings))

    full = [s["full_seconds"] for s in samples]
    served = [s["request_seconds"] for s in samples]
    full_sum, served_sum, generation_sum = map(_total, (full, served, generation))
    timed = _total((full_sum, served_sum))
    tokens = batch * REPEATS * OUTPUT
    complete = len(energy) == REPEATS
    joules = _total(energy) if complete else None
    watts = [_checked(j / t) for j, t in zip(energy, served, strict=True)] if complete else None
    return dict(
        hardware_eligible=False,
        batch=batch,
        device_count=ranks,
        repeats=REPEATS,
        generated_tokens=tokens,
        correct_per_batch=correct,
        full_prefill_seconds=_quantiles(full),
        prompt_seconds=_quantiles([s["prompt_seconds"] for s in samples]),
        request_seconds=_quantiles(served),
        generation_seconds=_quantiles(generation),
        ttft=_quantiles(first),
        total_full_seconds=full_sum,
        total_request_seconds=served_sum,
        total_generation_seconds=generation_sum,
        total_timed_seconds=timed,
        full_gpu_seconds=_checked(ranks * full_sum),
        request_gpu_seconds=_checked(ranks * served_sum),
        generation_gpu_seconds=_checked(ranks * generation_sum),
        timed_gpu_seconds=_checked(ranks * timed),
        gpu_seconds_per_token=_checked(ranks * served_sum / tokens),
        generation_gpu_seconds_per_token=_checked(ranks * generation_sum / tokens),
        gpu_seconds_per_correct=(
            _checked(ranks * served_sum / (REPEATS * correct)) if correct else None
        ),
        group_joules=_quantiles(energy) if complete else None,
        group_watts=_quantiles(watts) if complete else None,
        total_group_joules=joules,
        mean_group_watts=_checked(joules / served_sum) if complete else None,
    )
