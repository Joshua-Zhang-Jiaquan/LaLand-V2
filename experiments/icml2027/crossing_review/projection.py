"""Read-only Phase C publication estimates in trainer H100-hours.

The trainer samples its one-hour alarm before scoring. Its checkpoint price
includes the current validation and excludes the subsequent write. An ordinary
off-grid pause skips validation. A pause coinciding with an alarm or a grid
step retains that validation. Only an observed publication can bind the match.
"""

import math


_SCREEN = 512
_END = 2048
_GRID = 128
_SECONDS = 3600 / 8
_ALARM = 1.0
_KEYS = {"start", "ordinary", "evaluation", "save", "final", "preparation"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _check(rate, target, hours, published, exit_hours, restart_hours, pending, alarm_seen):
    _require(
        type(rate) is dict
        and rate.keys() == _KEYS
        and all(_finite(v) and v >= 0 for v in rate.values())
        and rate["ordinary"] > 0
        and rate["final"] >= rate["evaluation"]
        and rate["start"] > rate["preparation"],
        "invalid nominal rate",
    )
    _require(
        _finite(target) and target > rate["start"] and _finite(target * 1.02),
        "target must follow the screen exit and preparation",
    )
    _require(
        type(hours) in (list, tuple)
        and _SCREEN <= len(hours) <= _END
        and all(_finite(v) and v > 0 for v in hours)
        and all(a < b for a, b in zip(hours, hours[1:])),
        "invalid post-update history",
    )
    last = len(hours)
    prep = rate["preparation"]
    _require(
        hours[_SCREEN - 1] + prep <= rate["start"]
        and (last == _SCREEN or hours[_SCREEN] + prep > rate["start"]),
        "inconsistent screen exit",
    )
    _require(
        type(pending) is bool
        and type(alarm_seen) is bool
        and (hours[-1] >= _ALARM if alarm_seen else hours[-2] < _ALARM),
        "inconsistent alarm or publication state",
    )
    _require(
        type(published) in (list, tuple)
        and all(type(step) is int and 1 <= step <= last for step in published)
        and all(a < b for a, b in zip(published, published[1:]))
        and _SCREEN in published
        and not (pending and last in published)
        and set(range(_SCREEN, last + 1 - int(pending), _GRID)) <= set(published),
        "missing or conflicting publication",
    )
    if alarm_seen and hours[_SCREEN - 1] < _ALARM:
        # An alarm reached during scoring or logging can trigger one update
        # later. Its publication must be visible or explicitly in flight.
        first = next(i for i, h in enumerate(hours, 1) if h >= _ALARM)
        _require(
            any(i in published or (pending and i == last) for i in (first, first + 1)),
            "missing alarm publication",
        )
    if exit_hours is not None:
        _require(
            last in published
            and _finite(exit_hours)
            and exit_hours >= hours[-1]
            and (last != _SCREEN or exit_hours + prep == rate["start"]),
            "inconsistent exit",
        )
    _require(
        _finite(restart_hours)
        and restart_hours >= 0
        and (not restart_hours or (last < _END and (last in published or pending))),
        "restart requires a resumable boundary",
    )


def _seconds(delta):
    seconds = delta * _SECONDS
    _require(_finite(seconds), "unrepresentable time interval")
    return seconds


def _quote(step, trainer, prep, target, upper):
    total = trainer + prep
    _require(_finite(total), "unrepresentable total")
    return dict(
        step=step,
        trainer_hours=trainer,
        total_hours=total,
        within_target=target <= total <= upper,
        lower_margin_seconds=_seconds(total - target),
        slack_seconds=_seconds(upper - total),
    )


def project(
    rate,
    *,
    target,
    hours,
    published,
    exit_hours=None,
    checkpoint_hours=None,
    restart_hours=0.0,
    pending=False,
    alarm_seen=True,
):
    """Price a fixed target from an authenticated observation supplied by the caller.

    Use nomination.clock.rate unchanged. Supply post-update trainer hours for
    steps 1 through the latest, and actual publication steps including every
    publication from 512 onward. Omit teacher time from both trainer clocks.
    Supply the latest trainer exit when known. At 512 the nominal start already
    includes that exit. Otherwise a publication on the latest row adds one
    nominal save before the next update unless the post-write clock or exit is available.

    pending means the current update is awaiting a known publication. alarm_seen
    identifies the original trainer pin, which is independent of the target.
    restart_hours is an explicit future surcharge at this boundary. A zero
    value assumes no restart delay. All future prices are conditional on the
    supplied rates and uninterrupted progress. Each possible off-grid pause
    is a separate alternative to the projected publication path.

    No estimate accounts for unseen in-flight work, command latency, jitter,
    retries or storage stalls. Check the final clock and retained payloads
    independently before any comparison.
    """
    _check(rate, target, hours, published, exit_hours, restart_hours, pending, alarm_seen)
    if checkpoint_hours is not None:
        _require(
            len(hours) in published
            and _finite(checkpoint_hours)
            and checkpoint_hours >= hours[-1]
            and (exit_hours is None or exit_hours >= checkpoint_hours)
            and (len(hours) != _SCREEN or checkpoint_hours + rate["preparation"] <= rate["start"]),
            "inconsistent checkpoint write",
        )
    rate = {k: float(v) for k, v in rate.items()}
    upper = target * 1.02
    prep = rate["preparation"]
    last = len(hours)
    current = _quote(last, hours[-1], prep, target, upper)
    observed = next(
        (
            _quote(step, hours[step - 1], prep, target, upper)
            for step in published
            if step > _SCREEN and hours[step - 1] + prep >= target
        ),
        None,
    )

    # The first price at 512 is known through the screen exit. A more recent
    # exit similarly replaces the pending write estimate with actual elapsed time.
    if last == _SCREEN:
        base = rate["start"] - prep if exit_hours is None else exit_hours
    else:
        base = hours[-1] if exit_hours is None else exit_hours
    if last > _SCREEN and exit_hours is None and checkpoint_hours is not None:
        base = checkpoint_hours
    save_due = (
        _SCREEN < last < _END
        and exit_hours is None
        and checkpoint_hours is None
        and (pending or last in published)
    )
    initial_save = rate["save"] if save_due else 0.0
    anchor = base + initial_save + restart_hours
    _require(_finite(anchor) and anchor + prep >= current["total_hours"], "invalid clock anchor")

    boundaries = []
    next_update = next_grid = crossing = first_pause = last_pause = None
    options = 0
    if pending and observed is None and current["total_hours"] >= target:
        crossing = dict(current, kind="pending")

    # Price from one fixed origin. Avoid repeatedly adding small increments
    # to a large observed clock at a strict acceptance boundary.
    ordinary_validations = full_validations = writes = 0
    previous = hours[-1]
    for step in range(last + 1, _END + 1):
        before = (
            anchor
            + (step - last) * rate["ordinary"]
            + ordinary_validations * rate["evaluation"]
            + full_validations * rate["final"]
            + writes * rate["save"]
        )
        alarm = not alarm_seen and before >= _ALARM
        alarm_seen = alarm_seen or alarm
        grid = step % _GRID == 0
        if alarm or step == _END:
            kind = "phase_end" if step == _END else "alarm"
            validation = rate["final"]
            full_validations += 1
        elif grid:
            kind = "grid"
            validation = rate["evaluation"]
            ordinary_validations += 1
        else:
            kind = "ordinary"
            validation = 0.0
        price = before + validation
        _require(_finite(price) and price > previous, "invalid projected clock")
        previous = price
        quote = dict(
            _quote(step, price, prep, target, upper),
            kind=kind,
            alarm=alarm,
            validation_hours=validation,
            save_before_hours=rate["save"] if save_due else 0.0,
        )
        if next_update is None:
            next_update = quote
        if grid and next_grid is None:
            next_grid = quote
        save_due = grid or alarm
        if save_due:
            boundaries.append(quote)
            writes += 1
            if observed is None and crossing is None and quote["total_hours"] >= target:
                crossing = quote
        elif observed is None and crossing is None and quote["within_target"]:
            # Only the first potential crossing matters. An off-grid pause
            # writes after this price and cannot create a second alternative.
            if first_pause is None:
                first_pause = quote
            last_pause = quote
            options += 1

    pause = None
    if options:
        pause = dict(
            first_step=first_pause["step"],
            last_step=last_pause["step"],
            first=dict(first_pause, kind="off_grid_pause"),
            last=dict(last_pause, kind="off_grid_pause"),
            count=options,
            span_seconds=_seconds(last_pause["total_hours"] - first_pause["total_hours"]),
        )
    if observed is not None:
        status = "observed_within_target" if observed["within_target"] else "disqualified_late"
    elif pending and (last == _END or current["total_hours"] >= target):
        status = "pending_publication"
    elif last == _END:
        status = "below_target_at_end"
    elif current["total_hours"] >= upper:
        status = "window_exhausted"
    elif crossing is not None and crossing["within_target"]:
        status = "projected_match"
    elif pause is not None:
        status = "pause_window_only"
    else:
        status = "projected_miss"
    return dict(
        evidence=False,
        estimate_only=True,
        status=status,
        target_hours=target,
        upper_hours=upper,
        window_seconds=_seconds(upper - target),
        teacher_hours=prep,
        current=current,
        pending=pending,
        initial_save_hours=initial_save,
        observed_write_hours=checkpoint_hours,
        restart_hours=restart_hours,
        next_update=next_update,
        next_grid=next_grid,
        boundaries=boundaries,
        first_publication=observed,
        projected_crossing=crossing,
        pause_range=pause,
    )
