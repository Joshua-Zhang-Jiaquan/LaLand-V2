"""Verify a live, potentially unclosed log prefix without adding a fictitious exit."""

from hashlib import sha256
import json
import math


def require(valid, message):
    if not valid:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def _decode(line):
    def unique(items):
        require(len(dict(items)) == len(items), "repeated key")
        return dict(items)

    def invalid(_):
        raise ValueError("nonfinite record")

    return json.loads(line, object_pairs_hook=unique, parse_constant=invalid)


def _positive(n):
    return type(n) in (int, float) and math.isfinite(n) and n > 0


def observe(train, cost, summary):
    """Authenticate through step 512, then check chronology up to the sampled update.

    Inputs must already be paired and read consistently. A later write can
    supersede any observation. Use the regular post-exit clock audit for decisions.
    """
    require(all(type(x) is bytes and x.endswith(b"\n") for x in (train, cost)), "partial log")
    rows = train.splitlines(keepends=True)
    events = cost.splitlines(keepends=True)
    require(
        512 <= len(rows) <= 2048 and sha(b"".join(rows[:512])) == summary["training_sha256"],
        "wrong training prefix",
    )
    hours = []
    for j, buf in enumerate(rows, 1):
        r = _decode(buf)
        require(
            type(r["step"]) is int
            and r["step"] == j
            and r["stage"] == 0
            and r["width"] == 16384
            and r["tokens"] == 524288 * j
            and r["batch"] == 32
            and _positive(r["hours"])
            and (not hours or r["hours"] > hours[-1]),
            "invalid update",
        )
        hours.append(r["hours"])
    require(hours[511] == summary["trainer_hours"], "wrong screen cost")
    seen = set()
    updates = 0
    pubs = []
    consumed = 0.0
    current = None
    screen_end = None
    write = exit_cost = None
    for i, buf in enumerate(events):
        v = _decode(buf)
        step, trial, amount, action = (v[k] for k in ("step", "attempt", "hours", "event"))
        require(
            type(step) is int
            and 0 < step <= len(hours)
            and _positive(amount)
            and amount >= consumed
            and type(trial) is str
            and trial,
            "inconsistent event",
        )
        if action == "update":
            require(
                step == updates + 1 and consumed <= hours[step - 1] <= amount,
                "missing or unmatched update",
            )
            if current is None:
                require(trial not in seen, "reused attempt")
                seen.add(trial)
                current = trial
            require(current == trial, "attempt mismatch")
            updates = step
            write = exit_cost = None
        elif action == "checkpoint":
            require(
                step == updates and current == trial and (not pubs or step > pubs[-1]),
                "duplicate or invalid publication",
            )
            pubs.append(step)
            write = amount
        elif action == "exit":
            require(
                step == updates and current == trial and pubs and pubs[-1] == step,
                "incomplete exit",
            )
            current = None
            exit_cost = amount
            if step == 512:
                require(
                    sha(b"".join(events[: i + 1])) == summary["costs_sha256"], "wrong screen events"
                )
                screen_end = amount
        else:
            require(
                action in ("restored", "replayed") and step <= 512 and screen_end is None,
                "unknown continuation event",
            )
        consumed = amount
    rate = summary["rate_estimates"]
    require(
        updates == len(hours)
        and screen_end is not None
        and rate["preparation"] == summary["prep"]
        and screen_end + summary["prep"] == rate["start"],
        "wrong clock anchor",
    )
    require(set(range(128, updates, 128)) <= set(pubs), "missing previous grid")
    pending = updates % 128 == 0 and pubs[-1] != updates
    if exit_cost is not None:
        require(not pending, "incomplete grid")
    return dict(
        hours=hours, published=pubs, checkpoint_hours=write, exit_hours=exit_cost, pending=pending
    )
