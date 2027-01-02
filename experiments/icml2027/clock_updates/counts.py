"""Private integer-only coverage receipts for the generated D2 schedule."""

from stable_device.entry import require


def observe(shift, clocked, witness, before, visits):
    """Collect actual table derivatives in both arms and candidate row activity."""
    record = dict(shift=shift, clocked=int(clocked))
    for key in ("backward", "empty", "empty_replay"):
        record[key] = witness[key] - before[key]
    require(len(visits) == (2 if clocked else 0), "missing or extra clock scope")
    for slot, (head, clock) in enumerate(visits):
        for name in ("forward", "replay", "projections", "casts", "backward"):
            record[f"head{slot}_{name}"] = getattr(head, name)
        for name in ("forward", "replay", "gaussians", "clock_builds", "seed_builds"):
            record[f"clock{slot}_{name}"] = getattr(clock, name)
    return record


def _expected(kind, rank, shift, clocked):
    # Derive row membership independently of the tensors and the loss.
    tiny = kind == "cpu"
    world, cuts, width, answer = (2, 4, 256, 16) if tiny else (8, 32, 131072, 64)
    record = dict(shift=shift, clocked=int(clocked), backward=0, empty=0, empty_replay=0)
    for slot in (0, 1):
        sparse = (rank + slot * world == shift % 4 if tiny else
                  (rank - shift) % world in (4 * slot, 4 * slot + 2))
        active = 1 if sparse else max(cuts, width // 256)
        empty = cuts - 1 if sparse else 0
        record["backward"] += active
        record["empty"] += empty
        record["empty_replay"] += empty
        if clocked:
            head = dict(forward=active + empty, replay=active + empty,
                        projections=2 * (answer if sparse else width), casts=1, backward=1)
            clock = dict(forward=2 * cuts, replay=2 * cuts, gaussians=2 * cuts,
                         clock_builds=2, seed_builds=1)
            for label, group in (("head", head), ("clock", clock)):
                record.update({f"{label}{slot}_{key}": value for key, value in group.items()})
    return record


def verify(kind, limit, peers):
    """Fail closed on missing peers, serial rows, restarts or changed work."""
    require(kind in ("cpu", "cuda") and (limit is None or type(limit) is int
            and (limit == 120 or kind == "cpu" and limit == 2)), "wrong study")
    world = 2 if kind == "cpu" else 8
    schedule = ([(shift, flag) for flag in (False, True) for shift in (0, 1, 1)]
                if limit is None else [(shift, True) for shift in range(limit)])
    require(type(peers) is list and len(peers) == world, "missing clock peers")
    for rank, (owner, records) in enumerate(peers):
        require(type(owner) is int and rank == owner and type(records) is list
                and len(records) == len(schedule), "wrong rank or incomplete trajectory")
        for record, (shift, flag) in zip(records, schedule, strict=True):
            require(type(record) is dict and all(type(x) is int for x in record.values())
                    and record == _expected(kind, rank, shift, flag),
                    "changed clock or vocabulary coverage")
