"""Optional decoder replay for the generated D2 sustained timing study."""


def _check(counts, completed, segments):
    n = segments * completed
    expected = dict(rows=2 * completed, initial=n, reused=n, backward=n)
    if (type(counts) is not dict or any(type(v) is not int for v in counts.values())
            or counts != expected):
        raise RuntimeError("unexpected decoder replay counts")


def _trial(engine, bind, Session, device, emit, *, arithmetic, limit):
    """Replace two global lookups in a private copy of the sustained driver."""
    if type(limit) is not int or limit not in ((2, 120) if device.type == "cpu" else (120,)):
        raise ValueError("only the CPU witness may use two updates")
    segments = {"cpu": 8, "cuda": 64}[device.type]
    identity = session = None
    completed = 0

    def build(target, candidate):
        nonlocal identity, session
        if identity is not None or target != device or candidate is not True:
            raise RuntimeError("expected one fresh candidate")
        machine = engine.build(target, candidate)
        identity = id(machine), id(machine.ddp.module)
        session = Session(machine.ddp.module)
        _check(session.counts(), 0, segments)
        return machine

    def update(machine, target, cfg, clock, allocation, count, emit):
        nonlocal completed, session
        if (session is None or identity != (id(machine), id(machine.ddp.module))
                or target != device or type(count) is not int or count != completed + 1):
            raise RuntimeError("unexpected replay machine or update order")
        _check(session.counts(), completed, segments)
        with session.active():
            record = engine._update(machine, target, cfg, clock, allocation, count, emit)
        _check(session.counts(), count, segments)
        completed = count
        if count == limit:
            session = None  # Let execute release the machine before its final barrier.
        return record

    execute = bind(engine.execute, build=build, _update=update)
    try:
        report = execute(device, emit, _limit=limit, arithmetic=arithmetic)
        if completed != limit:
            raise RuntimeError("incomplete replay trajectory")
        return report
    finally:
        session = None


def _run(device, emit, *, arithmetic=None, _limit=120):
    from confirmation_training.binding import bind
    from replay_row import Session
    from sustained_step import engine

    return _trial(engine, bind, Session, device, emit, arithmetic=arithmetic, limit=_limit)


def run(device, emit, *, arithmetic=None):
    """Use the caller's strict settings, verified arithmetic and process group."""
    return _run(device, emit, arithmetic=arithmetic)
