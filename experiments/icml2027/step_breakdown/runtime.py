"""Opt-in observer for a fresh sustained_step execution. No model or device imports here."""

from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from types import SimpleNamespace

from . import FIRST, LAST, Visit, _check, _children, summarize, verify_rank


class _Marks:
    """Materialize all marks before _update's existing device sync and barrier."""

    def __init__(self, device, cuda):
        self.device, self.cuda = device, cuda
        self.tiny = device.type == "cpu"
        self.used = 0
        self.limit = 96 if self.tiny else 768
        if self.tiny:
            return
        _check(device.type == "cuda" and device.index is not None, "expected indexed CUDA")
        self.stream = cuda.default_stream(device)
        self._default()
        self.events = [cuda.Event(enable_timing=True) for _ in range(self.limit)]
        for event in self.events:
            event.record(self.stream)

    def _default(self):
        _check(self.cuda.current_device() == self.device.index
               and self.cuda.current_stream(self.device) == self.stream,
               "changed marker stream or device")

    def mark(self):
        _check(self.used < self.limit, "extra segment event")
        self.used += 1
        if self.tiny:
            return perf_counter_ns()
        self._default()
        event = self.events[self.used - 1]
        event.record(self.stream)
        return event

    def finish(self, timer, rows):
        _check(len(rows) == 2 and self.used == self.limit, "missing rows or events")
        if not self.tiny:
            self._default()
            _check(timer.stream == self.stream, "parent on another stream")
        for slot, row in enumerate(rows):
            for i, key in enumerate(("forward", "replay"), 2 + 4 * slot):
                start, _ = timer.samples[i]
                if self.tiny:
                    seconds = lambda end, a=start: (end - a) / 1e9
                else:
                    seconds = lambda end, a=start: a.elapsed_time(end) / 1000.
                row[key] = row[key].finish(seconds)
        return rows


@contextmanager
def _wrap(owner, name, enter):
    original = getattr(owner, name)
    _check(name not in vars(owner) and getattr(original, "__self__", None) is owner,
           "expected an unmodified bound method")

    def measured(*args, **kwargs):
        with enter(args):
            return original(*args, **kwargs)

    setattr(owner, name, measured)
    try:
        yield
    finally:
        delattr(owner, name)


@contextmanager
def _observe(net, linked, marks):
    """Install instance overrides inside an entered row scope, across its entire backward."""
    lease = net._lease
    req = net._candidate
    segment = 64 if marks.tiny else 4096
    _check(net._in_row and lease is not None and not lease.entered and not lease.forward_done
           and req.device == marks.device and req.arm == "D2" and req.segment == segment
           and req.width == (256 if marks.tiny else 131072), "unexpected row lease")
    before = net.witness.copy()
    row = dict(linked=linked, forward=Visit(marks.mark), replay=Visit(marks.mark))

    def visitor():
        _check(lease is net._lease and lease.entered and net._in_row, "escaped row")
        return row["replay" if lease.forward_done else "forward"]

    def prepare(args):
        # Prefix length from the immutable page metadata. No tensor read.
        _check(len(args) == 5, "changed segment preparation")
        pages = 0 if args[4] is None else args[4].keys.size(1)
        index, remainder = divmod(pages * 16, segment)
        _check(remainder == 0, "misaligned incoming prefix")
        return visitor().prepare(index)

    with ExitStack() as stack:
        stack.enter_context(_wrap(net, "prepare", prepare))
        stack.enter_context(_wrap(net, "denoise", lambda _: visitor().denoise()))
        stack.enter_context(_wrap(net.copy_head, "loss", lambda _: visitor().loss()))
        yield row
    _check(net._lease is lease and lease.forward_done and lease.ce_backward,
           "incomplete observed row")
    delta = net.witness - before
    row["ce"] = [lease.counts.forward, lease.counts.replay,
                 delta["empty"], delta["empty_replay"], delta["backward"]]


def _tiny(count, rank, sections, rows):
    """CPU structural check. Never interpret this as hardware evidence."""
    _check(len(rows) == 2 and len(sections) == 10, "missing mirror row or phase")
    for slot, row in enumerate(rows):
        linked = rank + 2 * slot == (count - 1) % 4
        expected = [4, 4, 3, 3, 1] if linked else [4, 4, 0, 0, 4]
        _check(row["linked"] is linked and row["ce"] == expected, "wrong mirror role or CE")
        for i, key in enumerate(("forward", "replay"), 2 + 4 * slot):
            _children(row[key], sections[i], key == "replay", segments=4)


def _timed(engine, bind, marks, count, collected):
    """Private references to the same row lifetime, timing and post-step gather."""
    rows = []

    class Captured(engine._Rows):
        @contextmanager
        def row(self, ddp, members, *args):
            with super().row(ddp, members, *args):
                task = self.data.rows[members[0]]["task"]
                _check(task in ("plain", "linked"), "wrong generated task")
                with _observe(ddp.module, task == "linked", marks) as row:
                    yield
                rows.append(row)

    class Timed(engine.Sections):
        def finish(self):
            # Called after the normal clock.stop, MAX and memory sample.
            return super().finish(), marks.finish(self, rows)

    def gather(item):
        # Keep the original collective count. Strip private markers immediately
        # so neither the progress event nor the ordinary report contains them.
        parts = engine.train.gather(item)
        _check(not collected and len(parts) == (2 if marks.tiny else 8), "wrong collection")
        result = []
        for rank, (worker, elapsed, (sections, detail)) in enumerate(parts):
            _check(worker["rank"] == rank, "changed rank order")
            if marks.tiny:
                _tiny(count, rank, sections, detail)
            else:
                verify_rank(count, rank, worker["seconds"], sections, detail)
            collected.append(detail)
            result.append((worker, elapsed, sections))
        return result

    training = SimpleNamespace(**{k: getattr(engine.train, k)
                                  for k in ("STEPS", "Batch", "Targets", "consensus")},
                               gather=gather)
    return bind(engine._update, _Rows=Captured, Sections=Timed, train=training)


class Profile:
    """One uninterrupted trial. Keep samples private and publish aggregates only."""

    def __init__(self):
        self.samples = []

    def update(self, machine, device, cfg, clock, allocation, count, emit):
        from confirmation_training.binding import bind
        from sustained_step import engine

        args = machine, device, cfg, clock, allocation, count, emit
        if not FIRST <= count <= LAST:
            return engine._update(*args)
        _check(count == FIRST + len(self.samples), "missing or repeated sampled update")
        detail = []
        marks = _Marks(device, engine.torch.cuda)
        try:
            record = _timed(engine, bind, marks, count, detail)(*args)
        finally:
            # Do not keep events alive in a transient bound class reference cycle.
            if not marks.tiny:
                marks.events.clear()
        _check(len(detail) == len(record["workers"]), "missing peer breakdown")
        workers = [dict(rank=w["rank"], seconds=w["seconds"]) for w in record["workers"]]
        self.samples.append(dict(count=count, seconds=record["seconds"], workers=workers,
                                 sections=record["sections"], breakdown=detail))
        return record

    def summary(self):
        return summarize(self.samples)


def run(device, emit, *, arithmetic=None):
    """Mirror sustained_step.run, returning its ordinary report and a private profile."""
    from confirmation_training.binding import bind
    from sustained_step import engine

    profile = Profile()
    report = bind(engine.execute, _update=profile.update)(device, emit, arithmetic=arithmetic)
    _check(len(profile.samples) == LAST - FIRST + 1, "missing sampled interval")
    if device.type == "cuda":
        profile.summary()
    return report, profile
