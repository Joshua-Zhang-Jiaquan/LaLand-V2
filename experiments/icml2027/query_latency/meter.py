"""Untimed call observations without installing hooks on either frozen network."""

from contextlib import contextmanager
import sys

from read_time_131 import QueryView
from . import check, wire


def expected(n):
    # Initial cursor, committed/read width in blocks, commit-only, refiner calls,
    # actual inner query projections. The 32nd ID is still pending at cursor 3871.
    return [[0, 120, True, 0, 0], [3840, 1, False, 1, n],
            [3871, 1, True, 0, 0], [3872, 1, False, 1, n]]


@contextmanager
def opened(prepared, n):
    """Install the rounds view on one private F2 cursor before its first commit."""
    with prepared() as reader:
        inner = reader._get()
        net = inner.net
        check(inner.position == 0 and net.cfg.location == "local", "unexpected cursor")
        inner.net = QueryView(net, n)
        try:
            yield reader
        finally:
            inner.net = net


class _Calls:
    def __init__(self, reader, explicit):
        self.reader = reader
        self.rounds = explicit
        self.rows = []

    def prepare(self, args):
        b, width, slots = args["blocks"].shape
        commit = args["commit_only"]
        extra = args["kwargs"]
        diag = None if self.rounds is None else {"rounds": self.rounds}
        check((b, slots) == (1, 32) and args["diagnostics"] == diag and
              not args["training_labels"] and extra["seeds"] == 42 and
              extra.get("read_only", False) is (not commit), "changed causal preparation")
        self.rows.append([self.reader.position, width, commit, 0, 0])

    def refine(self, args):
        check(self.rows and self.rows[-1][0] == self.reader.position
              and args["offset"] * 32 == self.reader.position
              and args["rounds"] == self.rounds and args["teacher"] is None
              and tuple(args["plan"].shape[:3]) == (1, 1, 32), "unexpected refiner")
        self.rows[-1][3] += 1

    def query(self, args):
        check(self.rows and self.rows[-1][0] == self.reader.position
              and self.rows[-1][3] == 1 and tuple(args["input"].shape[:3]) == (1, 1, 32),
              "unbound query projection")
        self.rows[-1][4] += 1


@contextmanager
def observe(control, prepared, n):
    """Trace the independent native reader and explicit prepared view in lockstep."""
    inner = prepared._get()
    check(type(inner.net) is QueryView and inner.net.n == n and sys.getprofile() is None,
          "wrong query view or active profiler")
    events, calls = {}, {}
    for key, reader, net, rounds in (("control", control, control.net, None),
                                    ("prepared", inner, inner.net._net, n)):
        observer = _Calls(reader, rounds)
        calls[key] = observer.rows
        for method, listener in ((net.prepare, observer.prepare),
                                 (net.refiner.forward, observer.refine),
                                 (net.refiner.query.forward, observer.query)):
            events.setdefault(method.__func__.__code__, {})[id(method.__self__)] = listener

    def record(frame, event, arg):
        if event == "call" and (owners := events.get(frame.f_code)):
            args = frame.f_locals
            if callback := owners.get(id(args["self"])):
                callback(args)

    try:
        sys.setprofile(record)
        yield calls
        check(sys.getprofile() is record, "interrupted profiling")
    finally:
        sys.setprofile(None)
    check(all(wire(v) == wire(expected(n)) for v in calls.values()), "wrong block query counts")
