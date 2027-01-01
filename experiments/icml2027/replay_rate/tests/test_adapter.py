"""Standard-library stand-ins for the driver, rank and replay session."""

from contextlib import contextmanager
from types import FunctionType, SimpleNamespace
import unittest

from replay_rate import _trial


def _bind(fn, **deps):
    clone = FunctionType(fn.__code__, {**fn.__globals__, **deps})
    clone.__kwdefaults__ = fn.__kwdefaults__
    return clone


def _unbound(*args):
    raise AssertionError("driver used an unbound global")


build = _update = _unbound


def _execute(device, emit, *, _limit=120, arithmetic=None):
    device.arithmetic = arithmetic
    machine = build(device, True)
    if device.fault == "rebuild":
        build(device, True)
    for i in range(1, _limit + 1):
        if device.fault == "short" and i == 2:
            break
        if device.fault == "module":
            machine.ddp.module = object()
        if device.fault == "skip":
            i += 1
        record = _update(machine, device, device.cfg, device.clock, device.allocation, i, emit)
        device.report["updates"].append(record)
    return device.report


class Trial(unittest.TestCase):
    def exercise(self, kind="cpu", fault=None, limit=2):
        d = self.device = SimpleNamespace(
            type=kind, fault=fault, cfg=object(), clock=object(), allocation=object(),
            report={"updates": []}, builds=0, sessions=0, active=False, enters=0, exits=0,
        )
        events = []
        emit = events.append
        arithmetic = {} if kind == "cuda" else None
        counts = dict(rows=0, initial=0, reused=0, backward=0)
        if fault == "dirty":
            counts["rows"] = 1
        if fault == "boolean":
            counts["initial"] = False
        if fault == "extra":
            counts["other"] = 0

        def original_build(device, candidate):
            self.assertIs(device, d)
            self.assertIs(candidate, True)
            d.builds += 1
            d.machine = SimpleNamespace(ddp=SimpleNamespace(module=object()))
            return d.machine

        def original_update(machine, target, cfg, clock, allocation, count, sink):
            self.assertIs(machine, d.machine)
            self.assertIs(target, d)
            self.assertIs(cfg, d.cfg)
            self.assertIs(clock, d.clock)
            self.assertIs(allocation, d.allocation)
            self.assertIs(sink, emit)
            self.assertTrue(d.active)
            record = dict(count=count, stamp=object())
            sink(record)
            if fault == "exception":
                raise ArithmeticError("native failure")
            return record

        class Session:
            def __init__(session, module):
                self.assertIs(module, d.machine.ddp.module)
                d.sessions += 1

            def counts(session):
                self.assertFalse(d.active)
                return counts.copy()

            @contextmanager
            def active(session):
                self.assertFalse(d.active)
                d.enters += 1
                d.active = True
                try:
                    yield
                    for key in counts:
                        counts[key] += 2 if key == "rows" else (8 if kind == "cpu" else 64)
                    if fault in counts:
                        counts[fault] += 1 if d.enters == 1 else -1
                finally:
                    d.exits += 1
                    d.active = False

        engine = SimpleNamespace(execute=_execute, build=original_build, _update=original_update)
        result = _trial(engine, _bind, Session, d, emit, arithmetic=arithmetic, limit=limit)
        self.assertIs(result, d.report)
        self.assertIs(d.arithmetic, arithmetic)
        self.assertEqual((d.builds, d.sessions, d.enters, d.exits), (1, 1, limit, limit))
        self.assertEqual(len(events), limit)
        for event, record in zip(events, result["updates"]):
            self.assertIs(event, record)
        self.assertIs(_execute.__globals__["build"], _unbound)
        self.assertIs(_execute.__globals__["_update"], _unbound)

    def test_mirror_and_full_trials(self):
        self.exercise()
        self.exercise("cpu", limit=120)
        self.exercise("cuda", limit=120)

    def test_count_checks_at_each_boundary(self):
        for fault in ("dirty", "boolean", "extra", "rows", "initial", "reused", "backward"):
            with self.subTest(fault=fault), self.assertRaisesRegex(RuntimeError, "counts"):
                self.exercise(fault=fault)
            self.assertLessEqual(self.device.enters, 1)
            self.assertFalse(self.device.active)

    def test_trajectory_guards(self):
        for fault in ("short", "rebuild", "module", "skip"):
            with self.subTest(fault=fault), self.assertRaises(RuntimeError):
                self.exercise(fault=fault)
        with self.assertRaises(ValueError):
            self.exercise("cuda")

    def test_native_exception_exits_scope(self):
        with self.assertRaisesRegex(ArithmeticError, "native failure"):
            self.exercise(fault="exception")
        self.assertFalse(self.device.active)
        self.assertEqual(self.device.exits, 1)
