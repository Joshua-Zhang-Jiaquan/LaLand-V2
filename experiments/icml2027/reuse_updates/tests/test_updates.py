"""Exercise the actual private bindings with generated lifecycle sentinels only."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from reuse_updates import _Trial, _plan, _run as _run_timing, _verify
from reuse_updates.smoke import _prefix, _start
from stable_device.entry import bind


class Witnesses:
    def _check(self):
        raise AssertionError("Inspector was bypassed")


def build(device, candidate, directory=None):
    assert candidate is True and all(s.closed for s in device.sessions)
    return SimpleNamespace(ddp=SimpleNamespace(module=object()), opt=object(), teacher=object(),
                           candidate=True, restored=directory is not None, device=device)


def _update(machine, device, cfg, clock, observer, index, *rest):
    if device.failure == "body":
        raise RuntimeError("body")
    if device.failure == "memory":
        return None, None, "memory-limit"
    if device.failure == "stale":
        machine.opt = object()
    if isinstance(observer, Witnesses):
        return (index, observer._check()), {}, None
    emit, = rest
    emit(index)
    return index


def _run(device, emit):
    auditor = Witnesses()

    def one(machine, name, index):
        record, _, reason = _update(machine, device, None, None, auditor, index, None, {})
        emit(reason or name)
        if reason:
            raise RuntimeError(reason)
        return record

    result = []
    for enhanced, prefix in ((False, "n"), (True, "c")):
        machine = build(device, enhanced)
        result.append(one(machine, prefix + "1", 10883))
        assert not device.sessions[-1].closed
        result.append(one(machine, prefix + "2", 10884))
        machine = build(device, enhanced, "saved")
        result.append(one(machine, prefix + "r", 10884))
        assert device.sessions[-1].closed
    return result


# Keep the frozen strict Inspector's two private dependency lookups.
def run(device, emit):
    return _run(device, emit)


def inspector(device, emit):
    class Inspector(Witnesses):
        def _check(self):
            return "inspected"

    six = bind(_run, Witnesses=Inspector)
    return bind(run, _run=six)(device, emit), ["inventory"]


def execute(device, emit, *, arithmetic, _limit):
    assert arithmetic is device.arithmetic
    machine = build(device, True)
    results = []
    for count in range(1, _limit + 1):
        if device.failure == "skip":
            count += 1
        if device.failure == "partial":
            return []
        results.append(_update(machine, device, None, None, None, count, emit))
    assert device.sessions[-1].closed
    return results


class Session:
    def __init__(self, machine, *, enhanced, audit):
        self.enhanced, self.audit, self.restored = enhanced, audit, machine.restored
        self.closed = False
        self.checked = []
        self.device = machine.device
        self.device.sessions.append(self)

    def check(self, completed):
        assert not self.closed and type(completed) is int and completed == len(self.checked)
        self.checked.append(completed)
        if self.device.failure == "check" + str(completed):
            raise RuntimeError(self.device.failure)

    def update(self, fn, machine, *args):
        assert not self.closed and fn is _update and self.audit == isinstance(args[3], Witnesses)
        return fn(machine, *args)

    def close(self):
        assert not self.closed
        self.closed = True


def make(limit=None, failure=None):
    device = SimpleNamespace(type="cpu", failure=failure, sessions=[], arithmetic=object())
    return _Trial(sys.modules[__name__], device, Session, lambda: None, limit)


class TestUpdates(unittest.TestCase):
    def test_fresh_and_restored(self):
        original = (build, _update, _run, run, Witnesses)
        trial, events = make(), []
        report, parts = trial.execute(events.append, inspector=inspector)
        self.assertEqual(events, ["n1", "n2", "nr", "c1", "c2", "cr"])
        self.assertEqual(report, [(i, "inspected") for i in (10883, 10884, 10884)] * 2)
        self.assertEqual(parts, ["inventory"])
        self.assertEqual([(s.enhanced, s.restored, s.checked) for s in trial.device.sessions],
                         [(False, False, [0, 1, 2]), (False, True, [0, 1]),
                          (True, False, [0, 1, 2]), (True, True, [0, 1])])
        self.assertTrue(all(s.audit and s.closed for s in trial.device.sessions))
        self.assertEqual(original, (build, _update, _run, run, Witnesses))

    def test_timing(self):
        for count in (2, 120):
            trial, events = make(count), []
            obs = trial.execute(events.append, arithmetic=trial.device.arithmetic)
            self.assertEqual(obs, list(range(1, count + 1)))
            self.assertEqual(events, obs)
            session, = trial.device.sessions
            self.assertTrue(session.closed and session.enhanced and not session.audit)
            self.assertEqual(session.checked, [0] + obs)

    def test_abort(self):
        for cause in ("check0", "check1", "body", "skip", "partial", "stale"):
            with self.subTest(cause=cause), self.assertRaises((ValueError, RuntimeError)):
                trial = make(2, cause)
                trial.execute(lambda _: None, arithmetic=trial.device.arithmetic)
            self.assertTrue(trial.device.sessions[0].closed)
            self.assertIsNone(trial.active)
        trial, events = make(failure="memory"), []
        with self.assertRaisesRegex(RuntimeError, "memory-limit"):
            trial.execute(events.append, inspector=inspector)
        self.assertEqual(events, ["memory-limit"])
        self.assertTrue(trial.device.sessions[0].closed)
        self.assertEqual(trial.device.sessions[0].checked, [0])

    def test_reject_invalid_timing_before_import(self):
        for kind, limit, proof in (("cpu", 1, None), ("cpu", None, None), ("cpu", 2, {}),
                                   ("cuda", 2, {"passed": True}), ("cuda", 120, None),
                                   ("cuda", 120, {"passed": False})):
            with self.assertRaises(ValueError):
                _run_timing(SimpleNamespace(type=kind), None, arithmetic=proof, _limit=limit)

    def test_all_peers_required(self):
        for kind, limit, count in (("cpu", None, 2), ("cuda", 120, 8)):
            rows = [dict(rng=True, sessions=_plan(limit)) for _ in range(count)]
            _verify(kind, limit, rows)
            for key, value in (("rng", False), ("sessions", [])):
                with self.assertRaises(ValueError):
                    _verify(kind, limit, rows[:-1] + [dict(rows[-1], **{key: value})])
            with self.assertRaises(ValueError):
                _verify(kind, limit, rows[:-1])

    def test_smoke_prefix(self):
        for flag in (False, True):
            compile(_start(flag), "gloo", "exec")
        proof = dict(torch="fake", initial={}, settings="", updates={})
        result = dict(proof, allocation=None, updates=[])
        for i in (1, 2):
            state = dict(count=i)
            proof["updates"][f"c{i}"] = dict(state=dict(state, preclip="extra"),
                                              metrics={}, identity=dict(data="pin"))
            result["updates"].append(dict(step=10882+i, count=i, data="pin",
                                          metrics={}, state=state))
        events = [dict(event="update", **row) for row in result["updates"]]
        _prefix(proof, result, events, True)
        _prefix(proof, result, [], False)
        with self.assertRaises(ValueError):
            _prefix(proof, result, [], True)
        bad = deepcopy(result)
        bad["updates"][1]["state"]["count"] = 1
        with self.assertRaises(ValueError):
            _prefix(proof, bad, [], False)

    def test_real_update_signatures(self):
        import ast

        root = Path(__file__).resolve().parents[2]
        for f, expected in (("generated_device/trajectory.py", "auditor step store prior"),
                            ("sustained_step/engine.py", "allocation count emit")):
            tree = ast.parse((root / f).read_bytes())
            update, = (n for n in tree.body if isinstance(n, ast.FunctionDef)
                       and n.name == "_update")
            self.assertEqual([a.arg for a in update.args.args],
                             ("machine device cfg clock " + expected).split())
