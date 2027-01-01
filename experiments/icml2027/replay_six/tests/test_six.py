"""Use the real strict inspector with synthetic in-memory collaborators only."""

import builtins
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from types import CodeType, FunctionType, SimpleNamespace
import unittest

from replay_six import _Path, _verify, expected_history, per_update
from stable_device import checks, diagnose


EXACT = dict(exact=True, passed=True, max_abs=0.0, max_fraction=0.0)
ITEM = dict(sha256="1" * 64, elements=1, tensors=1)


class Witnesses:
    def __init__(self):
        self.pins = {}
        self.rank = 0

    def _check(self, key, values, store, prior):
        if store:
            self.pins[store, key] = ("unused", ITEM["sha256"])
        return ITEM.copy(), {p: EXACT for p in prior}


class Session:
    def __init__(self, module):
        self.net = module

    def counts(self):
        return self.net.stats

    @contextmanager
    def active(self):
        assert not self.net.active
        self.net.active = True
        try:
            yield
        finally:
            self.net.active = False


def build(device, candidate, directory=None):
    assert candidate is True
    net = SimpleNamespace(active=False, stats=dict.fromkeys(per_update("cpu"), 0))
    return SimpleNamespace(ddp=SimpleNamespace(module=net), opt=object(), candidate=candidate)


def _step(ddp, opt, device):
    net = ddp.module
    device.steps.append(net.active)
    if net.active:
        for k, v in per_update("cpu").items():
            net.stats[k] += v


def _update(machine, device):
    assert not machine.ddp.module.active
    _step(machine.ddp, machine.opt, device)
    assert not machine.ddp.module.active
    if device.failure and len(device.steps) == 4:
        return None, None, "memory-limit"
    return {"state": dict.fromkeys(checks.KEYS[1:], ITEM), "local": [ITEM, ITEM]}, None, None


def _run(device, emit):
    records, inspector = {}, Witnesses()

    def one(machine, name, store, prior):
        record, _, reason = _update(machine, device)
        emit(reason or name)
        if reason:
            raise RuntimeError(reason)
        records[name] = record
        for k in checks.KEYS:
            inspector._check(k, b"fake", store, prior)

    for integrated in (False, True):
        m = build(device, integrated)
        if integrated:
            one(m, "c1", None, ("n1",))
            one(m, "c2", "c2", ("n2",))
            one(build(device, True, "saved"), "cr", None, ("n2", "c2"))
        else:
            one(m, "n1", "n1", ())
            one(m, "n2", "n2", ())
            one(build(device, False, "saved"), "nr", None, ("n2",))
    comparisons = dict.fromkeys(checks.PAIRS, dict(tensors=EXACT))
    return dict(world=2, updates=records, comparisons=comparisons)


def run(device, emit):
    return _run(device, emit)


def _fake_worker(device, repeats):
    def repeat(path, values, *, category, expected, observed):
        assert list(values) == [b"fake"] and expected == ITEM["sha256"]
        repeats.append(category)
        detail = dict(**ITEM, **EXACT, category=category, different_tensors=0, different_elements=0,
                      failed_tensors=0, violations=0, first_failure=None, worst_failure=None,
                      reference_l2=1.0, current_l2=1.0, error_l2=0.0, relative_l2=0.0)
        del detail["sha256"]
        return SimpleNamespace(comparison=observed, public=lambda: detail)

    def gather(history):
        return [history, {pair: {"local": row["local"]} for pair, row in history.items()}]

    # Only this private function resolves the three local imports to in-memory fakes.
    source = sys.modules[__name__]
    modules = dict(
        generated_device=SimpleNamespace(
            trajectory=source, compare=SimpleNamespace(_parts=lambda data: [(True, data)])),
        training=SimpleNamespace(train=SimpleNamespace(gather=gather)),
        witness_detail=SimpleNamespace(compare=repeat),
    )
    imports = dict(vars(builtins), __import__=lambda name, *args: modules[name])
    fn = diagnose.witnessed
    clone = FunctionType(fn.__code__, dict(fn.__globals__, __builtins__=imports))
    path = _Path(source, device, Session, lambda: None)
    return path, path.attach(clone)


class TestSix(unittest.TestCase):
    def test_full_witness_loop_and_scopes(self):
        original = diagnose.bind, build, _run, _step, _update, Witnesses
        device = SimpleNamespace(type="cpu", failure=False, steps=[])
        repeats, emitted = [], []
        path, execute = _fake_worker(device, repeats)
        report, parts = execute(device, emitted.append)
        self.assertEqual((diagnose.bind, build, _run, _step, _update, Witnesses), original)
        self.assertEqual(emitted, ["n1", "n2", "nr", "c1", "c2", "cr"])
        self.assertEqual(device.steps, [False] * 3 + [True] * 3)
        self.assertEqual(path.history, expected_history("cpu"))
        self.assertEqual(path.history[0][-1], dict(rows=4, initial=16, reused=16, backward=16))
        expected = list(checks.KEYS) * 3 + [k for k in checks.KEYS for _ in range(2)]
        self.assertEqual(repeats, expected)
        self.assertEqual(len(parts), 2)
        checks.comparisons(report, parts)

    def test_memory_stop_survives(self):
        device = SimpleNamespace(type="cpu", failure=True, steps=[])
        _, execute = _fake_worker(device, [])
        emitted = []
        with self.assertRaisesRegex(RuntimeError, "memory-limit"):
            execute(device, emitted.append)
        self.assertEqual(emitted, ["n1", "n2", "nr", "memory-limit"])

    def test_all_ranks_including_restore(self):
        self.assertEqual(per_update("cuda"), dict(rows=2, initial=64, reused=64, backward=64))
        for kind, size in (("cpu", 2), ("cuda", 8)):
            good = [dict(counts=expected_history(kind), rng=True) for _ in range(size)]
            _verify(kind, good)
            for key in per_update(kind):
                bad = deepcopy(good)
                bad[-1]["counts"][1][1][key] -= 1
                with self.assertRaises(ValueError):
                    _verify(kind, bad)
            with self.assertRaises(ValueError):
                _verify(kind, good[:-1])
            stale = deepcopy(good)
            stale[0]["counts"][1][0] = per_update(kind)
            with self.assertRaises(ValueError):
                _verify(kind, stale)
            good[0]["rng"] = False
            with self.assertRaises(ValueError):
                _verify(kind, good)

    def test_source_binding(self):
        path = Path(__file__).resolve().parents[2] / "generated_device/trajectory.py"
        code = compile(path.read_bytes(), str(path), "exec")
        routines = {c.co_name: c for c in code.co_consts if type(c) is CodeType}
        self.assertTrue({"Witnesses", "build"} <= set(routines["_run"].co_names))
        nested, = (c for c in routines["_run"].co_consts
                   if type(c) is CodeType and c.co_name == "one")
        self.assertIn("_update", nested.co_names)
        self.assertIn("_step", routines["_update"].co_names)
        self.assertIn("_run", routines["run"].co_names)
