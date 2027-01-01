"""Small dependency and receipt controls. No ML imports, workers or subprocesses."""

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
from types import CodeType, SimpleNamespace
import unittest

from replay_audit import _adapt, _encode, _summary, _verify_counts, bind


def totals(n):
    return dict(rows=n * 2, initial=n * 8, reused=n * 8, backward=n * 8)


class Fake:
    def __init__(self, student):
        self.student = student
        self.count = totals(0)

    def counts(self):
        return self.count

    @contextmanager
    def active(self):
        assert not self.student.active
        self.student.active = True
        try:
            yield
            self.count.update(totals(self.count["rows"] // 2 + 1))
        finally:
            self.student.active = False


def build(device, candidate, directory=None):
    assert candidate is True and device.type == "cpu"
    return SimpleNamespace(
        ddp=SimpleNamespace(module=SimpleNamespace(active=False)),
        candidate=candidate, restored=directory is not None,
    )


def _update(machine, step):
    return (step, machine.ddp.module.active, machine.restored), None, None


def _run(device):
    def one(machine, step):
        return _update(machine, step)[0]

    result = []
    for path in (False, True):
        machine = build(device, path)
        result.extend([one(machine, 1), one(machine, 2), one(build(device, path, "saved"), 2)])
    return result


def run(device):
    return _run(device)


def sample():
    histories = [[totals(i) for i in seq] for seq in ((0, 1, 2), (0, 1))]
    return dict(
        exact=True, passed=True, instrumented=[], torch="fixture",
        comparisons={str(i): dict(exact=True, passed=True) for i in range(5)},
        updates={name: dict(metrics=dict(objective=1.)) for name in ("n1", "n2")},
        replay_counters=histories, raw="test-only",
    )


class TestAudit(unittest.TestCase):
    def test_active_scope_and_restart(self):
        after_calls = []

        def after(machine, record):
            self.assertFalse(machine.ddp.module.active)
            after_calls.append(record)

        source = sys.modules[__name__]
        original = build, _update, _run, run
        runner, histories = _adapt(source, Fake, after)
        results = runner(SimpleNamespace(type="cpu"))
        self.assertEqual((build, _update, _run, run), original)
        self.assertEqual(results, [(step, active, restored) for active in (False, True)
                                  for step, restored in ((1, False), (2, False), (2, True))])
        self.assertEqual(after_calls, results[3:])
        self.assertEqual(histories, sample()["replay_counters"])
        _verify_counts(histories)

    def test_no_fallback_or_stale_counters(self):
        for name in ("rows", "initial", "reused", "backward"):
            for slot in (0, 1):
                h = sample()["replay_counters"]
                h[slot][1][name] = 0
                with self.assertRaises(ValueError):
                    _verify_counts(h)
        h = sample()["replay_counters"]
        h[1][0]["initial"] = False
        with self.assertRaises(ValueError):
            _verify_counts(h)
        h[1][0] = totals(2)
        with self.assertRaises(ValueError):
            _verify_counts(h)

    def test_private_fingerprint(self):
        payload = sample()
        reference = deepcopy(payload)
        del reference["replay_counters"]
        pin = sha256(_encode(reference)).hexdigest()
        summary = bind(_summary, base=SimpleNamespace(DRIVERS=[None, pin]))
        result = summary(payload)
        self.assertEqual(result["witness_sha256"], pin)
        self.assertEqual(payload, sample())
        self.assertNotIn(b"test-only", _encode(result))
        self.assertNotIn("updates", result)
        for key, value in (("raw", "changed"), ("exact", False), ("instrumented", [1]),
                           ("replay_counters", [])):
            with self.assertRaises(ValueError):
                summary(dict(payload, **{key: value}))

    def test_real_lookup_points_without_importing_the_driver(self):
        def names(path, *scope):
            source = Path(__file__).resolve().parents[2] / path
            code = compile(source.read_bytes(), str(source), "exec")
            for name in scope:
                code, = (c for c in code.co_consts if type(c) is CodeType and c.co_name == name)
            return set(code.co_names)

        file = "generated_device/trajectory.py"
        self.assertIn("_run", names(file, "run"))
        self.assertIn("build", names(file, "_run"))
        self.assertIn("_update", names(file, "_run", "one"))
        self.assertIn("run", names("generated_step/driver.py", "_rank"))
        self.assertTrue({"START", "os"} <= names("generated_step/local.py", "launch"))
