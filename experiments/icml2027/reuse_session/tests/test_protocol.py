"""No runtime or tensor dependencies. Check cumulative accounting and teardown."""

import ast
from pathlib import Path
from types import SimpleNamespace
from threading import get_ident
import unittest

from reuse_session import Session, _coverage


def work(kind="cuda", enhanced=True, audit=True, completed=1):
    n = 2 * completed
    cuts = completed * (64 if kind == "cuda" else 8)
    return dict(
        kind=kind, enhanced=enhanced, audit=audit, completed=completed,
        decoder=dict(rows=n, initial=cuts, reused=cuts, backward=cuts),
        refreshed=(dict(rows=n, initial=cuts, backward=cuts,
                        refreshes=completed * (224 if kind == "cuda" else 32))
                   if enhanced else None),
        captured=(dict(rows=n, first=n, continuations=62 * completed, replays=62 * completed)
                  if enhanced and kind == "cuda" else None),
        rows=n, audited=n if audit else 0,
    )


class CounterTests(unittest.TestCase):

    def test_private_bindings_cover_source_dependencies(self):
        root = Path(__file__).resolve().parents[2]
        for package in ("generated_device/trajectory.py", "sustained_step/engine.py"):
            source = ast.parse((root / package).read_text())
            fn, = (n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "_update")
            fields = [n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)
                      and isinstance(n.value, ast.Name) and n.value.id == "train"]
            self.assertEqual(fields.count("Targets"), 1)
            self.assertLessEqual(set(fields), {"STEPS", "Batch", "Targets", "gather", "consensus"})

    def test_whole_and_restored(self):
        for kind in ("cpu", "cuda"):
            for enhanced in (False, True):
                for audit in (False, True):
                    for completed in (0, 1, 2, 0, 1) if audit else (0, 1, 2, 120):
                        report = _coverage(**work(kind, enhanced, audit, completed))
                        self.assertEqual(report["audited"], 2 * completed if audit else 0)
                        self.assertEqual(report["teacher_rows"], 2 * completed)
                        self.assertEqual(report["teacher_replays"], 62 * completed
                                         if enhanced and kind == "cuda" else 0)

    def test_missing_or_excess_calls(self):
        for key in ("decoder", "refreshed", "captured"):
            for name in work()[key]:
                for value in (0, False, 10**6, float(work()[key][name])):
                    case = work()
                    case[key][name] = value
                    with self.subTest(key=key, name=name, value=value), self.assertRaises(ValueError):
                        _coverage(**case)
        for invalid in (dict(captured=None), dict(refreshed=None), dict(enhanced=False),
                        dict(rows=1), dict(audit=False), dict(audited=0), dict(completed=True),
                        dict(completed=121), dict(kind="xpu"), dict(enhanced=1)):
            with self.assertRaises(ValueError):
                _coverage(**dict(work(), **invalid))
        with self.assertRaises(ValueError):
            _coverage(**dict(work(completed=0), audited=False))

    def fake(self):
        events = []
        s = Session.__new__(Session)
        s._closed = s._busy = False
        s._thread = get_ident()
        s._audit = True
        s._machine = object()
        s._decoder = object()
        s._encoder = SimpleNamespace(close=lambda: events.append("close"))
        s._completed = 0
        s.check = lambda n: events.append(n)
        return s, events

    def test_memory_limit_preserves_return_and_closes(self):
        s, events = self.fake()
        sentinel = None, None, {"peaks": {"passed": False}}
        s._call = lambda *args: sentinel
        self.assertIs(s.update(None, s._machine), sentinel)
        s.close()
        self.assertEqual(events, [0, "close"])
        self.assertIsNone(s._decoder)
        self.assertIsNone(s._machine)
        with self.assertRaises(ValueError):
            s.update(None, None)

    def test_wrong_machine_or_exception_closes(self):
        def fail(*args):
            raise MemoryError("synthetic")

        for correct in (True, False):
            s, events = self.fake()
            s._call = fail
            with self.assertRaises(MemoryError if correct else ValueError):
                s.update(None, s._machine if correct else None)
            s.close()
            self.assertEqual(events, [0, "close"] if correct else ["close"])
            self.assertIsNone(s._encoder)
            self.assertIsNone(s._decoder)
            self.assertEqual(s._completed, 0)
