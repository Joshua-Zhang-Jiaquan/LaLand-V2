"""Generated records and injected failures only."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from bounded_log import Journal, LogFailure, TailError, _open


class Stream:
    """Wrap a real temporary file, with a deterministic gate on a chosen operation."""

    def __init__(self, block=None, fail=None):
        self.block = block
        self.fail = fail
        self.entered = threading.Event()
        self.release = threading.Event()
        self.threads = set()
        self.calls = []

    def open(self, path):
        self.file = _open(path)
        return self

    def __getattr__(self, name):
        return getattr(self.file, name)

    def _step(self, operation):
        self.calls.append(operation)
        if self.block == operation:
            self.entered.set()
            if not self.release.wait(5):
                raise TimeoutError("gate not released")
        if self.fail == operation:
            raise OSError(f"injected {operation} failure")

    def write(self, data):
        self.threads.add(threading.current_thread())
        self._step("write")
        if self.fail == "short":
            return self.file.write(data[:-1])
        return self.file.write(data)

    def flush(self):
        self._step("flush")
        self.file.flush()

    def fsync(self, fd):
        self._step("fsync")
        if fd != self.file.fileno():
            raise AssertionError("wrong descriptor")

    def close(self):
        self.file.close()
        self._step("close")


class Bounded(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "records.jsonl"

    def rows(self):
        return [json.loads(line) for line in self.path.read_bytes().splitlines()]

    def test_synchronous_default_and_events(self):
        stream = Stream()
        with patch("bounded_log._open", stream.open), patch("bounded_log.os.fsync", stream.fsync):
            with Journal(self.path) as log:
                self.assertEqual(log.append({"n": 1}), 1)
                self.assertEqual(log.metrics()["flushed"], 1)
                self.assertEqual(log.append({"n": 2}, kind="control"), 2)
                self.assertEqual(log.append({"n": 3}, kind="checkpoint", fsync=True), 3)
                self.assertEqual(log.metrics()["synced"], 3)
                self.assertEqual(log.append({"n": 4}, kind="terminal"), 4)
                with self.assertRaises(RuntimeError):
                    log.append({})
            self.assertEqual(log.close(), 4)
            self.assertEqual(stream.threads, {threading.current_thread()})
            self.assertEqual(stream.calls.count("fsync"), 1)
            self.assertEqual(stream.calls[-1], "close")
            self.assertFalse(log.metrics()["asynchronous"])
            self.assertEqual(self.rows(), [{"n": i} for i in range(1, 5)])

    def test_blocked_snapshot_capacity_and_drain(self):
        stream = Stream(block="write")
        row = {"n": [1, {"s": "中文\n"}]}
        with patch("bounded_log._open", stream.open), Journal(self.path, asynchronous=True, capacity=2) as log:
            try:
                self.assertEqual(log.append(row), 1)
                self.assertTrue(stream.entered.wait(3))
                row["n"][1]["s"] = "later"
                self.assertEqual(log.append({"n": 2}), 2)
                self.assertEqual(log.metrics()["accepted"], 2)
                self.assertEqual(log.metrics()["flushed"], 0)
            finally:
                stream.release.set()
            log.barrier()
            self.assertEqual(self.rows(), [{"n": [1, {"s": "中文\n"}]}, {"n": 2}])
            for i in range(3, 100):
                log.append({"n": i})
        m = log.metrics()
        self.assertEqual((m["accepted"], m["flushed"], m["peak_outstanding"]), (99, 99, 2))
        self.assertEqual(m["accepted_bytes"], self.path.stat().st_size)
        self.assertEqual(self.rows()[2:], [{"n": i} for i in range(3, 100)])
        self.assertEqual(len(stream.threads), 1)
        self.assertTrue(all(not thread.is_alive() for thread in stream.threads))
        for key in ("serialization_ns", "writer_service_ns", "writer_max_ns", "barrier_wait_ns"):
            self.assertGreater(m[key], 0)

    def gated(self, stream, run, inspect):
        """The producer owns the journal. The observer releases the gate only after inspection."""
        state = {}
        done = threading.Event()

        def producer():
            try:
                with Journal(self.path, asynchronous=True, capacity=1) as log:
                    state["log"] = log
                    state["result"] = run(log)
            except BaseException as exc:
                state["failure"] = exc
            finally:
                done.set()

        with patch("bounded_log._open", stream.open), patch("bounded_log.os.fsync", stream.fsync):
            worker = threading.Thread(target=producer)
            worker.start()
            try:
                self.assertTrue(stream.entered.wait(3))
                inspect(state["log"])
                self.assertNotIn("result", state)
                self.assertFalse(done.is_set())
            finally:
                stream.release.set()
                worker.join(5)
            self.assertFalse(worker.is_alive())
            self.assertTrue(state["log"].metrics()["closed"])
        return state

    def test_no_early_confirmation_at_event_or_barrier(self):
        for kind, blocked in (("control", "flush"), ("terminal", "flush"),
                              ("checkpoint", "fsync"), ("barrier", "fsync")):
            stream = Stream(block=blocked)

            def send(log):
                if kind == "barrier":
                    log.append({"key": kind})
                    return log.barrier(fsync=True)
                return log.append({"key": kind}, kind=kind, fsync=blocked == "fsync")

            def inspect(log):
                stats = log.metrics()
                self.assertEqual(stats["accepted"], 1)
                self.assertEqual(stats["synced"], 0)
                self.assertEqual(stats["flushed"], int(kind == "barrier"))
                with self.assertRaises(RuntimeError):
                    log.append({})
                with self.assertRaises(RuntimeError):
                    log.close()

            with self.subTest(kind=kind):
                state = self.gated(stream, send, inspect)
                self.assertEqual(state["result"], 1)
                if blocked == "fsync":
                    self.assertLess(stream.calls.index("flush"), stream.calls.index("fsync"))
                    self.assertEqual(state["log"].metrics()["synced"], 1)

    def test_backpressure_and_failure_wake_waiter(self):
        for failed in (True, False):
            stream = Stream(block="write", fail="write" if failed else None)

            def send(log):
                log.append({"n": 1})
                return log.append({"n": 2})

            def inspect(log):
                deadline = time.monotonic() + 3
                while not log.metrics()["backpressure_events"] and time.monotonic() < deadline:
                    time.sleep(.001)
                self.assertEqual(log.metrics()["backpressure_events"], 1)
                self.assertEqual(log.metrics()["accepted"], 1)

            state = self.gated(stream, send, inspect)
            m = state["log"].metrics()
            self.assertEqual(m["peak_outstanding"], 1)
            self.assertGreater(m["backpressure_ns"], 0)
            if failed:
                self.assertIsInstance(state["failure"], LogFailure)
                self.assertNotIn("result", state)
                self.assertEqual(m["flushed"], 0)
                self.assertEqual(self.path.read_bytes(), b"")
            else:
                self.assertEqual(state["result"], 2)
                self.assertEqual(m["flushed"], 2)
                self.assertEqual(self.rows(), [{"n": 1}, {"n": 2}])

    def test_invalid_payloads_and_options(self):
        with Journal(self.path, asynchronous=True, max_record_bytes=32) as log:
            recursive = {}
            recursive["self"] = recursive
            for bad in ([], {"n": [float("nan")]}, {"x": float("inf")}, {2: "bad"},
                        {"a": [{None: True}]}, {"s": " " * 32}, {"n": (1, 2)}, recursive):
                with self.assertRaises((TypeError, ValueError)):
                    log.append(bad)
            with self.assertRaises(ValueError):
                log.append({}, kind="other")
            self.assertEqual(log.metrics()["accepted"], 0)
            self.assertEqual(log.append({"ok": True, "x": None}), 1)
        self.assertEqual(self.rows(), [{"ok": True, "x": None}])
        for kwargs in (dict(capacity=0), dict(asynchronous=1), dict(max_record_bytes=-1)):
            with self.assertRaises((TypeError, ValueError)):
                Journal(self.path, **kwargs)

    def test_sticky_failures_and_no_silent_retry(self):
        for asynchronous in (False, True):
            for operation in ("write", "flush", "fsync", "close"):
                self.path.write_bytes(b"")
                stream = Stream(fail=operation)
                with self.subTest(mode=asynchronous, operation=operation), \
                        patch("bounded_log._open", stream.open), patch("bounded_log.os.fsync", stream.fsync):
                    log = Journal(self.path, asynchronous=asynchronous)
                    if operation == "close":
                        log.append({"value": 1})
                    else:
                        with self.assertRaises(LogFailure) as exc:
                            log.append({"value": 1}, kind="checkpoint", fsync=True)
                        self.assertIsInstance(exc.exception.__cause__, OSError)
                        with self.assertRaises(LogFailure):
                            log.append({"value": 2})
                        with self.assertRaises(LogFailure):
                            log.barrier()
                    with self.assertRaises(LogFailure):
                        log.close()
                    self.assertTrue(log.metrics()["closed"])
                    self.assertTrue(log.metrics()["failed"])
                    self.assertEqual(stream.calls.count("write"), 1)
                # An uncertain flush may already have committed a full line. Reopen never duplicates it.
                with Journal(self.path) as reopened:
                    self.assertEqual(reopened.metrics()["tail_bytes_removed"], 0)
                self.assertEqual(self.rows(), [] if operation == "write" else [{"value": 1}])

    def test_writer_error_abandons_unconfirmed_successors(self):
        stream = Stream(block="write", fail="write")
        with patch("bounded_log._open", stream.open):
            log = Journal(self.path, asynchronous=True, capacity=3)
            try:
                log.append({"n": 1})
                self.assertTrue(stream.entered.wait(3))
                log.append({"n": 2})
                log.append({"n": 3})
            finally:
                stream.release.set()
                with self.assertRaises(LogFailure):
                    log.close()
            self.assertEqual(stream.calls.count("write"), 1)
            self.assertEqual(log.metrics()["accepted"], 3)
            self.assertEqual(log.metrics()["flushed"], 0)

    def test_short_write_and_explicit_tail_repair(self):
        prefix = b'{"n":0}\n'
        self.path.write_bytes(prefix)
        stream = Stream(fail="short")
        with patch("bounded_log._open", stream.open):
            log = Journal(self.path, asynchronous=True)
            log.append({"n": 1})
            with self.assertRaises(LogFailure) as exc:
                log.close()
            self.assertIn("short JSONL write", str(exc.exception.__cause__))
            self.assertEqual(log.metrics()["flushed"], 0)
        partial = self.path.read_bytes()
        self.assertEqual(partial, prefix + b'{"n":1}')
        with self.assertRaises(TailError):
            Journal(self.path)
        self.assertEqual(self.path.read_bytes(), partial)
        # Exercise a suffix spanning more than one bounded scan block.
        with self.path.open("ab") as out:
            out.write(b" " * 70000)
        with Journal(self.path, repair_tail=True) as repaired:
            self.assertEqual(repaired.metrics()["tail_bytes_removed"], 70007)
            repaired.append({"n": 1}, kind="checkpoint", fsync=True)
        self.assertEqual(self.rows(), [{"n": 0}, {"n": 1}])
        self.path.write_bytes(b"partial")
        with Journal(self.path, repair_tail=True) as repaired:
            self.assertEqual(repaired.metrics()["tail_bytes_removed"], 7)
        self.assertEqual(self.path.read_bytes(), b"")
