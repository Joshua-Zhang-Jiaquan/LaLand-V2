"""Single-producer, bounded JSONL journal. Synchronous unless explicitly opted in."""

import json
import os
import threading
from collections import deque
from time import perf_counter_ns
from typing import NamedTuple

__all__ = ["Journal", "LogFailure", "TailError"]


class LogFailure(OSError):
    """A stream operation failed. The on-disk outcome of unconfirmed writes is uncertain."""


class TailError(ValueError):
    """An existing file has an unterminated suffix."""


class _Request(NamedTuple):
    ticket: int
    sequence: int
    data: bytes | None
    sync: bool
    queued: int


def _plain(value, budget, depth=0):
    # Reject oversized structures before encoding. The exact limit is checked on UTF-8 bytes.
    if budget <= 0:
        raise ValueError("record exceeds max_record_bytes")
    if depth > 64:
        raise ValueError("record nesting exceeds 64")
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("JSON keys must be strings")
            budget = _plain(item, budget - len(key) - 1, depth + 1)
    elif type(value) is list:
        for item in value:
            budget = _plain(item, budget, depth + 1)
    elif type(value) is str:
        budget -= len(value)
    elif type(value) is int:
        budget -= max(0, (value.bit_length() - 1) // 4)
    elif value is not None and type(value) not in (bool, float):
        raise TypeError("expected plain JSON values")
    return budget - 1


def _encode(row, limit):
    if type(row) is not dict:
        raise TypeError("expected a plain dictionary")
    if _plain(row, limit) < 0:
        raise ValueError("record exceeds max_record_bytes")
    text = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    data = (text + "\n").encode("utf-8")
    if len(data) > limit:
        raise ValueError("record exceeds max_record_bytes")
    return data


def _open(path):
    # No hidden buffered retry on close after an uncertain short append.
    return open(path, "a+b", buffering=0)


def _tail(stream, repair):
    end = stream.seek(0, os.SEEK_END)
    if not end:
        return 0
    stream.seek(end - 1)
    if stream.read(1) == b"\n":
        return 0
    if not repair:
        raise TailError("unterminated suffix; reconcile before opting into repair_tail")
    cursor = end
    while cursor:
        start = max(0, cursor - 65536)
        stream.seek(start)
        block = stream.read(cursor - start)
        if len(block) != cursor - start:
            raise OSError("short read during tail repair")
        newline = block.rfind(b"\n")
        if newline >= 0:
            cursor = start + newline + 1
            break
        cursor = start
    stream.truncate(cursor)
    stream.seek(0, os.SEEK_END)
    stream.flush()
    os.fsync(stream.fileno())
    return end - cursor


class Journal:
    """One owning producer thread and, optionally, one dedicated writer thread."""

    def __init__(self, path, *, asynchronous=False, capacity=8,
                 max_record_bytes=1 << 20, repair_tail=False):
        if type(asynchronous) is not bool or type(repair_tail) is not bool:
            raise TypeError("asynchronous and repair_tail must be Boolean")
        if any(type(v) is not int or v < 1 for v in (capacity, max_record_bytes)):
            raise ValueError("capacity and max_record_bytes must be positive integers")
        self._owner = threading.current_thread()
        self._capacity = capacity
        self._limit = max_record_bytes
        self._cv = threading.Condition()
        self._queue = deque()
        self._sent = self._done = 0
        self._stop = self._closed = self._terminal = False
        self._error = self._thread = None
        self._stats = dict(accepted=0, flushed=0, synced=0, accepted_bytes=0,
                           peak_outstanding=0, backpressure_events=0, barriers=0,
                           serialization_ns=0, backpressure_ns=0, barrier_wait_ns=0,
                           writer_service_ns=0, writer_max_ns=0, queue_delay_ns=0)
        self._stream = _open(path)
        try:
            self._stats["tail_bytes_removed"] = _tail(self._stream, repair_tail)
            if asynchronous:
                self._thread = threading.Thread(target=self._run, name="bounded-jsonl", daemon=False)
                self._thread.start()
        except BaseException:
            self._stream.close()
            raise

    def __enter__(self):
        self._ready()
        return self

    def __exit__(self, *exc):
        self.close()

    def _owner_only(self):
        if threading.current_thread() is not self._owner:
            raise RuntimeError("only the creating thread may submit or close")

    def _check(self):
        if self._error is not None:
            raise LogFailure(f"writer failed after confirmed record {self._stats['flushed']}") from self._error

    def _ready(self):
        self._owner_only()
        with self._cv:
            self._check()
            if self._closed:
                raise RuntimeError("journal is closed")

    def _fail(self, exc):
        with self._cv:
            if self._error is None:
                self._error = exc.with_traceback(None)
            self._queue.clear()
            self._cv.notify_all()

    def _perform(self, req):
        start = perf_counter_ns()
        try:
            if req.data is not None:
                n = self._stream.write(req.data)
                if type(n) is not int or n != len(req.data):
                    raise OSError(f"short JSONL write ({n} of {len(req.data)})")
            self._stream.flush()
            if req.sync:
                os.fsync(self._stream.fileno())
        finally:
            elapsed = perf_counter_ns() - start
            with self._cv:
                stats = self._stats
                stats["writer_service_ns"] += elapsed
                stats["writer_max_ns"] = max(elapsed, stats["writer_max_ns"])
                stats["queue_delay_ns"] += start - req.queued
        with self._cv:
            self._done = req.ticket
            self._stats["flushed"] = req.sequence
            if req.sync:
                self._stats["synced"] = req.sequence
            self._cv.notify_all()

    def _run(self):
        try:
            while True:
                with self._cv:
                    self._cv.wait_for(lambda: self._queue or self._stop)
                    if not self._queue:
                        return
                    req = self._queue.popleft()
                self._perform(req)
                del req
        except BaseException as exc:
            self._fail(exc)

    def _submit(self, data, wait, sync):
        with self._cv:
            self._check()
            stats = self._stats
            if self._sent - self._done >= self._capacity:
                stats["backpressure_events"] += 1
                start = perf_counter_ns()
                self._cv.wait_for(lambda: self._error is not None or self._sent - self._done < self._capacity)
                stats["backpressure_ns"] += perf_counter_ns() - start
                self._check()
            self._sent += 1
            if data is not None:
                stats["accepted"] += 1
                stats["accepted_bytes"] += len(data)
            if wait:
                stats["barriers"] += 1
            stats["peak_outstanding"] = max(stats["peak_outstanding"], self._sent - self._done)
            req = _Request(self._sent, stats["accepted"], data, sync, perf_counter_ns())
            if self._thread is not None:
                self._queue.append(req)
                self._cv.notify_all()
                if wait:
                    start = perf_counter_ns()
                    self._cv.wait_for(lambda: self._error is not None or self._done >= req.ticket)
                    stats["barrier_wait_ns"] += perf_counter_ns() - start
                    self._check()
                return req.sequence
        try:
            self._perform(req)
        except BaseException as exc:
            self._fail(exc)
            if not isinstance(exc, Exception):
                raise
            self._check()
        return req.sequence

    def append(self, row, *, kind="metric", fsync=False):
        """Accept one snapshot. Control, checkpoint, terminal and fsync requests wait for flush."""
        self._ready()
        if self._terminal:
            raise RuntimeError("terminal record already accepted")
        if kind not in ("metric", "control", "checkpoint", "terminal") or type(fsync) is not bool:
            raise ValueError("invalid event kind or fsync option")
        start = perf_counter_ns()
        try:
            data = _encode(row, self._limit)
        finally:
            with self._cv:
                self._stats["serialization_ns"] += perf_counter_ns() - start
        seq = self._submit(data, kind != "metric" or fsync, fsync)
        if kind == "terminal":
            self._terminal = True
        return seq

    def barrier(self, *, fsync=False):
        """Flush the exact accepted prefix and optionally fsync it before returning its length."""
        self._ready()
        if type(fsync) is not bool:
            raise TypeError("fsync must be Boolean")
        return self._submit(None, True, fsync)

    def close(self, *, fsync=False):
        """Drain, stop and join the writer, close the stream and propagate failures."""
        self._owner_only()
        if type(fsync) is not bool:
            raise TypeError("fsync must be Boolean")
        if self._closed:
            self._check()
            if fsync and self._stats["synced"] < self._stats["accepted"]:
                raise RuntimeError("cannot sync a closed journal")
            return self._stats["flushed"]
        try:
            self.barrier(fsync=fsync)
        finally:
            with self._cv:
                self._stop = True
                self._cv.notify_all()
            if self._thread is not None:
                self._thread.join()
            try:
                self._stream.close()
            except BaseException as exc:
                self._fail(exc)
                if not isinstance(exc, Exception):
                    raise
            finally:
                with self._cv:
                    self._closed = True
        self._check()
        return self._stats["flushed"]

    def metrics(self):
        """Return a fixed-size snapshot. May be called from a separate observer thread."""
        with self._cv:
            return dict(self._stats, asynchronous=self._thread is not None, closed=self._closed,
                        failed=self._error is not None)
