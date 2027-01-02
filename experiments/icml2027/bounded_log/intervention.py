"""Synthetic local scheduling control. No training or model dependencies."""

import hashlib
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from . import Journal, _open


class _Delayed:
    def __init__(self, path):
        self._file = _open(path)

    def __getattr__(self, name):
        return getattr(self._file, name)

    def write(self, data):
        time.sleep(.003)
        return self._file.write(data)


def run(*, async_first=False):
    """Delay identical writes and verify every byte, including the final control record."""
    rows = [{"update": i, "value": i / 32} for i in range(24)]
    rows.append({"event": "end"})
    result = dict(records=len(rows), injected_write_ms=3, simulated_work_ms=2, capacity=4)
    previous = None
    modes = ("synchronous", "asynchronous")
    with tempfile.TemporaryDirectory() as root, patch("bounded_log._open", _Delayed):
        for mode in reversed(modes) if async_first else modes:
            path = Path(root) / mode
            start = time.perf_counter_ns()
            with Journal(path, asynchronous=mode == "asynchronous", capacity=4) as log:
                for row in rows[:-1]:
                    time.sleep(.002)
                    log.append(row)
                log.append(rows[-1], kind="terminal")
            result[mode] = dict(elapsed_ns=time.perf_counter_ns() - start, **log.metrics())
            content = path.read_bytes()
            if [json.loads(line) for line in content.splitlines()] != rows:
                raise RuntimeError("record mismatch")
            if previous is not None and previous != content:
                raise RuntimeError("byte mismatch")
            previous = content
    result["sha256"] = hashlib.sha256(previous).hexdigest()
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
