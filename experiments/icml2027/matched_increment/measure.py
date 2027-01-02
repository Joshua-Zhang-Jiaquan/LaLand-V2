"""Counterbalanced, warmed, synchronous CPU calls with validation off the clock."""

from time import monotonic_ns, process_time_ns, thread_time_ns

from . import _check, _first


def measure(index, calls, verify):
    """Use fresh per-call state. Caller binds the document, commits clocks once and locks the row."""
    _check(type(index) is int and 0 <= index < 64, "wrong document")
    _check(type(calls) is dict and set(calls) == {"C", "X"} and callable(verify)
           and all(callable(v) for v in calls.values()), "wrong setup")
    order = ["X", "C"] if _first(index) else ["C", "X"]
    # Verify the complete forecast, then drop large intermediate arrays before
    # invoking the other reader. A digest returned by verify covers both calls.
    def witness(k, out):
        pin = verify(k, out)
        _check(type(pin) is str and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin),
               "missing forecast witness")
        return pin

    expected = {k: witness(k, calls[k]()) for k in order}
    row = dict(order=order)
    for k in order:
        fn = calls[k]
        start = monotonic_ns()
        process = process_time_ns()
        thread = thread_time_ns()
        out = fn()
        t = thread_time_ns() - thread
        p = process_time_ns() - process
        w = monotonic_ns() - start
        _check(min(w, p, t) > 0, "clock failed")
        row[k] = dict(wall=w * 1.e-9, process=p * 1.e-9, thread=t * 1.e-9)
        _check(expected[k] == witness(k, out), "forecast changed on measured call")
        del out
    return row, expected
