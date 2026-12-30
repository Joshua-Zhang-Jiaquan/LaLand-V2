"""Case-free checks of the two natural support replays and their visibility contract."""

from types import SimpleNamespace

import numpy as np
import pytest

from phrase_transfer import worker as w


class Reject:
    def __init__(self):
        self.traces = []

    def address(self, items):
        n = len(items)
        negative = SimpleNamespace(
            affine=False, lookup=False, eligible=False, seen=False, key=bytes(16)
        )
        self.traces.append(([negative] * n,))
        return None, np.full((n, 4), -1, np.int64), np.zeros(n, dtype=bool)


@pytest.mark.parametrize("width", [4096, 16384])
def test_variable_boundaries_and_append_parity(width):
    docs = np.arange(32768, dtype="<u4").reshape(2, 16384)
    docs[0, -256:-244] = docs[1, -400:-388]
    x = w.prefixes(docs, width)
    assert [len(q) for q in x] == list(range(width - 256, width, 32)) * 2
    assert all(not q.flags.writeable for q in x)
    docs[0, -256:] += 1
    fresh = w.prefixes(docs, width)
    assert np.array_equal(x[0], fresh[0])
    assert not np.array_equal(x[1], fresh[1])
    assert all(np.array_equal(m, n) for m, n in zip(x[8:], fresh[8:], strict=True))
    endpoints = (x[0], x[3], x[7])
    one = w.predict(endpoints, (Reject(), lambda key, top: 0), "single")
    two = w.predict(endpoints, (Reject(), lambda key, top: 0), "stream")
    assert one == two
    assert all(not v.accept for r in one for v in r.values())


def test_immutable_clean_ranges_only():
    with pytest.raises(ValueError):
        w.select(np.zeros(3840, dtype="<i4"), False)
    for length, value in ((4065, 1), (4096, 1), (16320, 248070), (3840, -1)):
        x = np.frombuffer(np.full(length, value, dtype="<i4").tobytes(), dtype="<i4")
        with pytest.raises(ValueError, match="prefix"):
            w.select(x, False)


def test_document_order_and_coverage():
    batch = [{a: dict(far=i % 2) for a in w.ARMS} for i in range(2048)]
    x = w._reshaped({"16384": batch})["16384"]["P1R0"]["far"]
    assert x.shape == (4, 64, 8) and np.array_equal(x[2, -1], np.arange(8) % 2)
    with pytest.raises(ValueError, match="incomplete"):
        w._reshaped({"16384": batch[:-1]})
