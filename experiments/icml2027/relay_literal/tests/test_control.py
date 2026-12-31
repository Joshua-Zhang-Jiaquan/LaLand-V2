import numpy as np
import pytest

from relay_literal import addresses, emission, respond


def trial(slot=0):
    tokens = np.arange(1024, dtype=np.int32)
    a = tokens[16:32].copy()
    tokens[-8:] = a[:8]
    start = 16 * 18 + slot
    tokens[start : start + 8] = a[8:]
    return tokens


def test_mechanical_readout_uses_continuation_and_never_wraps():
    for start in range(8):
        x = trial(start)
        r = emission(x, (1, 18))
        assert r.cue == tuple(x[24:32])
        assert r.continuation == tuple(
            x[18 * 16 + start + 8 : min(18 * 16 + start + 12, 19 * 16)]
        )
        assert r.fixed == r.veto_fixed == tuple(x[18 * 16 + 8 : 18 * 16 + 12])
        assert (r.fixed == r.continuation) == (start == 0)
        assert len(r.continuation) == min(4, 8 - start)
    with pytest.raises(ValueError):
        emission(x, (1, len(x) // 16 - 1))
    with pytest.raises(ValueError):
        emission(x, (1, 1))


def test_veto_and_hidden_future():
    x = trial()
    assert addresses(x) == (1, 18)
    assert respond(x).continuation == tuple(x[18 * 16 + 8 : 18 * 16 + 12])
    y = np.concatenate([x, np.arange(32, dtype=np.int32)])
    y[-32:] = y[20:52]
    assert respond(x) == respond(y[:-32])
    x[18 * 16 + 9 : 18 * 16 + 13] = x[-4:]
    row = respond(x)
    assert row.cue == row.veto_fixed == row.continuation == ()
    assert len(row.fixed) == 4
    with pytest.raises(ValueError):
        respond(x[:-1])
    with pytest.raises(ValueError):
        respond(x.astype(float))
