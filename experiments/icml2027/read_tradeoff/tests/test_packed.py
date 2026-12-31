import numpy as np
import pytest
from read_tradeoff.packed import pack, unpack, stats


def test_pair_format_and_order():
    x = np.random.default_rng(429).random((2, 2, 2, 2, 256))
    ref = np.repeat(x[:, :, 1], 20, axis=0)
    ref[:2] = x[:, :, 1]
    rec = pack(0, x)
    assert np.array_equal(unpack(0, rec, ref), x)
    with pytest.raises(ValueError):
        unpack(1, rec, ref)
    with pytest.raises(ValueError):
        unpack(0, dict(rec, index=False), ref)
    for i, v in ((0, 1e-9), (1, 1e-12)):
        y = x.copy()
        y[1, 0, 1, i, 17] += v
        with pytest.raises(ValueError):
            unpack(0, pack(0, y), ref)
    x[1, 0, 0, 0, 254] = np.nan
    with pytest.raises(ValueError):
        unpack(0, pack(0, x), ref)


def test_paired_languages_and_slots():
    x = np.zeros((40, 256))
    x[:20, ::32] = 16
    x[20:, ::32] = 48
    x[::2] += 2
    x[1::2] -= 2
    output = stats({"regret": x})
    for view, value in (("all", 1), ("first", 32), ("later", 0)):
        row = output[view]["regret"]
        assert row["mean"] == value
        assert np.allclose(row["ci95"], [value, value], rtol=0, atol=1e-12)
    assert output["first"]["regret"]["by_domain"] == dict(english=16, chinese=48)
    with pytest.raises(ValueError):
        stats({"regret": x[:38]})
