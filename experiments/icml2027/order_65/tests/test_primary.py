import numpy as np
import pytest

from order_65 import analyze, primary


def compare(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            compare(a[k], b[k])
    else:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-14)


def test_complete_prefix_matches_two_reader_calculation():
    rng = np.random.default_rng(9)
    refs = {}
    records = {}
    for arm in ("F2", "H2"):
        rows = []
        for i in range(40):
            outcome = rng.integers(0, 2, (5, 5))
            outcome[:, 4] *= 1 - outcome[:, 2]
            rows.append(
                dict(
                    index=i,
                    outcomes=outcome.tolist(),
                    routing="a" * 64,
                    edits=[[0] * 4] + [[1] * 4] * 4,
                )
            )
        records[arm] = rows
        refs[arm] = rng.integers(0, 2, (40, 5))
    paired = analyze(records, refs)["readers"]["F2"]
    result = primary.summarize(records["F2"], refs["F2"])
    compare(paired, result)
    with pytest.raises(ValueError):
        primary.summarize(records["F2"][:-1], refs["F2"])
    with pytest.raises(ValueError):
        primary.summarize(records["F2"], refs["F2"][:-1])
