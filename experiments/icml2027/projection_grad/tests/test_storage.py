"""Small shapes only. The full-width allocation test is opt-in."""

import pytest
from projection_grad.storage import compare


@pytest.mark.parametrize("shape", [(9, 2, 1), (757, 16, 3), (1031, 4, 12)])
def test_sizes(shape):
    out = compare(*shape)
    assert out == compare(*shape, reverse=True)
    a, d, p = shape
    total = (a + p) * d * 4
    assert out["agrees_with_prefix_hypothesis"] is True
    assert out["candidate"]["returned_bytes"] == out["reference"]["returned_bytes"] == total
    assert out["candidate"]["positive_total_bytes"] == total
    assert out["reference"]["positive_total_bytes"] == total + a * d * 4
