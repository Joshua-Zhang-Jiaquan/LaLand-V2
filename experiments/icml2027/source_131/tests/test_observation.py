import numpy as np
import pytest
import torch

from donor_65.score import read
from source_131 import EXCHANGE, GUARD, LENGTH, SHORT, TARGETS
from source_131.observation import history, measure


def test_no_replaced_token_lies_within_65536_positions():
    x = torch.arange(2 * LENGTH).reshape(2, LENGTH)
    view = history(x, 1, 0, SHORT)
    assert torch.equal(view[0, :EXCHANGE], x[1, :EXCHANGE])
    assert torch.equal(view[0, EXCHANGE:], x[0, EXCHANGE:])
    assert EXCHANGE == 65280 and GUARD == TARGETS
    assert LENGTH - TARGETS - (EXCHANGE - 1) == 65537
    assert torch.equal(history(x, 1, 1, SHORT), x[1:])


def test_tiny_direct_reference_and_interventions():
    from cycle_four.model import make

    torch.manual_seed(42)
    m = make("F2", "tiny").eval()
    # Repeated tokens make the earliest local pages available in the candidate pool.
    x = torch.randint(0, 36, (2, 12288))
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        values, flags, routes = measure(m, x, tail=4096, audit=True)
        assert values.shape == (2, 18, 256) and flags.shape == (2, 7, 8)
        assert not flags[:, 6].any()
        np.testing.assert_array_equal(values[:, 10], values[:, 17])
        for i in range(2):
            local = x[i : i + 1, -4096:]
            pages, losses, _ = read(m, local, m.commit(local[:, :-256]))
            np.testing.assert_array_equal(values[i, :2], losses.numpy())
            assert routes[i][0] == (pages[0] + 512).tolist()
            for donated, offset in enumerate((4, 11)):
                v = history(x, i ^ donated, i, 4096)
                direct = m.commit(v[:, :-256])
                native = read(m, v, direct)
                assert routes[i][donated + 1] == native[0][0].tolist()
                np.testing.assert_array_equal(
                    values[i, offset : offset + 2], native[1].numpy()
                )
                far = (native[0] * 16 < 8192 - GUARD).any(-1).flatten()
                np.testing.assert_array_equal(flags[i, donated * 3], far.numpy())
                forced = read(m, v, direct, pages + 512)
                np.testing.assert_array_equal(
                    values[i, offset + 4 : offset + 6], forced[1].numpy()
                )
        with pytest.raises(ValueError, match="reciprocal"):
            measure(m, x[:, :-16], tail=4096)
