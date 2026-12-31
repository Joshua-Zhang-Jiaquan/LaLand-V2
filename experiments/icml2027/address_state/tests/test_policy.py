import math
import numpy as np
import pytest

from address_state import analysis
from address_state.policy import ReaderState, choices, hindsight, mixture


def test_impossible_to_use_current_future_or_rejected_branch():
    rng = np.random.default_rng(42)
    group = rng.integers(3, size=(32, 8))
    x = rng.random((32, 8, 2, 2)) * 100
    active = choices(group, x)
    for step in range(8):
        changed = x.copy()
        changed[:, step:] = rng.random(changed[:, step:].shape) * 100
        np.testing.assert_array_equal(
            choices(group, changed)[:, : step + 1], active[:, : step + 1]
        )
    x[np.arange(32)[:, None], np.arange(8), active.astype(int)] = np.nan
    np.testing.assert_array_equal(choices(group, x), active)
    assert active[group < 2].all()
    np.testing.assert_array_equal(active[:, 0], group[:, 0] != 2)


def test_scalar_update_direction_and_carry():
    g = np.array([[0, 2, 2, 0, 2, 1, 2, 2]])
    x = np.zeros((1, 8, 2, 2))
    # Failed local replacement favors native at the next choice.
    x[0, 1, 1] = [3.0, 0.2]
    x[0, 2, 0] = [1.0, 3.0]
    x[0, 3, 0] = [20.0, 1.0]
    x[0, 5, 0] = [20.0, 1.0]
    long = choices(g, x)
    short = choices(g, x, immediate=True)
    assert long.tolist() == [[True, False, True, True, True, True, False, False]]
    assert not short[0, 4]
    bad = ReaderState.reset(1)
    with pytest.raises(ValueError):
        bad.select(np.array([3]))
    with pytest.raises(ValueError):
        bad.observe(np.array([2]), np.array([[1.0, np.nan]]))


def test_policy_matches_scalar_stream_in_isolation():
    rng = np.random.default_rng(1)
    group = rng.integers(3, size=(8, 64))
    x = rng.random((8, 64, 2, 2)) * 4.0
    for mode in (False, True):
        actual = choices(group, x, immediate=mode)
        for i, g in enumerate(group):
            carry = 0.0
            for k, kind in enumerate(g):
                live = kind < 2 or carry > 0
                assert actual[i, k] == live
                a, b = x[i, k, int(not live)]
                d = 0 if kind == 0 else (1 if live else -1)
                u = d * math.tanh(0.5 * (b - a))
                carry = u if mode else 0.5 * (u + carry)
            np.testing.assert_equal(
                actual[i], choices(g[None], x[i : i + 1], immediate=mode)[0]
            )


def test_dual_readout_uses_both_historical_predictions_but_no_future_ones():
    left = np.array([[1.0, 1.0, 7.0, 1.0]])
    right = np.array([[2.0, 3.0, 1.0, 1.0]])
    assert hindsight(left, right).tolist() == [[False, True, True, False]]
    assert not hindsight(left, left).any()


def test_equal_prior_mixture_matches_sequential_filter_and_bound():
    rng = np.random.default_rng(7)
    # Every entry represents the probability assigned to the observed token.
    a, b = rng.uniform(0.4, 0.8, size=(2, 3, 8, 32))
    neg_a, neg_b = -np.log(a), -np.log(b)
    total, first, regret = mixture(
        neg_a.sum(2), neg_b.sum(2), neg_a[:, :, 0], neg_b[:, :, 0]
    )
    for j in range(3):
        q = 0.5
        for i in range(8):
            loss = []
            for left, right in zip(a[j, i], b[j, i], strict=True):
                p = q * left + (1 - q) * right
                loss.append(-math.log(p))
                q = q * left / p
            assert total[j, i] == pytest.approx(sum(loss))
            assert first[j, i] == pytest.approx(loss[0])
    assert np.all(regret >= 0) and np.all(regret <= math.log(2))


def test_extreme_mixture_and_slot_guard():
    a = np.array([[0.0, 1e6]])
    b = np.array([[1e6, 0.0]])
    t, s, r = mixture(a, b, a / 4, b / 4)
    assert t.sum() == pytest.approx(1e6)
    assert r.item() == pytest.approx(0)
    assert s[0, 0] == pytest.approx(math.log(2))
    with pytest.raises(ValueError):
        mixture(a, b, a + 1, b)


def test_domain_balance_and_paired_zeros():
    x = np.repeat([0.1, -0.4, 0.2, 0.5], analysis.N)
    stats = analysis.contrast(x, analysis.bootstrap())
    assert stats["ci95"] == pytest.approx([0.1, 0.1])
    assert stats["worse"] == analysis.N and stats["improved"] == 3 * analysis.N
    baseline = analysis.contrast(np.zeros_like(x), analysis.bootstrap())
    assert baseline["improved"] == baseline["worse"] == 0
