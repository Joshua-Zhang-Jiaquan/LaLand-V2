import math

import numpy as np
import pytest

from block_trust import BLOCK, joint, metrics, series, summary
from block_trust import __main__ as runner


def test_causal_equivalence_and_component_regret():
    rng = np.random.default_rng(42)
    d = rng.dirichlet(np.ones(5), size=(2, 4, 8, 3, 32))
    y = rng.integers(5, size=d.shape[1:-1])
    p = np.take_along_axis(d, y[None, ..., None], axis=-1).squeeze(-1)
    ll = -np.log(p).transpose(1, 2, 3, 4, 0)
    losses = series(ll[..., 0, :], ll.mean(-2))
    ca, cb = 1.0, 1.0
    values = []
    for t in range(BLOCK):
        # Only the previously observed prefix can set this weight.
        a = ca / (ca + cb)
        result = a * p[0, ..., t] + (1.0 - a) * p[1, ..., t]
        values.append(-np.log(result))
        ca *= p[0, ..., t]
        cb *= p[1, ..., t]
    costs = np.stack(values, axis=-1)
    for key, cut in (
        ("first", slice(0, 1)),
        ("later", slice(1, None)),
        ("all", slice(None)),
    ):
        np.testing.assert_allclose(
            losses[key][..., 2], costs[..., cut].mean(-1), atol=1e-11
        )
    np.testing.assert_allclose(
        losses["all"][..., 2], -np.log((ca + cb) / 2) / BLOCK, atol=1e-12
    )
    check = metrics(losses["all"])
    np.testing.assert_allclose(
        check["native_context_change"], check["native_gain"] - check["short_gain"]
    )
    assert float(check["native_gain"].min()) >= -math.log(2.0) / BLOCK - 1e-12


def test_extreme_loss_validation_and_identical_experts():
    x = np.array([0.0, 1.0, 1e6])
    np.testing.assert_array_equal(joint(x, x), x)
    assert joint(1e6, 0.0) == math.log(2)
    assert joint(1e6, 0.0) == joint(0.0, 1e6)
    for v in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            joint(1.0, v)
    with pytest.raises(ValueError):
        joint([0.0], 0.0)
    m = np.ones((1, 8, 3, 2))
    with pytest.raises(ValueError):
        series(33 * m, m)
    with pytest.raises(ValueError):
        summary(m, m)


def test_prequential_and_static_are_distinct():
    # Alternating winners. A fixed per-token mean incorrectly creates mass.
    logloss_a = logloss_b = -16 * (math.log(0.999) + math.log(0.001))
    loss = joint(logloss_a, logloss_b)
    assert loss == logloss_a and loss > -32 * math.log(0.5)


def test_all_documents_control_and_paired_draws():
    m = np.full((236, 8, 3, 2), 3.25)
    result = summary(m, m)
    assert result["documents"] == 236
    assert result["targets"] == 60416
    for group in result["effects"].values():
        assert group["native_gain"]["estimate"] == 0.0
        assert group["native_gain"]["ci95"] == [0.0, 0.0]
        assert group["joint_gain_over_native"]["estimate"] == 0.0


def test_visible_only_cue_projection(monkeypatch):
    x = np.arange(16384, dtype=np.uint32)
    x[0:8] = x[16128 - 16 : 16128 - 8]
    row = dict(
        group=[2] * 8,
        changed=[True] * 8,
        first=np.ones((8, 3, 2)).tolist(),
        mean=np.ones((8, 3, 2)).tolist(),
    )
    for f in ("mean", "first"):
        for z in row[f]:
            z[2] = [2.0, 3.0]
    monkeypatch.setattr(runner, "decide", lambda prefix, start: ((0, 1), (768, 769)))
    a = runner.local_rule(x, row)
    assert a["group"] == [1] + [2] * 7
    assert a["mean"][0][2] == [1.0, 1.0] and a["mean"][1][2] == [2.0, 3.0]
    x[16128:] = 20000
    b = runner.local_rule(x, row)
    assert a["mean"][0] == b["mean"][0]
    assert row["mean"][0][2] == [2.0, 3.0]
    row["group"][0] = 1
    with pytest.raises(ValueError):
        runner.local_rule(x, row)
