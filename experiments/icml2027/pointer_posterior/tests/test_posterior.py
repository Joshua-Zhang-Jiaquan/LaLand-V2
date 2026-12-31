import math
import numpy as np
import torch
import pytest

from contiguous_gate.tests.test_development import cases
from contiguous_gate import reader as suffix
from cued_gate import reader, development
from cycle_four import model
from pointer_posterior import probability as p, scoring
from pointer_posterior.network import encode, trace


def test_duplicates_across_and_inside_pairs_are_pooled_once():
    raw = torch.tensor([[0.2, 0.4, 0.4], [0.5, 0.3, 0.2]], dtype=torch.float64)

    def make(ids, gate):
        w = torch.tensor([gate, 1 - gate], dtype=torch.float64)
        return p.Channel(
            torch.tensor(ids),
            torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.5, 0.4]], dtype=w.dtype).log(),
            torch.log1p(-w),
            w.log(),
        )

    a = make([[0, 0, 1], [1, 0, 2]], 0.4)
    b = make([[0, 1, 1], [1, 1, 1]], 0.8)
    s = torch.tensor([0.0, math.log(3.0)], dtype=raw.dtype)
    za = p.dense(raw, a)
    zb = p.dense(raw, b)
    actual = p.combine(raw, a, b, s)
    expected = za * torch.sigmoid(-s)[:, None] + zb * torch.sigmoid(s)[:, None]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(1), torch.ones(2, dtype=raw.dtype))
    assert actual[0, 0].item() == pytest.approx(
        0.5 * (0.6 * 0.2 + 0.4 * 0.5 + 0.2 * 0.2 + 0.8 * 0.2)
    )
    y = torch.tensor([2, 1])
    sparse = p.observed(raw[torch.arange(2), y].log(), b, y)
    torch.testing.assert_close(sparse, -zb[torch.arange(2), y].log())


def test_updates_are_strict_prefix_only_and_agree_with_filter():
    rng = np.random.default_rng(9)
    a, b = rng.uniform(1.0, 2.0, (2, 32, 8))
    result, s = p.trajectory(a.T, b.T)
    values = s.ravel()
    posterior = result["posterior"].ravel()
    q = 0.5
    for i, (u, v) in enumerate(zip(a.T.flat, b.T.flat, strict=True)):
        assert q == pytest.approx(1 / (1 + math.exp(-values[i])))
        mass = q * math.exp(-v) + (1 - q) * math.exp(-u)
        assert -math.log(mass) == pytest.approx(posterior[i])
        q = q * math.exp(-v) / mass
    changed = b.T.copy()
    changed.ravel()[200:] += 20
    altered, alt_s = p.trajectory(a.T, changed)
    np.testing.assert_equal(alt_s.ravel()[:201], s.ravel()[:201])
    np.testing.assert_equal(altered["posterior"].ravel()[:200], posterior[:200])
    np.testing.assert_allclose(result["reset"][:, 0], result["static"][:, 0])


def test_extreme_scores_and_recovery_to_tie():
    x = np.zeros((8, 32))
    y = x.copy()
    x[0, 0] = 1e4
    y[1, 0] = 1e4
    results, odds = p.trajectory(x, y)
    assert odds[2, 0] == pytest.approx(0.0)
    assert results["posterior"].sum() == pytest.approx(1e4)
    assert results["reset"].sum() == pytest.approx(2 * math.log(2))
    assert np.isfinite(results["static"]).all()


@pytest.mark.parametrize("arm", ["F2", "F1"])
@torch.inference_mode()
def test_real_neural_path_mask_and_earlier_cue_receipt(arm):
    torch.manual_seed(52)
    m = model.make(arm, "tiny").eval()
    v = reader.view(m)
    x = cases()
    x[0, 15 * 16 + 6 : 15 * 16 + 8] = 90
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        row = development.document(m, suffix.view(m), v, x)
        old = {k: id(w) for k, w in v.named_parameters()}
        result, proof = scoring.score(m, v, x, row, audit=True)
        assert old == {k: id(w) for k, w in v.named_parameters()}
    assert proof["changed"] and proof["verified_primary"]
    assert proof["dense_positions"] == 32 and proof["nats_error"] < 2e-5
    assert proof["denoise"] == 1 and proof["projected"] == 256
    assert not v.refiner.query._forward_hooks and not v.refiner.gates._forward_hooks
    assert (result[0] != result[1]).any()
    altered = result.copy()
    altered[2, 0, 0] += 0.01
    with pytest.raises(ValueError, match="deployed"):
        scoring.verify_baseline(altered, row)


@torch.inference_mode()
def test_no_deployment_override_left_on_error():
    r = model.make("F2", "tiny").eval()
    with pytest.raises(RuntimeError):
        with trace(r.refiner), scoring.traffic(r):
            raise RuntimeError("halt")
    assert not r.refiner.query._forward_hooks and not r.refiner.gates._forward_hooks
    assert "denoise" not in vars(r) and "logits" not in vars(r)
