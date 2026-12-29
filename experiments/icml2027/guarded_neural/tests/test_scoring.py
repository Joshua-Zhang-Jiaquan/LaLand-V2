"""Public artificial reader, tiny model and generated IDs only."""

import numpy as np
import pytest
import torch

from guarded_neural import mass, scoring
from shared_reader import Stream
from shared_reader.tests.test_shared import example, autocast


def suffix(model, reader, ids):
    return Stream(model, reader, "protected").commit(ids[:, :-256]).prepare_suffix(ids[:, -256:])


@pytest.mark.parametrize("both,low", [(True, True), (False, False)])
@torch.inference_mode()
def test_clean_replay(both, low):
    m, r, x = example(both)
    seq = torch.tensor(np.stack([np.tile(x, 4), np.full(4096, 18)]), dtype=torch.long)
    with autocast(low):
        ready = suffix(m, r, seq)
        arms, reverts = mass.adjusted(seq, 0, ready, r)
        gold = seq[:, -256:].reshape(2, 8, 32)
        losses, choices, error = scoring.score(ready, arms, gold)
        original, combined = ready.causal(gold)
        assert torch.equal(losses[..., 0], original[:, :, :4])
        assert torch.equal(losses[..., 1], combined[:, :, :4])
        assert error.max() < 5e-5 and len(reverts) == 2
        # Equal external counts cancel algebraically. The registered FP64
        # multiply and page normalization can round in the last bits.
        torch.testing.assert_close(losses[1, :, :, 1], losses[1, :, :, 2], rtol=0, atol=2e-14)
        assert torch.equal(choices[1, :, :, 1], choices[1, :, :, 2])
        repeat, n = mass.adjusted(seq, 0, ready, r)
        assert reverts == n
        assert all(torch.equal(v.value, repeat[k].value) for k, v in arms.items())
        for i in (0, 1):
            ref = dict(
                native_nll=float(original[i].sum()),
                mixed_nll=float(combined[i].sum()),
                inactive_nll=float(original[i, :, 4:].sum()),
            )
            row = scoring.summarize(losses[i], choices[i], gold[i, :, :4], ref, error[i])
            assert row["top"]["original"]["changed"] == 0
            with pytest.raises(ValueError, match="active loss"):
                scoring.summarize(
                    losses[i], choices[i], gold[i, :, :4], dict(ref, native_nll=0), error[i]
                )


@torch.inference_mode()
def test_future_cannot_change_current_distribution():
    m, r, x = example()
    seq = torch.tensor(np.stack([np.tile(x, 4), np.tile(x[::-1], 4)]), dtype=torch.long)
    changed = seq.clone()
    changed[:, -256:] = 42
    with autocast(True):
        a = suffix(m, r, seq)
        b = suffix(m, r, changed)
        left, _ = mass.adjusted(seq, 22, a, r)
        right, _ = mass.adjusted(changed, 22, b, r)
        for key in left:
            for i in (0, 8):
                assert torch.equal(left[key].ids[i], right[key].ids[i])
                assert torch.equal(left[key].value[i], right[key].value[i])
        _, ca, _ = scoring.score(a, left, seq[:, -256:].reshape(2, 8, 32))
        _, cb, _ = scoring.score(b, right, changed[:, -256:].reshape(2, 8, 32))
        assert torch.equal(ca[:, 0, 0], cb[:, 0, 0])
        with pytest.raises(ValueError, match="original shared address"):
            a.top.fill_(10000)
            mass.adjusted(seq, 22, a, r)


def test_dense_sparse_duplicate_pooling():
    ids = torch.full((5, 32), -1)
    ids[:, :3] = torch.tensor([0, 1, 0])
    weight = torch.zeros_like(ids, dtype=torch.float64)
    weight[:, :3] = torch.tensor([0.25, 0.375, 0.25])
    scores = torch.zeros(5, 4)
    scores[:, 1] = 0.125
    q, top = scoring.distributions(
        scores, ids, {k: weight for k in scoring.ARMS[1:]}, torch.zeros(5, dtype=torch.long)
    )
    assert torch.equal(top, torch.tensor([[1, 0, 0, 0]] * 5))
    prior = scores.double().softmax(-1)[:, 0]
    torch.testing.assert_close(q[:, 0], -prior.log())
    torch.testing.assert_close(q[:, 1], -(prior * (1 - 0.875 * 0.5) + 0.25).log())
    weight[:, 8] = 0.1
    with pytest.raises(ValueError, match="invalid address"):
        scoring.distributions(
            scores, ids, {k: weight for k in scoring.ARMS[1:]}, torch.zeros(5, dtype=torch.long)
        )


def test_tie_at_zero_mass():
    logits = torch.zeros(2, 8)
    ids = torch.zeros((2, 32), dtype=torch.long)
    weights = torch.zeros_like(ids, dtype=torch.float64)
    loss, top = scoring.distributions(
        logits, ids, {k: weights for k in scoring.ARMS[1:]}, torch.tensor([1, 2])
    )
    assert not top.count_nonzero()
    assert torch.all(loss == loss[:, :1])
