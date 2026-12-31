import torch
import numpy as np
import pytest
from types import SimpleNamespace

from architecture.copy_read import Terms
from copy_state.extract import gather, adjusted
from copy_state.training import unique
from copy_state import Record


def test_duplicates_missing_and_extreme_gate():
    p = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float64)
    vocab = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    ids = torch.tensor([[[0, 1, 0]]])
    read = SimpleNamespace(ids=ids, valid=torch.ones_like(ids, dtype=torch.bool))
    truth = torch.arange(32).remainder(4).view(1, 1, 32)
    logits = torch.linspace(-80.0, 80.0, 32).view(1, 1, -1).double()
    terms = Terms(
        p.expand(1, 1, 32, 3).log(),
        torch.nn.functional.logsigmoid(-logits),
        torch.nn.functional.logsigmoid(logits),
    )
    x = gather(terms, read, truth, vocab.log()[truth])
    dense = torch.zeros((4,), dtype=torch.float64).scatter_add(0, ids[0, 0], p)
    assert torch.isneginf(x.posterior[truth >= 2]).all()
    record = Record(*(z.numpy() for z in x))
    for shift in (-2.0, 0.0, 5.0):
        d = torch.full_like(logits, shift)
        tilted = adjusted(terms, d)
        token_probs = (
            tilted.log_copy.exp()[..., None] * dense
            + tilted.log_keep.exp()[..., None] * vocab
        )
        torch.testing.assert_close(token_probs.sum(-1), torch.ones_like(logits))
        loss = -token_probs.gather(-1, truth[..., None]).squeeze(-1).log()
        torch.testing.assert_close(torch.from_numpy(record.changed(d.numpy())), loss)
    empty = terms._replace(
        log_keep=torch.zeros_like(logits), log_copy=torch.full_like(logits, -torch.inf)
    )
    changed = adjusted(empty, torch.full_like(logits, 20))
    assert torch.equal(changed.log_keep, torch.zeros_like(logits))
    assert torch.isneginf(changed.log_copy).all()
    with pytest.raises(ValueError):
        gather(empty, read, truth, vocab.log()[truth])


def test_repeated_suffix_and_document_rejected():
    x = np.arange(16384, dtype="<u4")
    y = x + 30
    unique([x, y])
    with pytest.raises(ValueError):
        unique([x, x])
    y[-256:] = x[-256:]
    with pytest.raises(ValueError):
        unique([x, y])
