from types import SimpleNamespace

import numpy as np
import pytest
import torch

from architecture.copy_read import Terms
from copy_state import Record
from copy_state.controls import predict
from copy_state.dense import addresses
from copy_state.extract import gather
from copy_state.literal import literal_block


def test_explicit_full_vocab_and_aligned_scalar_states():
    g = torch.Generator().manual_seed(42)
    vocab = torch.randn((32, 11), generator=g, dtype=torch.float64)
    word = torch.arange(32).remainder(11)
    ids = torch.tensor([1, 4, 4, 9]).expand(32, 4)
    ptr = torch.randn((32, 4), generator=g, dtype=torch.float64)
    pair = torch.randn((32, 2), generator=g, dtype=torch.float64)
    fits = {
        k: dict(weights=torch.randn(n, generator=g).tolist())
        for k, n in (
            ("B", 1),
            ("C", 3),
            ("D", 4),
            ("Slot", 4),
            ("Last", 4),
            ("Gate", 4),
        )
    }
    actual, proof, err = literal_block(vocab, ptr, ids, pair, word, fits, evidence=32)
    assert err < 1e-13 and len(proof) == 32
    read = SimpleNamespace(ids=ids[:1], valid=torch.ones(1, 4, dtype=torch.bool))
    terms = Terms(ptr.log_softmax(-1).unsqueeze(0), pair[:, 0][None], pair[:, 1][None])
    stats = gather(
        terms, read, word[None], vocab.log_softmax(-1).gather(1, word[:, None]).T
    )
    expected = predict(Record(*(v.numpy() for v in stats)), fits)
    assert set(expected) == set(actual)
    for name, y in expected.items():
        np.testing.assert_allclose(y[0], actual[name], atol=1e-12, rtol=0)
    other = word.clone()
    other[13:] = (other[13:] + 1) % 11
    _, alt, _ = literal_block(vocab, ptr, ids, pair, other, fits, evidence=32)
    assert proof[:14] == alt[:14] and proof[14:] != alt[14:]


def test_prefix_distinctness_and_alignment():
    x = torch.arange(4096)[None]
    pages = torch.tensor([1, 5]).repeat(1, 8, 1)
    read = SimpleNamespace(
        ids=x[0].view(-1, 16)[pages].flatten(-2),
        valid=torch.ones(1, 8, 32, dtype=torch.bool),
    )
    addresses(x, pages, read)
    for new in (1, 239, 240, -1):
        other = pages.clone()
        other[0, 0, 1] = new
        with pytest.raises(ValueError, match="precede"):
            addresses(x, other, read)
    read.ids[0, 1, 0] += 1
    with pytest.raises(ValueError, match="wrong retrieved"):
        addresses(x, pages, read)
