"""Synthetic gate, selected-page isolation, dormant-position and width checks."""

from unittest.mock import patch

import pytest
import torch

import architecture
from architecture import routing
from architecture.tests.content_probe import fixture, UNSEEN
from content_reader import FrozenReader, predict, score_slots
from content_reader import frozen


def test_digest_and_shape():
    r = FrozenReader()
    assert r.kernel.shape == (32, 16, 16) and not list(r.parameters()) and not r.training
    assert r.kernel.flatten(1).abs().amax(1).count_nonzero() == 4
    with patch.object(frozen, "KERNEL_SHA256", "0" * 64), pytest.raises(ValueError, match="digest"):
        FrozenReader()
    with pytest.raises(ValueError):
        r(torch.ones(16), torch.ones(2, 16))


def test_equality_only_and_no_other_history():
    x, _, pair, _ = fixture(92713, UNSEEN)
    prefix = x[:, :-32]
    reader = FrozenReader()
    read = reader.from_prefix(prefix, pair)
    top, conf = read.top()
    assert torch.equal(top[:, :4], x[:, -32:-28])
    assert top[:, 4:].eq(-1).all() and conf[:, 4:].eq(0).all()
    permuted = reader.from_prefix(prefix * 2437 + 4, pair.flip(-1))
    y, w = permuted.top()
    assert torch.equal(y[:, :4], top[:, :4] * 2437 + 4)
    torch.testing.assert_close(conf, w)
    # Perturb all other pages. The selected pair and visible page are unchanged.
    pages = prefix.reshape(len(x), -1, 16)
    clean = torch.arange(pages.size(1))[None, :, None].eq(pair[:, None]).any(-1)
    clean[:, -1] = True
    alternate = torch.where(clean[:, :, None], pages, torch.zeros_like(pages))
    changed = reader.from_prefix(alternate.flatten(1), pair)
    torch.testing.assert_close(read, changed, rtol=0, atol=0)
    with pytest.raises(ValueError):
        reader.from_prefix(prefix, pair[:, :1].expand(-1, 2))
    for bad in (-2, 29, 30, 31):
        with pytest.raises(ValueError):
            reader.from_prefix(prefix, torch.full_like(pair, bad))
    with pytest.raises(ValueError):
        reader.from_prefix(prefix[:, :-1], pair)


def test_no_history_flat_scores_abstain_and_duplicate_pooling():
    r = FrozenReader()
    empty = r.from_prefix(torch.zeros(1, 0, dtype=torch.long), torch.tensor([[-1, -1]]))
    assert not empty.informative.any() and empty.top()[0].eq(-1).all()
    none = r(torch.ones(16, dtype=torch.long), torch.zeros(2, 16, dtype=torch.long))
    assert not none.informative.any() and none.top()[1].eq(0).all()
    ids = none.ids.clone()
    ids[:4] = torch.tensor([3, 4, 3, 7])
    support = torch.arange(32) < 4
    mass = torch.zeros(32, 32)
    mass[:, :4] = torch.tensor([0.25, 0.4, 0.2, 0.15])
    result = none._replace(
        ids=ids, valid=support, log_pointer=mass.log(), informative=torch.ones(32, dtype=torch.bool)
    )
    tokens, scores = result.top()
    assert tokens.eq(3).all()
    torch.testing.assert_close(scores, torch.full_like(scores, 0.45))


@pytest.mark.parametrize("decoder", ["ar", "diffusion"])
@torch.inference_mode()
def test_prediction_original_weights_gate_and_bank_unchanged_across_widths(decoder):
    torch.manual_seed(191)
    c = architecture.preset(
        "tiny",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        d_model=64,
        kv_heads=2,
        n_heads=4,
        ffn=128,
        body_ffn=128,
        decoder=decoder,
    )
    m = architecture.build_model(c).eval()
    r = FrozenReader()
    ids, _, _, _ = fixture(92705, UNSEEN, batch=2)
    state = m.commit(ids[:, :-32])
    snapshots = [p.clone() for p in m.parameters()]
    with (
        patch.object(routing, "select", wraps=routing.select) as select,
        patch.object(r, "forward", wraps=r.forward) as address,
    ):
        first, y, pages, mass, new = predict(m, r, state, return_state=True)
    assert select.call_count == address.call_count == 1
    assert torch.equal(new.copy_ids.dense()[:, -2:].flatten(1), y)
    assert mass.isfinite()
    for before, after in zip(snapshots, m.parameters(), strict=True):
        assert torch.equal(before, after)
    inp = ids[:, -32:].reshape(2, 1, 32)
    rot = m.rotation(inp, 480)
    plan, bank, selected, _, _ = m.prepare(inp, rot, False, False, state, read_only=True)
    assert torch.equal(pages, selected[:, 0])
    h = m.denoise(inp.new_full(inp.shape, c.mask_id), inp.new_full((2, 1), 4), rot, plan, bank)[0]
    read = bank[5]
    fresh = r(
        ids[:, -48:-32].unsqueeze(1), read.ids.view(2, 1, 2, 16), read.valid.view(2, 1, 2, 16)
    )
    terms = m.copy_head.terms(h, read)
    pointer = fresh.log_pointer[:, 0, 0].exp()
    vocab = m.logits(h[:, 0, 0]).softmax(-1)
    expected = terms.log_keep[:, 0, 0, None].exp() * vocab
    expected.scatter_add_(-1, read.ids[:, 0], terms.log_copy[:, 0, 0, None].exp() * pointer)
    torch.testing.assert_close(first.exp(), expected, rtol=2e-6, atol=1e-6)
    off = ~fresh.informative
    torch.testing.assert_close(
        score_slots(m, h, bank, off, fresh), m.score_slots(h, bank, off), rtol=0, atol=0
    )
    with pytest.raises(ValueError):
        score_slots(m, h, bank, off, fresh._replace(ids=fresh.ids + 1))
    for option in ("no_copy", "no_sparse"):
        base = m.predict(state, generate=False, diagnostics={option: True})
        intervention = predict(m, r, state, generate=False, diagnostics={option: True})
        torch.testing.assert_close(base, intervention, rtol=0, atol=0)
    original = m.predict(state, prefix=y[:, :6], generate=False)
    offslot = predict(m, r, state, prefix=y[:, :6], generate=False)
    torch.testing.assert_close(original, offslot, rtol=0, atol=0)
    shuffled = predict(m, r, state, generate=False, diagnostics={"shuffle": True})
    assert torch.equal(pages, shuffled[2]) and shuffled[0].isfinite().all()
