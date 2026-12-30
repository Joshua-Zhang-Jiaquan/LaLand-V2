"""Generated tiny S17-style fixtures only. No recorded pairs, weights or held-out data."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import model as block
from architecture import build_model, preset
from chain_dev.mix import Mass
from read_horizon.scoring import score
from shared_reader.reader import Ready


def _example(**options):
    cfg = preset(
        "tiny",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        encoder_layers=1,
        denoiser_layers=1,
        **options,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(107)
        m = build_model(cfg).eval().requires_grad_(False)
        m.copy_head.gate.bias.fill_(0.25)
    docs = np.full((2, 16384), 91, dtype="<u4")
    pages = docs.reshape(2, 1024, 16)
    # Two distant hits, then one recent and one distant hit. Row two uses
    # identical pairs throughout. The first target also exercises the pointer.
    pages[0, [0, 767, 1007, 1009]] = np.arange(16)
    pages[0, 1008, 0] = 0
    return m, docs


def _bf16():
    return torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)


def _reference(m, gold, rot, past, pair, start):
    """Recreate the background explicitly from all prefix writes and the two read lanes."""
    if start:
        per = block.state_of(past.keys.dense()[:, start:], past.values.dense()[:, start:])
        states = per.cumsum(1)
        past = past._replace(prior=states[:, -2:-1], full=states[:, -1:])
    plan, bank, _, _, end = m.prepare(gold, rot, False, False, past, diagnostics={"force": pair})
    _, k, v, valid, _, copy = bank
    suffix = block.state_of(end.keys.dense()[:, -16:], end.values.dense()[:, -16:])
    accumulated = torch.cat((past.full, suffix), 1).cumsum(1)
    older = torch.cat((past.prior, accumulated[:, 1:15:2]), 1)
    included = (pair >= start).repeat_interleave(16, dim=-1)
    removed = block.state_of(k[:, :, :, 16:], v[:, :, :, 16:], included)
    bg = torch.arange(16112, 16368, 32) - 16 * start - included.sum(-1)
    prepared = rot, plan, (older - removed, k, v, valid, bg, copy)
    # Ready.causal's first result is the native model. Give its unused second
    # result a zero address mass so no lookup or external selector is required.
    mass = Mass(copy.ids.flatten(0, 1), torch.zeros((16, 4, 32), dtype=torch.float64))
    view = SimpleNamespace(model=m, pair=pair, prepared=prepared, mass=mass)
    return Ready.causal(view, gold)[0]


@torch.inference_mode()
def test_absolute_pairs_and_per_slot_scores_agree_with_direct_replay():
    m, docs = _example()
    docs.flags.writeable = False
    with _bf16():
        losses, full, short = score(m, docs)
        assert tuple(losses) == ("FF", "RF", "FR", "RR")
        assert full[0, :2].tolist() == [[767, 0], [1007, 767]]
        assert short[0, :2].tolist() == [[1006, 1005], [1007, 1008]]
        assert torch.equal(full[1], short[1])
        assert not torch.equal(losses["FF"][0, 0], losses["FR"][0, 0])
        assert torch.equal(losses["FF"][1], losses["FR"][1])
        assert torch.equal(losses["RF"][1], losses["RR"][1])
        assert not torch.equal(losses["FF"], losses["RF"])

        seq = torch.tensor(docs.astype("int64"))
        gold = seq[:, -256:].view(2, 8, 32)
        rot = m.rotation(gold, 16128)
        for start, pair in ((0, full), (768, short)):
            past = m.commit(seq[:, 16 * start : -256])
            native = m.prepare(gold, m.rotation(gold, 16128 - 16 * start), False, False, past)
            assert pair.shape == (2, 8, 2) and pair.dtype == torch.long
            assert torch.equal(native[2] + start, pair)
        original = m.commit(seq[:, :-256])
        for label, actual in losses.items():
            pair = full if label[1] == "F" else short
            expected = _reference(m, gold, rot, original, pair, 768 if label[0] == "R" else 0)
            assert actual.shape == (2, 8, 32) and actual.dtype == torch.float64
            assert torch.isfinite(actual).all() and torch.equal(actual, expected)


@torch.inference_mode()
def test_current_and_future_edits_are_invisible_before_the_first_edit():
    m, docs = _example()
    other = docs.copy()
    other[:, 16128 + 7 :] = 50
    with _bf16():
        a, f, s = score(m, docs)
        b, ff, ss = score(m, other)
    assert torch.equal(f[:, 0], ff[:, 0]) and torch.equal(s[:, 0], ss[:, 0])
    assert not torch.equal(f[:, 1], ff[:, 1])
    for key in a:
        assert torch.equal(a[key][:, 0, :7], b[key][:, 0, :7])
        assert not torch.equal(a[key], b[key])


def test_reject_wrong_precision_architecture_and_nonclean_inputs():
    m, docs = _example()
    with pytest.raises(ValueError, match="inference"):
        score(m, docs)
    gated, _ = _example(memory="gated")
    with torch.inference_mode(), _bf16():
        with pytest.raises(ValueError, match="S17"):
            score(gated, docs)
        for bad in (docs[:, -4096:], docs[:1], docs.astype("float32"), docs.astype("int64") - 1):
            with pytest.raises(ValueError, match="clean"):
                score(m, bad)
        docs[0, -1] = m.cfg.mask_id
        with pytest.raises(ValueError, match="clean"):
            score(m, docs)
