"""Generated IDs and tiny random CPU weights only."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from architecture import Model, preset
from ar_effect import scoring, view
from evaluation import development as dev


@pytest.fixture
def pair():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29810)
        cfg = preset(
            "tiny",
            decoder="ar",
            hierarchy=False,
            retrieval="lexical",
            supervision="none",
            copy_dim=64,
            encoder_layers=1,
            denoiser_layers=1,
        )
        anchor = Model(cfg).eval().requires_grad_(False)
        loop = (
            Model(replace(cfg, refinement="deterministic", rounds=2)).eval().requires_grad_(False)
        )
        for m in (anchor, loop):
            head = m.copy_head
            for p in (head.gate.weight, head.gate.bias, head.relative, head.gate_slot):
                p.normal_(0, 0.2)
        docs = np.random.default_rng(2408).integers(0, 94, size=(2, 16384), dtype="<u4")
        yield anchor, loop, docs


@torch.inference_mode()
@pytest.mark.parametrize("n,bf16", [(4096, False), (16384, True)])
def test_native_anchor_and_tied_text(pair, monkeypatch, n, bf16):
    anchor, model, docs = pair
    one = Model(replace(model.cfg, rounds=1)).eval().requires_grad_(False)
    one.load_state_dict(model.state_dict())
    prepare = view.prepare
    calls = []

    def tracked(*args, **kw):
        calls.append(kw["read_only"])
        return prepare(*args, **kw)

    monkeypatch.setattr(view, "prepare", tracked)
    monkeypatch.setattr(anchor, "predict", lambda *a, **kw: pytest.fail("anchor generation"))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        base = scoring.baseline(anchor, docs, 2, 0, n)
        rows = scoring.text(model, docs, 2, 0, n)
        assert calls == [False]
        seq = dev._tensor(model, docs[:, -n:])
        native = [dev.score_suffix(m, seq, suffix=256) for m in (anchor, one, model)]
    for i, row in enumerate(rows):
        assert row["domain"] == "math" and row["index"] == i
        assert base[i] == dict(
            domain="math",
            index=i,
            **{str(n): dict(loss=native[0][i]["nll"] * 256, first=native[0][i]["first"] * 8)},
        )
        cell = row[str(n)]
        assert tuple(cell["loss"]) == tuple(cell["first"]) == view.ARMS
        assert set(cell["rms"]) == set(scoring.DIAGNOSTICS)
        for arm, expected in zip(("one", "two"), native[1:], strict=True):
            assert cell["loss"][arm] == expected[i]["nll"] * 256
            assert cell["first"][arm] == expected[i]["first"] * 8


@torch.inference_mode()
@pytest.mark.parametrize("n,bf16", [(3, True), (4, False)])
def test_greedy_before_labels_and_strict_prefix_forcing(pair, monkeypatch, n, bf16):
    _, model, docs = pair
    seed = 298
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        past = model.commit(dev._tensor(model, docs[:1, :256]))
        labels = model.predict(past, seed=seed)[1][0, :n].numpy().astype("<u4")
        native, tensor = model.denoise, dev._tensor
        seen, banks = [], set()

        def observed(y, t, rot, plan, bank):
            assert t.shape == (1, 1) and t.item() == 1
            seen.append(y[0, 0].clone())
            banks.add(id(bank))
            return native(y, t, rot, plan, bank)

        def reveal(m, ids):
            assert ids is labels and len(seen) == 4 * len(view.ARMS)
            return tensor(m, ids)

        with monkeypatch.context() as mp:
            mp.setattr(model, "denoise", observed)
            mp.setattr(dev, "_tensor", reveal)
            record = scoring.answer(model, past, seed, labels, verify=False)
        assert len(banks) == 1 and len(seen) == 4 * (4 + n - 1)
        truth = tensor(model, labels)
        for i in range(4):
            for k in range(4):
                y = seen[4 * i + k]
                assert (y[:k] < model.cfg.text_vocab).all() and (y[k:] == model.cfg.mask_id).all()
            for k in range(1, n):
                y = seen[16 + i * (n - 1) + k - 1]
                assert torch.equal(y[:k], truth[:k]) and (y[k:] == model.cfg.mask_id).all()
        assert record == scoring.answer(model, past, seed, labels, verify=True)
        assert record["scores"]["two"]["exact"] == 1
        for slot in (-1, 0):
            changed = labels.copy()
            changed[slot] = (int(changed[slot]) + 1) % model.cfg.text_vocab
            result = scoring.answer(model, past, seed, changed, verify=True)["scores"]["two"]
            assert result["first"] == int(slot != 0) and result["exact"] == 0


@torch.inference_mode()
@pytest.mark.parametrize("bf16", [False, True])
def test_current_and_later_ids_do_not_reach_ar_logits(pair, bf16):
    _, model, docs = pair
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        past = model.commit(dev._tensor(model, docs[:1, :256]))
        block = dev._tensor(model, docs[:1, 256:288]).view(1, 1, 32)

        def prefix(x):
            parts, pages, _ = scoring.inputs(model, past, x)
            result = {}
            for arm, prepared in parts.items():
                h, _, _ = model.denoise(x, x.new_ones((1, 1)), *prepared)
                result[arm] = dev.slot_logits(model, h, prepared[2], (0, 0, slice(0, 4)))
            return pages, result

        pages, causal = prefix(block)
        altered = block.clone()
        altered[..., 3:] = (altered[..., 3:] + 1) % model.cfg.text_vocab
        other, repeated = prefix(altered)
        assert torch.equal(pages, other)
        for arm in view.ARMS:
            assert torch.equal(causal[arm], repeated[arm])


@torch.inference_mode()
def test_first_slot_disagreement_rejected(pair):
    _, model, _ = pair
    first = torch.zeros((1, model.cfg.text_vocab))
    predicted = torch.ones(4, dtype=torch.long)
    with pytest.raises(ValueError, match="greedy first"):
        scoring.forced(model, None, predicted, predicted, first)


def test_single_and_linked_inventory(pair):
    _, model, docs = pair
    info = dict(id=20, domain="english", task="span")
    annotations = [dict(answer=(k, k + 4)) for k in range(256, 768, 32)]
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        doc = scoring.document(model, info, docs[0], annotations)
        key = scoring.single(model, docs[1], 1, 0)
    assert doc["domain"] == "english" and doc["index"] == 20 and len(doc["answers"]) == 16
    assert key["domain"] == "chinese" and key["index"] == 0
    for row in [*doc["answers"], key["intact"], key["removed"]]:
        assert row["tokens"] == 4 and tuple(row["scores"]) == view.ARMS
        assert all(0 <= v["exact"] <= v["first"] <= 1 for v in row["scores"].values())


def test_wrong_models_and_invalid_pairing(pair):
    anchor, model, docs = pair
    with pytest.raises(ValueError, match="S29"):
        scoring.baseline(model, docs, 0, 0, 4096)
    with pytest.raises(ValueError, match="S30"):
        scoring.text(anchor, docs, 0, 0, 4096)
    for change in (dict(hierarchy=True), dict(decoder="diffusion")):
        other = Model(replace(anchor.cfg, **change)).eval().requires_grad_(False)
        with pytest.raises(ValueError, match="S29"):
            scoring.baseline(other, docs, 0, 0, 4096)
    with pytest.raises(ValueError, match="pairing"):
        scoring.baseline(anchor, docs, 0, 1, 4096)
    with pytest.raises(ValueError, match="frozen"):
        scoring.text(model.train(), docs, 0, 0, 4096)
