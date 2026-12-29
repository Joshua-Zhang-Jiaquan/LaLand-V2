"""Native and frozen-plan scorers on invented IDs. No data, model file or scheduler."""

import numpy as np
import pytest
import torch

from architecture import Model, preset
from loop_effect import scoring, view


@pytest.fixture
def fixture():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1547)
        c = preset(
            "tiny",
            retrieval="lexical",
            supervision="none",
            copy_dim=64,
            refinement="deterministic",
            rounds=2,
            encoder_layers=1,
            denoiser_layers=1,
        )
        model = Model(c).eval().requires_grad_(False)
        docs = np.random.default_rng(3128).integers(0, 94, size=(2, 16384), dtype="<u4")
        yield model, docs


@torch.inference_mode()
@pytest.mark.parametrize("bf16", [False, True])
def test_suffix_matches_and_prepares_once(fixture, bf16, monkeypatch):
    model, docs = fixture
    used = []
    observer = view.prepare

    def read(*a, **kw):
        used.append(kw["read_only"])
        return observer(*a, **kw)

    monkeypatch.setattr(view, "prepare", read)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        entries = scoring.text(model, docs, 2, 0, 4096)
    assert used == [False]
    for index, row in enumerate(entries):
        assert row["index"] == index and row["domain"] == "math"
        cell = row["4096"]
        assert tuple(cell["first"]) == tuple(cell["loss"]) == view.ARMS
        assert all(0 < cell["first"][k] < cell["loss"][k] for k in view.ARMS)
        assert all(x > 0 for x in cell["rms"].values())
    with pytest.raises(ValueError, match="pairing"):
        scoring.text(model, docs, 0, 1, 4096)


@torch.inference_mode()
@pytest.mark.parametrize("n", [3, 4])
def test_prediction_precedes_target(fixture, n):
    model, docs = fixture
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        past = model.commit(torch.from_numpy(docs[:1, :256].astype(np.int64)))
        a = scoring.answer(model, past, 394, docs[0, 256 : 256 + n], verify=True)
        assert a["tokens"] == n and tuple(a["scores"]) == view.ARMS
        y = model.predict(past, seed=394)[1][0, :n].cpu().numpy().astype("<u4")
        assert scoring.answer(model, past, 394, y, verify=True)["scores"]["two"]["exact"] == 1
        y[-1] = (y[-1] + 1) % model.cfg.text_vocab
        assert scoring.answer(model, past, 394, y, verify=False)["scores"]["two"]["exact"] == 0


@torch.inference_mode()
def test_removed_and_linked(fixture):
    model, docs = fixture
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        record = scoring.single(model, docs[0], 0, 0)
        assert record["intact"]["tokens"] == record["removed"]["tokens"] == 4
        identity = {"id": 20, "domain": "english", "task": "span"}
        anns = [dict(answer=(p, p + 4)) for p in range(256, 768, 32)]
        result = scoring.document(model, identity, docs[0], anns)
        assert len(result["answers"]) == 16
        anns[8]["answer"] = (280, 284)
        with pytest.raises(ValueError, match="clean block"):
            scoring.document(model, identity, docs[0], anns)
