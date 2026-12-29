from dataclasses import replace

import numpy as np
import pytest
import torch

from context_dev import depth, score
from evaluation import inference
from evaluation import controls as ar
from evaluation import development as dev

architecture = pytest.importorskip("architecture")
controls = pytest.importorskip("controls")


def research(**opts):
    torch.manual_seed(2718)
    return architecture.build_model(architecture.preset("tiny", **opts)).eval()


@pytest.mark.parametrize(
    "decoder,cell,history,route",
    [
        ("diffusion", "deterministic", "local", "exhaustive"),
        ("ar", "deterministic", "persistent", "indexed"),
        ("diffusion", "diffusion", "persistent", "lexical"),
        ("ar", "diffusion", "local", "exhaustive"),
    ],
)
@torch.no_grad()
def test_eight_equivalent_to_independent_tied_configuration(decoder, cell, history, route):
    m = research(
        decoder=decoder,
        refinement=cell,
        location=history,
        rounds=2,
        retrieval=route,
        supervision="none",
        copy_dim=64,
    )
    view = depth.Eight(m)
    before = depth.fingerprint(m, view)
    reference = architecture.build_model(replace(m.cfg, rounds=8)).eval()
    reference.load_state_dict(m.state_dict(), strict=True)
    x = torch.randint(96, (1, 224))
    seed = (300,)
    a = inference.prefill(view, x[:, :193], seed)
    b = inference.prefill(reference, x[:, :193], seed)
    if history == "persistent":
        torch.testing.assert_close(a.state.latent, b.state.latent, atol=0.0, rtol=0.0)
    first, generated, pages, _, _ = inference.read(view, a, generate=True)
    other, expected, chosen, _, _ = inference.read(reference, b, generate=True)
    for u, v in ((first, other), (generated, expected), (pages, chosen)):
        torch.testing.assert_close(u, v, atol=0.0, rtol=0.0)
    baseline = dev.score_suffix(reference, x, 32)[0]
    assert baseline == dev.score_suffix(view, x, 32)[0]
    ctx = inference.prefill(view, x[:, :192])
    labels = x[:, 192:]
    nll = inference.continuation_nll(view, ctx, labels)
    assert nll.mean().item() == pytest.approx(baseline["nll"], abs=2e-5)
    changed = labels.clone()
    changed[:, 4:] = (changed[:, 4:] + 37) % 96
    torch.testing.assert_close(nll[:, :4], inference.continuation_nll(view, ctx, changed)[:, :4])
    after = depth.fingerprint(m, view)
    depth.validate(dict(before=before, after=after), True)
    assert m.cfg.rounds == 2 and m.refiner.cfg.rounds == 2


@pytest.mark.parametrize("family", ["dense", "window", "linear", "sparse", "hybrid"])
@torch.no_grad()
def test_native_controls_against_independent_prefix_calls(family):
    torch.manual_seed(191)
    m = controls.build_model(controls.preset("tiny", family=family)).eval()
    x = torch.randint(96, (1, 192))
    value = ar.score_suffix(m, x, 32)[0]
    per_token = inference.continuation_nll(m, inference.prefill(m, x[:, :160]), x[:, 160:])
    assert value["nll"] == pytest.approx(per_token.mean().item(), abs=2e-5)
    probe = score.answer(m, x[:, :160], x[:, 160:164], 9000)
    assert probe["answer_nll"] == pytest.approx(per_token[:, :4].mean().item(), abs=2e-5)
    with pytest.raises(ValueError, match="tied state"):
        depth.Eight(m)


def test_disabled_untied_and_unapproved_overrides():
    for options in (
        {},
        {"refinement": "deterministic", "tied": False, "rounds": 2},
        {"refinement": "deterministic", "rounds": 8},
    ):
        with pytest.raises(ValueError, match="tied state"):
            depth.Eight(research(**options))
    m = research(refinement="deterministic", rounds=2)
    view = depth.Eight(m)
    with pytest.raises(ValueError, match="inference"):
        view.commit(torch.zeros(1, 32, dtype=torch.long))
    with torch.no_grad():
        for options in ({"no_copy": True}, {"rounds": 2}, {"force": True}, {"shuffle": True}):
            with pytest.raises(ValueError, match="override"):
                view.predict(
                    None,
                    seed=42,
                    generate=False,
                    prefix=None,
                    diagnostics=options,
                    return_state=False,
                )
        with pytest.raises(ValueError, match="labels"):
            view.prepare(None, None, False, True, None)
        before = depth.fingerprint(m, view)
        m.bos.add_(0.01)
        with pytest.raises(ValueError, match="sentinel"):
            depth.validate(dict(before=before, after=depth.fingerprint(m, view)), True)
    with pytest.raises(ValueError, match="tied state"):
        depth.Eight(m.train())


def test_16k_order_and_evidence_removal():
    doc = np.random.default_rng(500).integers(0, 96, 16384, dtype=np.uint32)
    views = score.contexts(doc, "math", 6)
    assert np.array_equal(doc[-4096:], views["short"])
    assert np.array_equal(views["shuffled"][-4096:], doc[-4096:])
    chunks = lambda v: sorted(b.tobytes() for b in v[:-4096].reshape(-1, 128))
    assert chunks(views["shuffled"]) == chunks(doc)
    assert not np.array_equal(doc, views["shuffled"])
    assert np.array_equal(score.contexts(doc, "math", 6)["shuffled"], views["shuffled"])
    gaps = []
    for j in range(20):
        (a, b), y, p = score.probes(doc, 0, j)
        assert np.array_equal(a[p + 8 : p + 12], y)
        assert np.array_equal(a[-8:], b[-8:])
        assert np.array_equal(b[:-8], doc[: 16384 - 40])
        gaps.append(p + 12 <= 12288)
    assert sum(gaps) == 16


@torch.no_grad()
def test_real_tiny_16k_copy_path_agrees_with_frozen_reader():
    doc = np.random.default_rng(535).integers(0, 96, 16384, dtype=np.uint32)
    m = research(
        refinement="deterministic",
        rounds=2,
        copy_dim=64,
        decoder="ar",
        retrieval="lexical",
        supervision="none",
    )
    (language,) = score._language(m, doc[None], "english", 0, np.ones(96, dtype=np.int32))
    assert set(language["scores"]) == set(score.MODES)
    trial = score._probe(m, doc, 0, 0)
    prior = dev.retrieval_row(m, doc, 16384, 0, 0)
    assert trial["scores"]["intact"]["first_nll"] == pytest.approx(prior["nll"], abs=2e-5)
    assert trial["scores"]["intact"]["exact"] == prior["exact"]
    assert trial["scores"]["removed"]["exact"] == prior["removed"]
