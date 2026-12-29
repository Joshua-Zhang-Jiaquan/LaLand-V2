import pytest
import torch
import torch.nn.functional as F

from evaluation import development as dev, linked
from evaluation.tests.test_linked import mock_parts


def copied(decoder, **options):
    arch = pytest.importorskip("architecture")
    torch.manual_seed(232)
    return arch.build_model(arch.preset("tiny", decoder=decoder, copy_dim=64, **options)).eval()


@pytest.mark.parametrize("decoder", ["ar", "diffusion"])
@torch.inference_mode()
def test_all_copy_logits_equal_independent_one_token_prefixes(decoder, monkeypatch):
    m = copied(decoder)
    x = torch.randint(96, (2, 384))
    y = x[:, -64:]
    initial = m.score_slots
    captured = {active: torch.full((2, 2, 32, 96), float("nan")) for active in (True, False)}

    def observe(h, bank, selection, *, copy=True):
        values = initial(h, bank, selection, copy=copy)
        if type(selection) is int:
            captured[copy][:, :, selection] = values
        else:
            captured[copy][selection] = values
        return values

    with monkeypatch.context() as patch:
        patch.setattr(m, "score_slots", observe)
        rows = dev.score_suffix(m, x, suffix=64, head_off=True)
    assert not torch.equal(captured[True], captured[False])
    for block in range(2):
        start = x.size(1) - 64 + block * 32
        state = m.commit(x[:, :start])
        for k in range(32):
            # Neither the next token nor any later text is passed to this call.
            prefix = x[:, start : start + k]
            live, _, pages, _ = m.predict(state, prefix=prefix, generate=False)
            off, _, fixed, _ = m.predict(
                state, prefix=prefix, generate=False, diagnostics={"no_copy": True}
            )
            torch.testing.assert_close(pages, fixed)
            torch.testing.assert_close(live, captured[True][:, block, k], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(off, captured[False][:, block, k], atol=2e-5, rtol=2e-5)
    for active, name in [(True, "nll"), (False, "head_off_nll")]:
        expected = (
            F.cross_entropy(captured[active].reshape(-1, 96), y.flatten(), reduction="none")
            .reshape(2, -1)
            .mean(1)
        )
        torch.testing.assert_close(torch.tensor([r[name] for r in rows]), expected)


@pytest.mark.parametrize("decoder", ["ar", "diffusion"])
@torch.inference_mode()
def test_copy_ablation_reuses_reads_and_matches_deployed_generation(decoder, monkeypatch):
    m = copied(decoder, retrieval="indexed")
    x = torch.randint(96, (1, 512))
    annotation = [dict(answer=(448, 452), evidence=[0, 128])]
    state = m.commit(x[:, :448])
    prepared, route = linked._read(m, state, 77, "learned")
    for active in (True, False):
        predicted, first, _ = linked._predict(m, prepared, 77, copy=active)
        live, y, pages, _ = m.predict(state, seed=77, diagnostics={"no_copy": not active})
        assert y[0, :4].tolist() == predicted.tolist() and pages[0].tolist() == route["pages"]
        torch.testing.assert_close(live, first)
    observed = []
    raw = linked._read

    def record(m, state, seed, mode, *args):
        observed.append(mode)
        return raw(m, state, seed, mode, *args)

    monkeypatch.setattr(linked, "_read", record)
    row = linked.score_document(
        m, x[0].numpy(), annotation, "related", 77, oracle=True, head_off=True
    )[0]
    assert observed == ["learned", "oracle", "wrong"]
    for key in observed:
        assert row[key]["causal_nll"] > 0 and row[key + "_head_off"]["causal_nll"] > 0


def test_offline_paired_head_effects(monkeypatch):
    parts = mock_parts()
    docs = [
        doc for pair in zip(parts[0]["records"], parts[1]["records"], strict=True) for doc in pair
    ]
    monkeypatch.setattr(linked, "BINDINGS", linked._commitment(docs))
    for p in parts:
        p["head_off"] = True
        for doc in p["records"]:
            for r in doc["answers"]:
                for key in ("learned", "oracle", "wrong"):
                    r[key + "_head_off"] = dict(r[key], causal_nll=r[key]["causal_nll"] + 0.25)
    summary = linked.linked_aggregate(parts)
    assert summary["paired"]["learned_head_off_minus_learned_causal_nll"]["ci95"] == [0.25, 0.25]
    assert summary["paired"]["oracle_head_off_minus_oracle_causal_nll"]["estimate"] == 0.25
    parts[0]["head_off"] = False
    with pytest.raises(ValueError):
        linked.linked_aggregate(parts)


def test_offline_language_fixed_route_contrast():
    from evaluation.score_checkpoint import _head_effect
    from evaluation.tests.test_development import shard

    example = shard()
    for row in example["rows"]:
        for length in ("short", "long"):
            score = row[length]
            score.update(
                {
                    "head_off_" + k: v + 0.125 if k == "nll" else v
                    for k, v in score.items()
                    if k != "background"
                }
            )
    report = dev.aggregate([example])
    assert report["metrics"]["long"]["head_off_minus_live_nll"] == pytest.approx(0.125)
    assert _head_effect(report["rows"])["long"]["ci95"] == [0.125, 0.125]
