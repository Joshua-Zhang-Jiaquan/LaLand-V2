from copy import deepcopy
import numpy as np
import pytest
import torch
from torch.nn import functional as F

import model
from data import TOKENIZER, PANEL
from evaluation import linked


@torch.inference_mode()
@pytest.mark.parametrize("adjusted", [True, False])
def test_predict_live_route_parity_and_answer_isolation(adjusted):
    torch.manual_seed(33)
    m = model.LaLaLanD(model.tiny(adjusted)).eval()
    text = torch.randint(96, (1, 512))
    seed = 1337
    a = 448
    state = m.commit(text[:, :a])
    bank, route = linked._read(m, state, seed, "learned")
    generated, first, masked = linked._predict(m, bank, seed)
    actual, y, pages, _ = m.predict(state, seed=seed)
    assert route["pages"] == pages[0].tolist()
    torch.testing.assert_close(generated, y[0, :4])
    torch.testing.assert_close(first, actual)
    target = text[0, a : a + 4]
    scored = linked._score(m, bank, seed, target, None)
    assert scored["first_nll"] == pytest.approx(F.cross_entropy(actual, target[:1]).item())
    assert scored["masked_nll"] == pytest.approx(F.cross_entropy(masked, target).item())
    annotations = [dict(answer=(a, a + 4), evidence=[0, 128])]
    observed = []

    def spy(module, inputs, output):
        observed.append(inputs[0].clone())

    hook = m.table.register_forward_hook(spy)
    result = linked.score_document(m, text[0].numpy(), annotations, "update", seed, True)[0]
    hook.remove()
    assert result["learned"]["causal_nll"] == pytest.approx(scored["causal_nll"])
    # Change all answers and every future token. Prompt, routing and deployed
    # generation must be unchanged. Only the teacher-forced passes may depend on k-1.
    new = text[0].clone()
    new[a:] = (new[a:] + 1) % 96
    changed = []
    hook = m.table.register_forward_hook(lambda m, x, y: changed.append(x[0].clone()))
    linked.score_document(m, new.numpy(), annotations, "update", seed, True)
    hook.remove()
    assert observed[0].numel() == a and observed[1].eq(m.cfg.mask_id).all()
    for j in range(6):
        torch.testing.assert_close(observed[j], changed[j])
    for k in range(1, 4):
        assert observed[5 + k].flatten()[:k].tolist() == target[:k].tolist()
        assert observed[5 + k].flatten()[k:].eq(m.cfg.mask_id).all()


def test_oracle_choices_cover_required_pages():
    assert linked.required_pages("update", [0, 128]) == [8]
    assert linked.required_pages("math", [0, 128]) == [0, 8]
    pair = linked.forced_pairs("update", [0, 128], [0, 8], 30, 42)
    assert pair["oracle"][0] == 8 and pair["wrong"][1] == pair["oracle"][1]
    assert set(pair["wrong"]).isdisjoint({0, 8})
    pair = linked.forced_pairs("related", [0, 128], [0, 3], 30, 42)
    assert pair["oracle"] == [0, 8] and set(pair["wrong"]).isdisjoint({0, 8})


def mock_parts():
    records = []
    math_short = 49
    for d, j, task in linked._inventory():
        answers = []
        for q in range(16):
            width = 4
            if task == "math" and math_short:
                width = 3
                math_short -= 1
            scores = dict(first_nll=2.0, masked_nll=2.1, causal_nll=2.0, first=0, exact=0)
            if task == "update":
                scores["stale"] = 1
            answers.append(
                dict(
                    query=q,
                    tokens=width,
                    pages=1 if task in ("span", "update") else 2,
                    selected=1,
                    shortlist=1,
                    region=1,
                    stale_page=int(task == "update"),
                    learned=scores,
                    oracle=dict(scores, causal_nll=1.5),
                    wrong=dict(scores, causal_nll=2.5),
                )
            )
        records.append(
            dict(
                domain=linked.LANGUAGES[d],
                id=j,
                task=task,
                fingerprint=f"doc{d}-{j}",
                answers=answers,
            )
        )
    return [
        dict(
            protocol=linked.VERSION,
            split="development",
            panel=PANEL,
            tokenizer=TOKENIZER,
            region_metric="coarse_top4",
            decoder="diffusion",
            world=2,
            rank=r,
            oracle=True,
            records=records[r::2],
        )
        for r in [0, 1]
    ]


def test_paired_bootstrap_and_inventory(monkeypatch):
    parts = mock_parts()
    docs = [x for pair in zip(parts[0]["records"], parts[1]["records"], strict=True) for x in pair]
    monkeypatch.setattr(linked, "BINDINGS", linked._commitment(docs))
    report = linked.linked_aggregate(parts)
    assert report["overall"]["tokens"] == 1999 and report["overall"]["queries"] == 512
    assert report["overall"]["learned"]["stale_rate"] == 1
    assert report["tasks"]["math"]["page_recall"] == 0.5
    assert report["tasks"]["update"]["page_recall"] == 1.0
    assert report["paired"]["wrong_minus_oracle_causal_nll"]["ci95"] == [1.0, 1.0]
    for changed in ("fingerprint", "query", "nan"):
        bad = deepcopy(parts)
        first = bad[0]["records"][0]
        if changed == "fingerprint":
            first["fingerprint"] = "mismatch"
        elif changed == "query":
            first["answers"].pop()
        else:
            first["answers"][0]["learned"]["masked_nll"] = float("nan")
        with pytest.raises(ValueError):
            linked.linked_aggregate(bad)


@pytest.mark.parametrize(
    "opts",
    [
        dict(decoder="ar"),
        dict(memory="gated", retrieval="indexed"),
        dict(refinement="diffusion", location="persistent", rounds=2),
    ],
)
@torch.inference_mode()
def test_architecture_live_prefix_parity(opts):
    arch = pytest.importorskip("architecture")
    torch.manual_seed(112)
    m = arch.build_model(arch.preset("tiny", **opts)).eval()
    text = torch.randint(96, (1, 512))
    state = m.commit(text[:, :448])
    seed = 2027
    bank, route = linked._read(m, state, seed, "learned")
    generated, first, _ = linked._predict(m, bank, seed)
    actual, y, pages, _ = m.predict(state, seed=seed)
    assert route["pages"] == pages[0].tolist()
    torch.testing.assert_close(generated, y[0, :4])
    torch.testing.assert_close(first, actual)
    answer = text[0, 448:452]
    scores = linked._score(m, bank, seed, answer, None)
    nll = []
    for k in range(4):
        logits, _, selected, _ = m.predict(state, seed=seed, prefix=answer[:k], generate=False)
        torch.testing.assert_close(selected, pages)
        nll.append(F.cross_entropy(logits, answer[k : k + 1]))
    assert scores["causal_nll"] == pytest.approx(float(torch.stack(nll).mean()), rel=1e-5)


def test_publish_private_rows_and_receipts(tmp_path, monkeypatch):
    from evaluation import score_checkpoint as cli
    from data import read, sha

    parts = mock_parts()
    docs = [x for pair in zip(parts[0]["records"], parts[1]["records"], strict=True) for x in pair]
    monkeypatch.setattr(linked, "BINDINGS", linked._commitment(docs))
    directory = tmp_path / "000"
    identity = dict(arm="example", step=128)
    entry = cli._publish(
        directory, identity, [dict(linked=p, language=None) for p in parts], dict(world=2)
    )
    assert entry["complete"] == sha(directory / "complete.json")
    receipt = read(directory / "complete.json")
    assert set(receipt["files"]) == {"aggregate.json", "rows.json"}
    assert read(directory / "rows.json")["linked"] == docs
    public = read(directory / "aggregate.json")
    assert "records" not in public["linked"]
    assert public["linked"]["overall"]["queries"] == 512
    assert len(cli.source_id()) == 64
    (directory / "rows.json").write_text("[]")
    with pytest.raises(ValueError):
        cli._complete(directory, receipt["files"])


def test_screen_recipe_and_source_guards(tmp_path, monkeypatch):
    training = pytest.importorskip("training.config")
    from evaluation import score_checkpoint as cli
    from dataclasses import asdict

    fixed = training.Recipe(id="obj-1", steps=128).fixed()
    fixed.pop("stream", None)
    monkeypatch.setattr(training, "releases", lambda path: dict(screen=cli.diagnose.SCREEN))
    meta = dict(
        recipe=fixed,
        source=cli.OBJECTIVE_SOURCE,
        config=asdict(model.pilot(True)),
        long_dev=cli.diagnose.LONG_DEV,
        screen=cli.diagnose.SCREEN,
        inventory=cli.INVENTORY,
        data={"screen": cli.diagnose.SCREEN},
        world=8,
        seed=42,
        tokens=67108864,
        step=128,
    )
    assert cli._validate_research(meta, tmp_path).id == "obj-1"
    for bad in (
        dict(step=96),
        dict(tokens=0),
        dict(seed=43),
        dict(source="other"),
        dict(data={}),
        dict(config=asdict(model.pilot(False))),
    ):
        with pytest.raises(ValueError):
            cli._validate_research({**meta, **bad}, tmp_path)
