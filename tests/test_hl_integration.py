"""Inference, persistence and immutable baseline checks. No trainer or tokenizer fitting."""

import argparse
import json
from pathlib import Path

import pytest
import torch

from laland.audit import counts
from laland.config import recipe as stock
from laland.data import checksum
from laland.hl_checkpoint import publish_pair
from laland.hl_config import digest, ownership, recipe, seed
from laland.hl_data import Corpus, fixture, pack
from laland.hl_evaluate import evaluate
from laland.hl_model import Pair
from laland.hl_objective import Objective
from laland.hl_report import hierarchical
from laland.schedule import allocate


def test_immutable():
    import laland

    assert (
        checksum(Path(laland.__file__).parent / "recipe.json")
        == "128dad72550df7368d0d81b1ffdb5395310f5cf834e6f7f645c96c3d80276792"
    )
    assert counts("1b")["total"] == 998871202
    rows = list(allocate(stock(), 1048576))
    assert len(rows) == 45805 and sum(r["inputs"] for r in rows) == 29999759360


@torch.no_grad()
def test_fixture_through_report(tmp_path):
    path = tmp_path / "store"
    pack(fixture(tmp_path / "input"), path, 32)
    store = Corpus(path)
    c = recipe("tiny")
    p = Pair(c).eval()
    run = dict(
        config=c,
        history=True,
        variant=p.variant,
        seed=42,
        world=1,
        data=store.digest,
        tokenizer=digest(None),
    )
    ck = publish_pair(
        tmp_path, run, 0, Objective(p).state_dict(), dict(cursor=0), ownership(p), 1.0
    )
    out = tmp_path / "results.json"
    evaluate(
        argparse.Namespace(
            data=path,
            checkpoint=ck,
            device="cpu",
            draws=1,
            limit=12,
            trials=20,
            length=None,
            out=out,
            suite="confirmation",
            controls=True,
        )
    )
    r = json.loads(out.read_text())
    assert r["fixture"] and r["changed_fraction"].keys() == {"no_history", "zero_gate", "shuffle"}
    with pytest.raises(ValueError, match="non-fixture"):
        hierarchical([(dict(r, seed=s), dict(r, seed=s)) for s in (42, 43, 44)], draws=50)
    dev_result = dict(r, suite="development")
    assert hierarchical(
        [(dict(dev_result, seed=s), dict(dev_result, seed=s)) for s in (42, 43, 44)], draws=50
    ) == [
        0.0,
        0.0,
    ]


@torch.no_grad()
def test_batched_choice_no_padding_in_read():
    p = Pair(recipe("tiny"), "diffusion").eval()
    prompts = [[1, 2, 3], [3, 9, 2, 1, 0, 0, 1, 2, 4]]
    logits = p.choice_logits(prompts, ["a", "b"])
    for i, tokens in enumerate(prompts):
        solo = p(torch.tensor([tokens]), documents=["ab"[i]], seed=seed("eval"))
        torch.testing.assert_close(logits[i], solo[0, -1], atol=8e-5, rtol=2e-5)


def test_cached_gradients():
    torch.manual_seed(42)
    p = Pair(recipe("tiny", page=2)).eval()
    x = torch.randint(101, (1, 24))
    weights = (
        p.low.embed.weight,
        p.high.bridge.weight,
        p.high.archive.v.weight,
        p.high.refiner.out.weight,
    )
    batched = p(x)
    state = p.initial(1)
    logits = []
    for token in x.T:
        y, state = p.step(token, state)
        logits.append(y)
    cached = torch.cat(logits, 1)
    torch.testing.assert_close(batched, cached, atol=8e-5, rtol=2e-5)
    # The unnormalized sum scales with the vocabulary. Compare relative vector error.
    for a, b in zip(
        *(
            torch.autograd.grad(y.square().sum(), weights, retain_graph=True)
            for y in (batched, cached)
        )
    ):
        assert (a - b).norm() < 3e-5 * a.norm()

    # The actual token objective uses per-coordinate tolerances.
    def gradients(y):
        return torch.autograd.grad(torch.nn.functional.cross_entropy(y[0, :-1], x[0, 1:]), weights)

    for a, b in zip(gradients(batched), gradients(cached)):
        torch.testing.assert_close(a, b, atol=8e-5, rtol=2e-5)
