from copy import deepcopy
import math
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import evaluate
import model
from data import TOKENIZER, PANEL
from evaluation import development as d


@torch.no_grad()
def test_prefix_only_and_masked_loss():
    torch.manual_seed(111)
    m = model.LaLaLanD(model.tiny(True)).eval()
    text = torch.randint(96, (2, 512))
    scores = d.score_suffix(m, text)
    historical = evaluate.language(m, text)
    for i, metrics in enumerate(scores):
        assert metrics["masked"] == pytest.approx(historical[i][0], rel=1e-6)
        assert metrics["first"] == pytest.approx(historical[i][1], rel=1e-6)
        assert metrics["first_accuracy"] == pytest.approx(historical[i][2])
    # Independently prepare each prefix with a dummy block. Never pass the current
    # or later target blocks to the encoder in this reference.
    expected = []
    for offset in range(448, 512, 32):
        past = m.commit(text[:, :offset])
        y = torch.full((2, 1, 32), m.cfg.mask_id, dtype=torch.long)
        rot = m.rotation(y, offset)
        plan, bank, _, _, _ = m.prepare(y, rot, False, False, past)
        for k in range(32):
            t = y.new_full((2, 1), math.ceil((32 - k) / 8))
            h, _, _ = m.denoise(y, t, rot, plan, bank)
            target = text[:, offset + k]
            expected.append(F.cross_entropy(m.logits(h[:, 0, k]), target, reduction="none"))
            y[:, 0, k] = target
    actual = d.score_suffix(m, text, suffix=64)
    torch.testing.assert_close(
        torch.tensor([r["nll"] for r in actual]), torch.stack(expected).mean(0)
    )
    with pytest.raises(ValueError):
        d.score_suffix(m, text, suffix=33)
    with pytest.raises(ValueError):
        d.score_suffix(m.train(), text)


def shard(decoder="diffusion", span=16384, shift=0.0, retrieve=True):
    def row(domain, i, n=16384):
        metrics = dict(
            nll=2.0 + shift, first=3.0, accuracy=0.4, first_accuracy=0.25, background=0.1
        )
        if decoder == "diffusion":
            metrics["masked"] = 4.0 + shift
        return dict(
            domain=domain,
            id=i,
            source=f"{domain}-{i}",
            span=n,
            suffix=f"x-{domain}-{i}",
            tokens=256,
            bytes=512,
            short={**metrics, "nll": 2.25 + shift},
            long=metrics,
        )

    def trial(domain, j):
        return dict(
            domain=domain,
            id=j,
            span=span,
            source=f"trial-{domain}-{j}",
            gap=300000,
            exact=int(j < 4),
            removed=int(j == 0),
            latest=0,
            unrelated=1,
            stale=0,
            first=0,
            nll=2.0,
            background=0.1,
            region_hit=int(j < 14),
            candidate_hit=1,
            shortlist_hit=1,
            hit=0,
        )

    return dict(
        protocol=d.VERSION,
        split="development",
        panel=PANEL,
        tokenizer=TOKENIZER,
        decoder=decoder,
        region_metric="coarse_top4",
        span=span,
        retrieve=retrieve,
        rank=0,
        world=1,
        rows=[row(domain, i) for domain in d.DOMAINS for i in range(64)],
        trials=(
            [trial(domain, j) for domain in d.DOMAINS[:2] for j in range(20)] if retrieve else []
        ),
        constructed=(
            [row(domain, i, span) for domain in d.DOMAINS[:2] for i in range(20)]
            if retrieve and span > 16384
            else []
        ),
    )


def test_metrics_and_decisions():
    original = d.aggregate([shard()])
    assert original["causal"] == 2.0 and original["denoise"] == 4.0
    assert original["metrics"]["long"]["perplexity"] == pytest.approx(math.exp(2.0))
    assert original["metrics"]["long"]["bits_per_byte"] == pytest.approx(1 / math.log(2))
    ar = d.aggregate([shard("ar", shift=-0.05)])
    assert ar["denoise"] is None and ar["domains"]["english"]["exact_given_hit"] is None
    assert d.select(original, ar)["winner"] == "B"
    bad = deepcopy(ar)
    bad["rows"][5]["suffix"] = "changed"
    with pytest.raises(ValueError):
        d.select(original, bad)
    extended = d.aggregate([shard(span=524288)])
    assert len(extended["constructed"]) == 40
    assert d.gate(extended, original)
    for key, bad_value in (("region_hit", 13), ("net", 1)):
        changed = deepcopy(extended)
        changed["domains"]["chinese"][key] = bad_value
        assert not d.gate(changed, original)
    assert not d.gate(d.aggregate([shard(shift=0.1)]), original)
    assert d.aggregate([shard(retrieve=False)])["trials"] == []


def test_aggregation_fails_closed():
    item = shard()
    for field, mutated in (
        ("rows", item["rows"][:-1]),
        ("panel", "other"),
        ("split", "test"),
        ("trials", []),
        ("rank", 2),
    ):
        with pytest.raises(ValueError):
            d.aggregate([{**item, field: mutated}])
    item = shard(span=524288)
    item["trials"][0]["gap"] = 262144
    with pytest.raises(ValueError):
        d.aggregate([item])
    item = shard()
    item["rows"][1]["long"]["nll"] = float("nan")
    with pytest.raises(ValueError):
        d.aggregate([item])
    with pytest.raises(ValueError):
        d.byte_count(np.array([0, 3]), np.array([2, 1, 3]))


def test_retrieval_row_inventory():
    torch.manual_seed(42)
    m = model.LaLaLanD(model.tiny(True)).eval()
    doc = np.random.default_rng(0).integers(0, 96, 1024, dtype="<u4")
    row = d.retrieval_row(m, doc, 1024, 1, 0)
    assert row["domain"] == "chinese" and row["gap"] > 0 and row["nll"] > 0
    assert row["source"] == d.retrieval_row(m, doc, 1024, 1, 0)["source"]


@pytest.mark.parametrize("domain", ["math", "qa"])
@pytest.mark.parametrize(
    "decoder,key", [("ar", "nll"), ("diffusion", "nll"), ("diffusion", "masked")]
)
def test_short_regression_gate_covers_all_domains(domain, decoder, key):
    ref = d.aggregate([shard(decoder)])
    report = deepcopy(ref)
    report["domains"][domain]["short"][key] *= 1.02
    assert d.gate(report, ref)
    report["domains"][domain]["short"][key] *= 1.0001
    assert not d.gate(report, ref)
