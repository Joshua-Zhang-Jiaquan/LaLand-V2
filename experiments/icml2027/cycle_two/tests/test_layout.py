"""No real documents, templates, private keys, or checkpoint access."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from confirmation_training.binding import bind
from cycle_two import layout
from evaluation import development as dev
from evaluation import linked
from training import train


class Model:
    cfg = SimpleNamespace(decoder="ar", text_vocab=128, retrieval="lexical")
    bos = torch.zeros(1)

    def __init__(self):
        self.seeds = []

    def commit(self, tokens):
        assert tokens.shape == (1, 16352)
        return None

    def predict(self, state, seed, diagnostics):
        self.seeds.append(seed)
        page = torch.tensor([[0, 1]])
        diagnostics.update(regions=page[:, None], candidates=page[:, None], shortlist=page[:, None])
        return torch.zeros(1, 128), torch.zeros(1, 32, dtype=torch.long), page, self.bos


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    path = tmp_path_factory.mktemp("synthetic")
    docs = np.random.default_rng(73).integers(128, size=(4, 64, 16896), dtype="<u4")
    docs.flags.writeable = False
    lengths = np.arange(1, 129, dtype="int32")

    def scores(model, seq, *, head_off):
        assert not head_off and seq.shape in ((2, 4096), (2, 16384))
        return [
            dict(
                nll=float(seq.size(1) == 4096) + 1.0,
                first=3.0,
                accuracy=0.1,
                first_accuracy=0.2,
                background=0.4,
            )
            for _ in seq
        ]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dev, "panel", lambda root: docs)
        mp.setattr(dev, "byte_lengths", lambda filename: lengths)
        mp.setattr(dev, "score_suffix", scores)
        model = Model()
        parts = [layout.evaluate(model, path, rank, 8, 16384) for rank in range(8)]
        yield path, docs, parts, model.seeds


def test_eight_ranks_and_fresh_suffixes(synthetic):
    root, docs, parts, seeds = synthetic
    assert [len(s["rows"]) for s in parts] == [32] * 8
    result = layout.aggregate(parts[::-1])
    assert layout.cases(result) == layout.commitment(root)
    assert len(result["rows"]) == 256 and len(result["trials"]) == 40
    assert result["protocol"] != dev.VERSION and result["panel"] != dev.PANEL
    assert result["causal"] == 1 and result["denoise"] is None
    for row in result["rows"]:
        doc = docs[dev.DOMAINS.index(row["domain"]), row["id"]]
        assert row["source"] == dev._digest(doc[256:16640])
        assert row["suffix"] == dev._digest(doc[16384:16640])
        assert row["suffix"] != dev._digest(doc[16128:16384])
        assert row["bytes"] == int((1 + doc[16384:16640]).sum())
    assert len(seeds) == 160 and len(set(seeds)) == 40 and min(seeds) > 9040
    assert {seeds.count(seed) for seed in seeds} == {4}
    assert len({r["source"] for r in result["trials"]}) == 40
    assert not set(range(40, 60)).intersection(j for _, j, _ in linked._inventory())
    for d, domain in enumerate(dev.DOMAINS[:2]):
        trials = [r for r in result["trials"] if r["domain"] == domain]
        gaps = [r["gap"] for r in trials]
        assert len(set(gaps)) == 10 and {gaps.count(gap) for gap in gaps} == {2}
        for j, row in enumerate(trials):
            number = 20000 + (7 * j + 3 + d) % 20
            inputs, _, _ = dev.probe(
                docs[d, 40 + j, 256:16640], 16384, number, 4200 + d * 100 + number
            )
            assert row["source"] == dev._digest(inputs)
    with pytest.raises(ValueError):
        dev.aggregate(parts)
    with pytest.raises(ValueError):
        dev._paired(result, result)


def test_training_monitor(synthetic):
    path, _, parts, _ = synthetic
    recipe = SimpleNamespace(model="research")
    assert layout.development_api(recipe) == (layout, linked)
    hook = bind(train.evaluate_dev, development_api=layout.development_api)
    score = bind(train.score, evaluate_dev=hook, development_api=layout.development_api)
    assert score.__globals__["evaluate_dev"] is hook
    assert train.development_api(recipe) == (dev, linked)
    monitor = layout.aggregate(
        [layout.evaluate(Model(), path, rank, 8, 16384, False) for rank in range(8)]
    )
    assert layout.cases(monitor) == layout.commitment(path, retrieve=False)
    assert not monitor["trials"] and layout.summary(monitor)["probes"] == 0
    complete = layout.aggregate(parts)
    layout.paired(complete, deepcopy(complete))
    assert not layout.gate(complete, complete)
    with pytest.raises(ValueError):
        layout.paired(monitor, complete)
    with pytest.raises(ValueError):
        layout.gate(monitor, monitor)
    with pytest.raises(ValueError):
        layout.evaluate(Model(), path, 0, 8, 65536)


def test_summary_uses_only_paired_metrics(synthetic):
    _, _, parts, _ = synthetic
    copy = deepcopy(parts)
    for part in copy:
        for t in part["trials"]:
            t.update(
                region_hit=int(t["id"] < 14),
                hit=int(t["id"] < 10),
                exact=int(t["id"] < 4),
                removed=int(t["id"] == 2),
            )
    report = layout.aggregate(copy)
    assert layout.gate(report, layout.aggregate(parts))
    report["linked"] = {"private": "diagnostic"}
    summary = layout.summary(report)
    assert summary["short_minus_full_nll"] == 1
    assert summary["net"] == 6 and summary["languages"]["chinese"]["net"] == 3
    assert summary["exact_given_hit"] == 0.4 and summary["region_hit"] == 28
    assert summary["first_token_nll"] == pytest.approx(np.log(128))
    assert not set(summary).intersection(("linked", "rows", "trials", "case_sha256"))
    report["causal"] -= 0.05
    with pytest.raises(ValueError):
        layout.summary(report)


@pytest.mark.parametrize(
    "change", ["protocol", "suffix", "trial", "mixed", "duplicate", "rank", "depth"]
)
def test_reject_unpaired_or_untrusted(synthetic, change):
    _, _, parts, _ = synthetic
    clean = layout.aggregate(parts)
    bad = deepcopy(parts)
    if change == "protocol":
        bad[0]["protocol"] = dev.VERSION
    if change == "suffix":
        bad[0]["rows"][0]["suffix"] = "a" * 64
    if change == "trial":
        bad[1]["trials"][0]["source"] = "b" * 64
    if change == "mixed":
        bad[1]["panel"] = dev.PANEL
    if change == "duplicate":
        bad[0]["trials"][1]["source"] = bad[0]["trials"][0]["source"]
    if change == "depth":
        bad[0]["trials"][0]["gap"] += 1
    if change == "rank":
        bad[0]["rank"], bad[1]["rank"] = 1, 0
    with pytest.raises(ValueError):
        layout.paired(clean, layout.aggregate(bad))
