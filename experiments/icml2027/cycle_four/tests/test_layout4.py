"""Synthetic-only simulation of the 16K gate and all later stage transitions."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cycle_four import conflict, layout, long_eval, supplement
from cycle_three import layout as previous
from data import read, save
from evaluation import development as dev
from evaluation.tests.test_development import shard
from training import train


class Model(torch.nn.Module):
    cfg = SimpleNamespace(decoder="ar", text_vocab=128, retrieval="lexical")
    bos = torch.zeros(1)

    def commit(self, tokens):
        assert not self.training and tokens.shape == (1, 16352)
        assert (tokens >= 0).all() and (tokens < self.cfg.text_vocab).all()

    def predict(self, state, seed, diagnostics):
        page = torch.tensor([[0, 1]])
        diagnostics.update(regions=page[:, None], candidates=page[:, None], shortlist=page[:, None])
        return (
            torch.zeros(1, self.cfg.text_vocab),
            torch.zeros(1, 32, dtype=torch.long),
            page,
            self.bos,
        )


def scores(model, seq, *, head_off):
    assert not model.training and not head_off and seq.size(0) in (1, 2)
    assert seq.size(1) in (4096, 16384)
    return [
        dict(
            nll=float(seq.size(1) == 4096) + 1,
            first=3.0,
            accuracy=0.1,
            first_accuracy=0.2,
            background=0.4,
        )
        for _ in seq
    ]


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    docs = np.random.default_rng(81).integers(128, size=(4, 64, 17152), dtype="<u4")
    for d, j in enumerate((1, 2, 1, 1)):
        docs[d, :j, -256:] = supplement.SHORT
    docs[3, 1, -1] = 128
    for i in range(3):
        start = 16128 + 245 * i
        docs[3, 2 + i, -256:] = docs[1, 55, start : start + 256]
    docs.flags.writeable = False
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dev, "panel", lambda _: docs[:, :, :16896])
        mp.setattr(dev, "byte_lengths", lambda _: np.ones(128, dtype=int))
        mp.setattr(supplement, "load", lambda _: docs[:, :, -256:])
        mp.setattr(dev, "score_suffix", scores)
        model = Model().eval()
        parts = [layout.evaluate(model, root, r, 8, 16384) for r in range(8)]
        yield root, docs, parts


def test_fresh_suffixes_and_probes(panel):
    root, docs, parts = panel
    assert layout.exclusions(root)["qa"] == dict(
        short=1, special=1, duplicate=3, balance=0, scored=59
    )
    old = {dev._digest(x[i : i + 256]) for d in docs for x in d for i in range(16128, 16641)}
    natural = {dev._digest(x[768:]) for d in docs for x in d}
    result = layout.aggregate(parts[::-1])
    assert layout.cases(result) == layout.commitment(root)
    assert layout.summary(result)["documents"] == 236
    assert len(result["trials"]) == 40
    assert all(row["source"] in natural and row["suffix"] not in old for row in result["rows"])
    assert result["causal"] == 1
    assert sorted(len(p["rows"]) for p in parts) == [24, 24, 28, 32, 32, 32, 32, 32]
    gaps = {r["gap"] for r in result["trials"]}
    assert len(gaps) == 20
    bins = [(16384 - 52 - g) * 10 // 16384 for g in gaps]
    assert all(bins.count(i) == 2 for i in range(10))
    assert not gaps.intersection({16384 - 52 - previous._position(i) for i in range(30000, 30020)})
    with pytest.raises(ValueError):
        previous.aggregate(parts)
    changed = deepcopy(parts)
    changed[0]["trials"][0]["gap"] += 128
    with pytest.raises(ValueError):
        layout.aggregate(changed)
    changed = deepcopy(result)
    changed["rows"][1]["source"] = "f" * 64
    with pytest.raises(ValueError):
        layout.paired(changed, result)
    with pytest.raises(ValueError):
        layout.evaluate(Model().eval(), root, 0, 8, 65536)


def test_diagnostic_separate(panel):
    root, _, parts = panel
    model = Model().eval()
    shards = [conflict.evaluate(model, root, r, 8) for r in range(8)]
    assert {x["source"] for p in parts for x in p["trials"]}.isdisjoint(
        {x["source"] for p in shards for x in p["trials"]}
    )
    report = conflict.aggregate(shards, expected=conflict.commitment(root))
    assert all(v["trials"] == 20 for v in report["languages"].values())
    with pytest.raises(ValueError):
        conflict.aggregate(shards, expected=layout.cases(layout.aggregate(parts)))
    docs = layout._documents(root)
    for j in range(20):
        ticket = conflict._ordinal(0, j)
        x, y, _ = conflict._probe(docs[0, 20 + j], 16384, ticket, 4200 + ticket)
        primary, update, other = conflict._positions(ticket)
        assert primary < min(update, other) < max(update, other) < 16384 - 2048
        assert np.array_equal(x[0, primary + 8 : primary + 12], y[0])
        assert np.array_equal(x[2, update + 8 : update + 12], y[2])
        assert np.array_equal(x[3, other + 8 : other + 12], y[3])
        assert np.array_equal(x[0, -8:], x[2, update : update + 8])
        assert np.array_equal(x[3, -8:], x[3, other : other + 8])
        assert np.array_equal(x[1, :-8], docs[0, 20 + j, :-40])


def test_language_monitor_only(panel):
    root, _, _ = panel
    model = Model().eval()
    parts = [layout.evaluate(model, root, r, 8, 16384, False) for r in range(8)]
    result = layout.aggregate(parts)
    assert layout.cases(result) == layout.commitment(root, False)
    assert layout.summary(result)["probes"] == 0
    with pytest.raises(ValueError):
        layout.gate(result, result)


@pytest.fixture()
def timeline(panel, tmp_path, monkeypatch):
    root, _, parts = panel
    valid = deepcopy(parts)
    for part in valid:
        for row in part["trials"]:
            row.update(region_hit=1, exact=int(row["id"] < 4), removed=0)
    fresh = layout.aggregate(valid)
    calls = []

    def native(m, p, recipe, width, retrieve):
        calls.append(width)
        r = dev.aggregate([shard("ar", span=width, retrieve=retrieve)])
        return dict(r, world=8)

    monkeypatch.setattr(train, "evaluate_dev", native)
    monkeypatch.setattr(train, "consensus", lambda result: result)
    monkeypatch.setattr(train.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(long_eval, "fresh", lambda *args: deepcopy(fresh))

    def run(step):
        stage, n, _ = train.STEPS[step - 1]
        report, passed = long_eval.score(
            None, root, tmp_path, SimpleNamespace(model="research"), step, stage, n, False
        )
        save(tmp_path / f"dev-{step}.json", report)
        return passed

    assert run(128)
    return run, tmp_path, calls


def test_all_curriculum_gates(timeline):
    run, out, calls = timeline
    assert all(run(step) for step in train.ENDS)
    assert calls == [16384, 65536, 131072, 131072, 262144, 131072, 524288]
    assert read(out / "dev-8834.json")["panel"] == layout.PANEL
    assert read(out / long_eval.ANCHOR)["panel"] == dev.PANEL
    assert read(out / "gate-131072-10882.json")["span"] == 131072
    assert read(out / "gate-131072-11650.json")["span"] == 131072


def test_anchor_integrity(timeline):
    run, out, _ = timeline
    assert run(8834)
    anchor = read(out / long_eval.ANCHOR)
    save(out / long_eval.ANCHOR, dict(anchor, causal=3))
    with pytest.raises(ValueError, match="reference"):
        run(10882)


def test_failed_extra_gate(timeline, monkeypatch):
    run, out, _ = timeline
    assert run(8834)
    standard = train.evaluate_dev

    def regress(m, p, recipe, width, retrieve):
        if width == 131072:
            return dict(dev.aggregate([shard("ar", span=width, shift=0.2)]), world=8)
        return standard(m, p, recipe, width, retrieve)

    monkeypatch.setattr(train, "evaluate_dev", regress)
    assert not run(10882)
    assert read(out / "dev-10882.json")["promotion"] is False
