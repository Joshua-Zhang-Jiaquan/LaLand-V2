"""Synthetic state-comparison training and panel tests. No scheduler calls."""

from copy import deepcopy
import numpy as np
import pytest

from cycle_four import layout as old, supplement
from cycle_four.tests.test_layout4 import Model, scores
from evaluation import development as dev
from evaluation.long_context import digest
from state_loop import layout, panel, recipe, train, worker


def test_development_coverage(tmp_path, monkeypatch):
    docs = np.random.default_rng(42).integers(128, size=(4, 64, 17408), dtype="<u4")
    docs[3, 0, -256:] = supplement.SHORT
    for j in range(4):
        first = 16128 + 252 * j
        docs[3, 1 + j, -256:] = docs[2, 22, first : first + 256]
    docs[3, 5, -1] = 128
    docs.flags.writeable = False
    monkeypatch.setattr(dev, "panel", lambda _: docs[:, :, :16896])
    monkeypatch.setattr(supplement, "load", lambda _: docs[:, :, 16896:17152])
    monkeypatch.setattr(panel, "load", lambda _: docs[:, :, 17152:])
    monkeypatch.setattr(dev, "score_suffix", scores)
    monkeypatch.setattr(dev, "byte_lengths", lambda _: np.ones(128, dtype=int))
    assert layout.exclusions(tmp_path)["qa"] == dict(
        short=1, special=1, duplicate=4, balance=0, scored=58
    )
    model = Model().eval()
    parts = [layout.evaluate(model, tmp_path, r, 8, 16384) for r in range(8)]
    result = layout.aggregate(parts[::-1])
    assert layout.cases(result) == layout.commitment(tmp_path)
    assert layout.summary(result)["documents"] == 232 and len(result["trials"]) == 40
    assert result["causal"] == 1 and result["panel"] != old.PANEL
    assert all(
        row["suffix"] in {dev._digest(doc[-256:]) for group in docs for doc in group}
        for row in result["rows"]
    )
    gaps = {r["gap"] for r in result["trials"]}
    assert len(gaps) == 20
    assert gaps.isdisjoint(16384 - 52 - old._position(40000 + i) for i in range(20))
    depths = [(16384 - 52 - g) * 10 // 16384 for g in gaps]
    assert all(depths.count(d) == 2 for d in range(10))
    with pytest.raises(ValueError):
        old.aggregate(parts)
    broken = deepcopy(parts)
    broken[0]["trials"][0]["gap"] += 128
    with pytest.raises(ValueError):
        layout.aggregate(broken)
    with pytest.raises(ValueError):
        layout.evaluate(model, tmp_path, 0, 8, 65536)
    partial = layout.aggregate([layout.evaluate(model, tmp_path, 0, 1, 16384, False)])
    assert layout.cases(partial) == layout.commitment(tmp_path, False)
    assert layout.summary(partial)["probes"] == 0


@pytest.mark.parametrize("arm", recipe.ROSTER)
def test_horizon_and_supervision(arm, tmp_path):
    with pytest.raises(ValueError):
        recipe.design(arm, 120, 43)
    for stop in recipe.schedule.STOPS:
        cfg = recipe.design(arm, stop)
        spec = recipe.spec_for(cfg, 90)
        assert worker.module(spec) == "state_loop.train"
        assert spec["phase"] == recipe.schedule.phase(stop)
        with pytest.raises(ValueError):
            worker.module(dict(spec, teacher="other"))
    cfg = recipe.design(arm, 120)
    rec = recipe.Recipe(**cfg)
    review = dict(
        source=recipe.identity("research"),
        version=recipe.VERSION,
        panel=layout.PANEL,
        seed=42,
        minimum_hours=500,
        target_positions=10**10,
        recipes={rec.id: digest(cfg)},
        attempts={rec.id: "001"},
        cases=layout.CASES,
        suffixes=layout.SUFFIXES,
        teacher=rec.teacher_sha256,
    )
    train.preflight(rec, tmp_path, review)
    for k in (
        "teacher",
        "panel",
        "seed",
        "minimum_hours",
        "target_positions",
        "source",
        "cases",
        "suffixes",
    ):
        with pytest.raises(ValueError):
            train.preflight(rec, tmp_path, dict(review, **{k: None}))
    with pytest.raises(ValueError):
        train.checked_run(rec, tmp_path, tmp_path / "results" / rec.id, None, None)
    assert train.runner().__wrapped__.__globals__["score"] is train.score
    assert train.references.__globals__["layout"] is layout
    assert train.score.__globals__["fresh"] is train.fresh
    assert train.train.run.__globals__["score"] is train.train.score
