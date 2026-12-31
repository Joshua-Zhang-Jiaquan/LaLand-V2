import numpy as np
import pytest
from cost_language import bracket, estimate, paired


def test_past_future_and_no_extrapolation():
    t = {9216: 5.0, 9344: 6.0, 9472: 9.0}
    assert bracket(t, 7.0) == (9344, 9472, 1 / 3)
    assert bracket(t, 5.0) == (9216, 9216, 0.0)
    assert bracket(t, 9.0) == (9472, 9472, 0.0)
    assert bracket(t, 9.001) is None and bracket(t, 4.0) is None
    for bad in ({9216: 1, 9472: 3}, {9216: 1, 9344: 1}, {9216: np.nan}):
        with pytest.raises(ValueError):
            bracket(bad, 2.0)


def test_interpolated_and_observed_can_differ():
    t = {9472: 3.0, 9600: 5.0, 9728: 9.0}
    base = np.repeat(np.arange(256, dtype=float)[:, None], 4, axis=1) + 3
    before = base + [1, 2, 2, 4]
    after = base - [0, 1, 0, 0]
    scores = {9472: base, 9600: before, 9728: after}
    r = estimate(t, 6.0, 9600, scores.__getitem__, base)
    assert r["positive_estimate"] and not r["positive_both_observed"]
    assert r["effects"]["interpolated"]["long"]["mean"] == 1.25
    assert r["effects"]["interpolated"]["context"]["mean"] == 0.5
    assert r["effects"]["interpolated"]["first_context"]["mean"] == 1.5
    assert r["effects"]["same"]["long"]["ci95"] == [2, 2]
    missing = estimate(t, 10.0, 9600, scores.__getitem__, base)
    assert not missing["bracketed"] and missing["reason"] == "pending"
    assert missing["effects"] == {"same": r["effects"]["same"]}
    for point, reason in ((1, "before_first"), (11, "stage_exhausted")):
        saved = estimate(
            {10752: 5.0, 10880: 10.0}, point, 10752, lambda n: before, base
        )
        assert saved["reason"] == reason and set(saved["effects"]) == {"same"}
    with pytest.raises(ValueError):
        paired([before, before, after], base, 1.1)


def test_use_later_clock_only_when_needed(tmp_path, monkeypatch):
    from cost_language import run

    evidence = tmp_path / "profiles" / "evidence"
    timing = tmp_path / "efficiency_v4"
    evidence.mkdir(parents=True)
    timing.mkdir()
    monkeypatch.setattr(run.original, "ROOT", evidence.parent)
    monkeypatch.setattr(run, "HERE", tmp_path / "cost_language")
    requested = []

    def stored(root, first, last):
        requested.append(last)
        table = {
            n: {
                g + i: {k: n + (140 if i == "2" else 0) for k in run.CLOCKS}
                for g in ("F", "H")
                for i in ("1", "2")
            }
            for n in range(first, last + 1, 128)
        }
        return table, {}

    monkeypatch.setattr(run, "stored", stored)
    run.coverage(tmp_path, 9600)
    assert requested == [9728]
    requested.clear()
    for n in (9856, 9984):
        (evidence / f"ordinary-{n}.json").touch()
        (timing / f"through-{n}.json").touch()
    run.coverage(tmp_path, 9600)
    assert requested == [9728, 9856]
    requested.clear()
    run.coverage(tmp_path, 10752)
    assert requested == [10880]
