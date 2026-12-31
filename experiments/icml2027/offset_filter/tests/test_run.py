"""Fail closed on shifted postings, broken panels and weak controls."""

from math import log
import numpy as np
import pytest

from offset_filter import run
from suffix_cache.engine import N, collect


def test_scan_prevents_using_present_or_older_incidental_successor():
    seq = np.arange(4096) % 8
    rows = collect(seq)
    base = np.full(N, log(9))
    real = run.checked_score(seq, base, rows)
    assert real["active"].sum() == N - 1
    for bad in [
        [(len(seq) - N, 0, 16), *rows[0][1:]],
        list(rows[0][1:]),
        [(rows[0][0][0], 3, 16), *rows[0][1:]],
    ]:
        with pytest.raises(ValueError, match="chronological"):
            run.checked_score(seq, base, [tuple(bad), *rows[1:]])


def test_inconsistent_flags_rejected(monkeypatch):
    seq = np.arange(4096)
    real = run.score

    def invalid(*args):
        result = real(*args)
        result["newest"][0] = 1.0
        return result

    monkeypatch.setattr(run, "score", invalid)
    with pytest.raises(ValueError, match="pooled"):
        run.checked_score(seq, np.full(N, 2.0), collect(seq))


def test_decomposition_and_no_missing_documents():
    toy = np.zeros((236, N))
    toy[:, ::32] = 32.0
    answers = run.slots(toy)
    assert np.all(answers["first"] == 32)
    assert np.all(answers["later"] == 0)
    assert np.all(answers["all"] == 1)
    with pytest.raises(ValueError, match="alignment"):
        run.slots(toy[:235])
    with pytest.raises(ValueError, match="incomplete"):
        run.summarize([])
    with pytest.raises(ValueError, match="unpaired"):
        run.compare({"F1": [toy], "F2": [toy]}, {})


def test_each_control_required_strictly():
    def table(key=None, lower=0.0):
        return {
            "vs_" + k + "_all": {"ci95": [lower if key == k else 0.01, 0.02]}
            for k in run.CONTROLS
        }

    assert run.decision(table())["advance"]
    for k in run.CONTROLS:
        result = run.decision(table(k))
        assert not result["advance"]
        assert result["positive_over_simple"] == (k not in run.PLAIN)
        assert result["positive_over_both_controls"] == (k not in run.MATCHED)
        with pytest.raises(ValueError, match="nonfinite"):
            run.decision(table(k, np.nan))
