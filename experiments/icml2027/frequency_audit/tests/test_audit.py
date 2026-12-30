"""Only synthetic inputs, including reductions with known discrepancies."""

import pytest
import numpy as np
import torch

from guarded_neural import mass, scoring as parent
from guarded_neural.tests.test_intervals import records
from guarded_neural.tests.test_scoring import example, suffix, autocast
from frequency_audit import scoring, analysis, worker


@pytest.mark.parametrize("low", [False, True])
@torch.inference_mode()
def test_both_implementations(low):
    m, r, x = example(True)
    seq = torch.tensor(np.stack([np.tile(x, 4), np.full(4096, 18)]), dtype=torch.long)
    with autocast(low):
        ready = suffix(m, r, seq)
        arms, _ = mass.adjusted(seq, 0, ready, r)
        gold = seq[:, -256:].reshape(2, 8, 32)
        a, b, _ = parent.score(ready, arms, gold)
        both, winners, errors = scoring.score(ready, arms, gold)
        assert torch.equal(a, both[:, 0]) and torch.equal(b, winners)
        for i in range(2):
            ref = dict(
                inactive_nll=4.0,
                native_nll=4.0 + float(a[i, :, :, 0].sum()),
                mixed_nll=4.0 + float(a[i, :, :, 1].sum()),
            )
            d = scoring.summarize(both[i], b[i], gold[i, :, :4], ref, errors[i])
            assert max(analysis.checked_precision(d)["wide_vs_dense"]) < 1e-11


def test_analytic_ceiling():
    dense = torch.full((2, 8, 4, 4), 10.0, dtype=torch.double)
    wide = dense.clone()
    native = dense.clone()
    native[:, :3, :2, 0] += 1e-4
    native[:, :3, :2, 1] -= 9e-5
    for x in scoring.comparison(native, wide, dense):
        assert x["failed_slots"] == [6, 6, 0, 0] and x["failed_blocks"] == 3
        assert x["excess"] == 0
    native[0, 0, 0, 3] += 1.01e-4
    with pytest.raises(ValueError, match="base normalization"):
        scoring.comparison(native, wide, dense)
    wide[0, 0, 1, 2] += 2e-9
    with pytest.raises(ValueError, match="FP64"):
        scoring.comparison(dense, wide, dense)


def synthetic():
    data = records()
    for row in data:
        for n in ("4096", "16384"):
            for doc in row[n]["results"]:
                doc.pop("max_dense_error")
                doc["wide_active"] = [v + 1e-4 for v in doc["active"]]
                doc["precision"] = dict(
                    native_vs_dense=[1e-4] * 4,
                    wide_vs_dense=[1e-14] * 4,
                    failed_blocks=1,
                    failed_slots=[1] * 4,
                    excess=0.0,
                )
    return data


def test_distinct_reductions():
    result = analysis.evaluate(synthetic())
    assert result["intervals_verified"] == 128
    assert result["primary_passed"] and result["consider_generation"]
    assert result["original_comparison_passed"] is False
    assert result["native"]["lengths"]["4096"]["max_dense_error"] == 1e-4
    assert result["wide_active"]["lengths"]["4096"]["max_dense_error"] == 1e-14
    with pytest.raises(ValueError, match="initial failure"):
        analysis.diagnostic(result["precision"])


def test_precision_conflict_cannot_qualify():
    rows = synthetic()
    for row in rows:
        for doc in row["16384"]["results"]:
            doc["wide_active"][2] = doc["active"][3] + 1e-4
            doc["precision"].update(
                native_vs_dense=[0.02] * 4, failed_blocks=8, failed_slots=[32] * 4
            )
    result = analysis.evaluate(rows)
    assert result["native"]["primary_passed"] and not result["wide_active"]["primary_passed"]
    assert not result["primary_passed"] and not result["consider_generation"]


@pytest.mark.parametrize(
    "name", ["excess", "failed_blocks", "failed_slots", "native_vs_dense", "wide_vs_dense", "sum"]
)
def test_reject_malformed(name):
    item = synthetic()[0]["4096"]["results"][0]
    if name == "sum":
        item["wide_active"][1] += 1.0
    else:
        item["precision"][name] = {
            "excess": 1e-7,
            "failed_blocks": 0,
            "failed_slots": [0] * 4,
            "native_vs_dense": [0.0001, 0.01, 0.001, 0.001],
            "wide_vs_dense": [0, 0, 0, 0.1],
        }[name]
    with pytest.raises(ValueError):
        analysis.checked_precision(item)


def test_frozen_bindings_private():
    from guarded_neural import worker as old

    assert worker.run.__code__ is old.run.__code__
    assert worker.cohort.__code__ is old.cohort.__code__
    assert (
        old.cohort.__globals__["scoring"] is parent
        and worker.cohort.__globals__["scoring"] is scoring
    )
    assert worker.run.__globals__["identity"] is worker.identity
    assert worker.main.__globals__["summarize"] is worker.summarize
