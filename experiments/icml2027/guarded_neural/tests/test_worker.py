"""Compare the optimized four-slot path with a full synthetic native and mixed pass."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from guarded_neural import worker
from shared_reader import language
from shared_reader.tests.test_shared import autocast, example


@torch.inference_mode()
def test_recreates_full_records():
    model, reader, x = example()
    docs = np.stack([np.tile(x, 16), np.tile(x[::-1], 16)])
    with autocast(True):
        ref = language(model, reader, docs, 4096, route="protected")
        summary = worker.cohort(model, reader, docs, 4096, 0, ref)
        assert len(summary["results"]) == 2
        for item, native in zip(summary["results"], ref, strict=True):
            assert item["active"][0] + item["inactive"] == pytest.approx(
                native["native_nll"], abs=1e-7
            )
            assert item["active"][1] + item["inactive"] == pytest.approx(
                native["mixed_nll"], abs=1e-7
            )
        corrupt = deepcopy(ref)
        corrupt[1]["pairs"][0][0] = -1
        with pytest.raises(ValueError, match="bank"):
            worker.cohort(model, reader, docs, 4096, 0, corrupt)
        corrupt = deepcopy(ref)
        corrupt[0]["gold_mass"] += 1e-9
        with pytest.raises(ValueError, match="protected support"):
            worker.cohort(model, reader, docs, 4096, 0, corrupt)
        corrupt = deepcopy(ref)
        corrupt[0]["fingerprint"] = "0" * 64
        with pytest.raises(ValueError, match="bank"):
            worker.cohort(model, reader, docs, 4096, 0, corrupt)


def test_reject_reordered_or_changed():
    prior = {
        n: [dict(inactive_nll=15.0, native_nll=17.0, mixed_nll=18.0) for _ in range(2)]
        for n in ("4096", "16384")
    }
    row = {
        n: dict(results=[dict(inactive=15.0, active=[2.0, 3.0, 1.0, 1.0]) for _ in range(2)])
        for n in prior
    }
    row.update(unit=0, key=dict(domain=0))
    worker.aligned(row, 0, row["key"], prior)
    with pytest.raises(ValueError):
        worker.aligned(row, 1, row["key"], prior)
    prior["16384"][1]["mixed_nll"] += 1e-5
    with pytest.raises(ValueError):
        worker.aligned(row, 0, row["key"], prior)
