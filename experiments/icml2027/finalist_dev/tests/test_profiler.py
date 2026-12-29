import hashlib
import numpy as np
import pytest
import torch
from evaluation.long_context import digest
from finalist_dev import profiler as p
from .fakes import manifest, serving_record


def test_public_policy_and_private_tensor_commitments(monkeypatch):
    assert digest(p.policy()) == "e29d3d506a35e906c5dc3d3e6ce544ecc839b36af477c6295d4dbba22f09aa15"
    arr = np.zeros((4, 64, 16896), dtype="<u4")
    for d in range(4):
        for j in range(2):
            arr[d, j] = d * 2 + j
    with pytest.raises(ValueError, match="panel"):
        p.workload(arr)
    monkeypatch.setattr(p, "PANEL", hashlib.sha256(arr).hexdigest())
    locked = p.workload(arr)
    assert p.validate(locked) == digest(locked)
    groups = p._batches(arr)
    assert [len(b) for b in groups] == [1, 1, 1, 1, 8]
    assert [int(b[0, 0]) for b in groups[:4]] == [0, 2, 4, 6]
    assert groups[4][:, 0].tolist() == list(range(8))

    class Fake:
        training = False
        bos = torch.zeros(1)

    with pytest.raises(ValueError, match="H100"):
        p.measure(Fake(), arr, checkpoint=digest("fake"), expected_workload=digest(locked))
    arr[0, 0, 0] += 1
    with pytest.raises(ValueError, match="panel"):
        p.workload(arr)


@pytest.mark.parametrize(
    "field", ["warmups", "repeats", "hardware", "samples", "summary", "workload", "checkpoint"]
)
def test_integrity_of_cost(field):
    m = manifest()
    sha = digest("checkpoint")
    r = serving_record(sha, m)
    cell = r["cells"][0]
    if field == "samples":
        cell["samples"][0]["request_seconds"] += 0.5
    elif field == "hardware":
        cell["hardware"]["precision"] = "fp32"
    elif field == "summary":
        cell["summary"]["gpu_seconds_per_token"] = 0.00001
    else:
        cell[field] = None
    with pytest.raises(ValueError):
        p.score(r, checkpoint=sha, manifest=m)
