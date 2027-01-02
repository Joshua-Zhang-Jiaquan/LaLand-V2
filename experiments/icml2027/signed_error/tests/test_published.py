"""Verify the published aggregate chain without loading any histories."""
from hashlib import sha256
import json
from pathlib import Path

from signed_error import report, state

HERE = Path(__file__).resolve().parents[1]


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def test_frozen_partition():
    fit = json.loads((HERE / "registration.json").read_bytes())
    val = json.loads((HERE / "training-validation.json").read_bytes())
    dev = json.loads((HERE / "result.json").read_bytes())
    assert fit["header"]["arms"] == list("DLWYPM")
    assert fit["header"]["features"] == 56 and fit["header"]["penalty"] == .0001
    for arm in "DLWYPM":
        head = fit["modes"][arm]
        assert head["arm"] == arm and head["rank"] == 56 and head["status"] == 0
        for repeat in ("computed", "checked"):
            record = head["timings"][repeat]
            assert record["nats"] == head["train_nll"] and record["gradient"] == head["gradient"]
            assert record["calls"] == head["calls"] and record["iterations"] == head["step"]
    assert val["binding"]["registration"] == dev["binding"]["registration"] == _sha(HERE / "registration.json")
    assert val["binding"]["interval"] == [192, 240]
    assert dev["binding"]["training_validation"] == _sha(HERE / "training-validation.json")
    assert (dev["binding"]["step"], dev["binding"]["seed"]) == (11778, 42)
    for artifact, docs in ((val, 48), (dev, 64)):
        w = artifact["work"]
        assert w["checks"] == docs + 6 and w["breadth"] <= 79
        assert w["postings"] <= docs * 256 * 64
        assert w["eligible_entries"] <= w["entries"] <= docs * 256 * 79
        assert w["unchanged"] + w["eligible_rows"] == docs * 256
        assert w["storage"] == {k: state.storage(k) for k in "LWYPM"}
        assert w["oracle"] <= 1e-10
        assert max(w[k] for k in ("prefix", "zero", "normalization", "loss_error")) <= 1e-12


def test_paired_record():
    d = json.loads((HERE / "result.json").read_bytes())
    prior = HERE.parent / "prefix_ridge" / "result.json"
    assert d["binding"]["previous"] == _sha(prior)
    original = json.loads(prior.read_bytes())
    assert d["panel"] == d["panel_digest"] == original["panel_digest"]
    assert d["linked_targets"] == original["linked_targets"]
    baseline = original["comparison"]["readers"]["E"]
    c = d["comparison"]
    assert report.render(c).encode() == (HERE / "TABLES.md").read_bytes()
    assert c["losses"][0]["correct"] == baseline["hits"]
    assert abs(c["losses"][0]["mean"] - baseline["nll"]) <= 1e-12
    assert c["checks"] == dict(practical=False, signed=True, pairing=False,
                               advance=False, below_target=True)
    assert _sha(HERE / "result.json") == "0915df1abbd847bd5add71ed389e5b6c3ce23e02a3370e5c6e246d189b9aaaa6"
