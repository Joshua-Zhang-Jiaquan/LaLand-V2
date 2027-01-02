"""Check the two frozen partitions and the head-to-head development summary."""
from hashlib import sha256
import json
from pathlib import Path

from prompt_codes import report
from prompt_codes.encode import storage

HERE = Path(__file__).resolve().parents[1]


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def test_inferred_keys():
    fit = json.loads((HERE / "registration.json").read_bytes())
    val = json.loads((HERE / "training-validation.json").read_bytes())
    dev = json.loads((HERE / "result.json").read_bytes())
    cfg = dev["registration"]
    assert val["binding"]["registration"] == cfg["registration"] == _sha(HERE / "registration.json")
    assert cfg["validation"] == _sha(HERE / "training-validation.json")
    assert cfg["fit"] == fit["source"]["frozen"]
    assert (cfg["step"], cfg["seed"], cfg["history"], cfg["neural"]) == (11778, 42, 16384, 4096)
    assert fit["fit"]["bytes"] == dev["work"]["shared_bytes"] == storage()
    assert fit["fit"]["passes"] == 4
    assert fit["fit"]["covered"] + fit["fit"]["unmapped"] == 192 * 16128
    assert val["binding"]["partitions"] == [192, 240]
    assert val["binding"]["measure_bits"] == 48 * 3840 * 64
    for k in ("P1", "PS"):
        assert val["ratio"][k] == val["matches"][k] / val["binding"]["measure_bits"]
    assert dev["bits"]["total"] == 64 * 3840 * 64
    for k in ("P1", "PS", "B"):
        assert dev["bits"]["agreement"][k] == dev["bits"]["matches"][k] / dev["bits"]["total"]
    assert dev["work"]["prompt_codes"] == 64 * 3840 and dev["work"]["active_codes"] == 16384
    assert dev["probes"]["edits"] == 70 and dev["probes"]["maximum"] <= 1e-11
    assert dev["work"]["changed_positions"] <= dev["work"]["revised"] <= 16384


def test_paired_scores():
    prior = HERE.parent / "stream_keys" / "result.json"
    old = json.loads(prior.read_bytes())
    new = json.loads((HERE / "result.json").read_bytes())
    assert new["registration"]["previous"] == _sha(prior)
    assert new["registration"]["controls"] == old["proof"]
    for k in ("linked_targets", "panel_digest"):
        assert new[k] == old[k]
    cmp = new["comparison"]
    earlier = {r["path"]: r for r in old["comparison"]["losses"]}
    current = {r["path"]: r for r in cmp["losses"]}
    for name in ("GL", "GS", "GR"):
        assert current[name] == earlier[name]
    assert report.render(cmp).encode() == (HERE / "TABLES.md").read_bytes()
    assert cmp["checks"] == dict(lexical=False, retention=False, hits=False,
                                  primary=False, history=True, alignment=True, refinement=False)
    assert _sha(HERE / "result.json") == "acf6b7fdf2394f54d7863af952f0d62fb9cce2fa556cc7fe3675e31186c423da"
