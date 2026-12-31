"""Independent coverage checks using generated IDs and temporary training packets."""

import json
from pathlib import Path
import tempfile

import torch

from architecture.archive import Pages
from bridge_probe import training as frozen
from bridge_probe.tests.test_training import packets
from contiguous_gate import coverage as previous
from cued_gate import VERSION, coverage
from cued_gate.lookup import lookup
from one_index.training import BASELINE

from cued_gate.tests.test_lookup import fixture


def test_independent_reconstruction_and_production_parity():
    x = fixture()
    cuts = torch.tensor([4, 254, 256, 262, 272, 282])
    info, dense = {}, {}
    native, final = coverage.decide(x, cuts, info)
    out, _ = lookup(x, torch.arange(0, 286, 2), 0, None, Pages((x,)), len(x), diagnostics=dense)
    assert torch.equal(final, out[:, cuts // 2, :2])
    assert torch.equal(native, dense["native_pair"][:, cuts // 2])
    for key, flag in info.items():
        assert torch.equal(flag, dense[key][:, cuts // 2])
        assert flag.dtype == (torch.long if key in ("local_pair", "native_pair") else torch.bool)
    for k, row in enumerate(x):
        for j, cut in enumerate(cuts.tolist()):
            prefix = row[:cut].numpy().ravel()
            mask = int(info["suffix_match"][k, j]) + 2 * int(info["long_match"][k, j])
            assert coverage._reference(prefix) == (
                tuple(native[k, j].tolist()),
                tuple(final[k, j].tolist()),
                tuple(info["local_pair"][k, j].tolist()),
                mask,
                info["redirected"][k, j].item(),
            )


def test_synthetic_geometry_reconciles_trigger_overlap_and_support():
    prior = previous.synthetic_geometry()
    current = coverage.synthetic_geometry()
    assert current["policy"] == VERSION != prior["policy"]
    assert current["split"] == "synthetic"
    for k in range(3):
        key = f"trailing_{k}"
        r, old = current["counts"][key], prior["counts"][key]
        assert r["long_match"] == r["kept_distant"] == r["conditional_all_required_top2"] == 16
        assert r["both_match"] == r["suffix_match"] == (0 if k else 16)
        assert r["long_only"] == r["long_only_recovered"] == (16 if k else 0)
        assert r["long_only_lost"] == r["redirected"] == r["suffix_only"] == 0
        assert old["conditional_all_required_top2"] + r["long_only_recovered"] == 16
    r = coverage._record("span", (40,), 4096, (8, 9), (8, 9), (40, 41), 2, False, True)
    assert r["long_only_lost"] == 1 and not r["long_only_recovered"]


def test_verified_synthetic_replay_and_public_aggregates(monkeypatch):
    with tempfile.TemporaryDirectory() as temp:
        root = packets(Path(temp), monkeypatch)
        baseline = frozen.replay(root)
        original = frozen._verified

        def verified(path, digest):
            if digest == BASELINE:
                assert path.name == "training-coverage.json"
                return json.dumps(baseline).encode()
            return original(path, digest)

        monkeypatch.setattr(frozen, "_verified", verified)
        result = coverage.run(root)
        assert result["split"] == "training" and result["policy"] == VERSION
        assert set(result["training_only"]) == {"screen", "early", "late"}
        for scope, n in (("first_query", 1), ("all_queries", 16)):
            r = result["pooled"][scope]["total"]
            assert r["queries"] == 12 * n
            assert r["reference_checked"] == 3 * n
            assert r["kept_distant"] == r["both_match"] == r["queries"]
            assert r["long_only"] == r["long_only_lost"] == r["long_only_recovered"] == 0
            assert all(type(v) is int for v in r.values())
        public = json.dumps(result, allow_nan=False)
        assert temp not in public
        for key in ("ids", "tokens", "annotations", "answers", "slot", "addresses"):
            assert f'"{key}"' not in public
