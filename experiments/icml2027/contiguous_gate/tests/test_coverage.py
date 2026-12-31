"""Coverage tests on generated prefixes and temporary, synthetic releases."""

import json
from pathlib import Path
import tempfile

import pytest
import torch

from architecture.archive import Pages
from bridge_probe import training as frozen
from bridge_probe.tests.test_training import generated, packets
from contiguous_gate import VERSION, coverage
from contiguous_gate.lookup import lookup


def test_sparse_prefixes_match_deployed_gate_and_numpy_reconstruction():
    g = torch.Generator().manual_seed(71)
    x = torch.randint(100, 248070, (3, 284, 16), generator=g, dtype=torch.int32)
    x[:, 255] = torch.arange(1, 17)
    x[0, 15, :8] = x[0, 255, :8]
    x[1, 15, 11:15] = x[1, 255, -4:]
    x[2, 15, 12:] = x[2, 255, -4:]
    x[2, 16, :2] = x[2, 255, :2]
    cuts = torch.tensor([4, 254, 256, 270, 272, 282])
    info, full = {}, {}
    native, final = coverage.decide(x, cuts, info)
    all_cuts = torch.arange(0, x.size(1), 2)
    ordered, _ = lookup(x, all_cuts, 0, None, Pages((x,)), len(x), diagnostics=full)
    assert torch.equal(ordered[:, cuts // 2, :2], final)
    assert torch.equal(full["native_pair"][:, cuts // 2], native)
    assert all(torch.equal(full[k][:, cuts // 2], v) for k, v in info.items())
    assert info["redirected"][:, 2].tolist() == [True, False, True]
    for i, row in enumerate(x):
        for j, cut in enumerate(cuts.tolist()):
            assert coverage._reference(row[:cut].numpy().ravel()) == (
                tuple(native[i, j].tolist()),
                tuple(final[i, j].tolist()),
                tuple(info["local_pair"][i, j].tolist()),
                info["remote_match"][i, j].item(),
                info["redirected"][i, j].item(),
            )
    y = x.clone()
    y[:, 256:] = y[:, 255:256].clone()
    left = coverage.decide(y, cuts[:3])
    torch.testing.assert_close(left, (native[:, :3], final[:, :3]))


def test_record_uses_task_requirements_and_disjoint_decisions():
    # The stale record is optional on updates. Moving the first candidate
    # from stale to current is a gain despite losing the stale record.
    local = (30, 254)
    r = coverage._record("update", (3, 30), 4096, (3, 254), local, local, False, True, True)
    assert r["conditional_only"] == r["redirected"] == r["changed_primary"] == 1
    assert r["lexical_stale_first"] == r["conditional_reply_first"] == 1
    assert r["conditional_complete_with_required_first"] == 1
    assert not r["conditional_all_evidence_top2"] and not r["changed_secondary"]
    r = coverage._record("math", (3, 4), 4096, (3, 4), local, local, False, True, False)
    assert r["lexical_only"] == r["changed_both"] == r["lexical_any_required_second"] == 1
    assert r["native_distant_pages"] == 2
    r = coverage._record("related", (3, 4), 4096, (4, 3), (4, 3), local, True, False, False)
    assert r["both_hit"] == r["conditional_anchor_second"] == r["kept_distant"] == 1
    assert r["kept_distant_pages"] == 2 and not r["changed"]
    r = coverage._record("span", (30,), 4096, local, local, local, False, False, False)
    assert r["local_only"] == r["both_hit"] == 1
    with pytest.raises(ValueError):
        coverage._record("span", (30,), 4096, local, local, local, True, False, False)


def test_sparse_input_checks_and_bad_reference(monkeypatch):
    x = torch.ones((1, 300, 16), dtype=torch.int32)
    for p in ([0], [2], [3], [4, 4], [8, 4], [302]):
        with pytest.raises(ValueError):
            coverage.decide(x, torch.tensor(p))
    x[0, 0, 0] = 248070
    with pytest.raises(ValueError):
        coverage.decide(x, torch.tensor([256]))
    tokens, row = generated("span", 71)
    monkeypatch.setattr(frozen, "_LINKED", 1)
    monkeypatch.setattr(coverage, "_reference", lambda _: ())
    with pytest.raises(ValueError):
        coverage.measure([row], tokens[None])


def test_only_verified_packets_and_no_row_disclosure(monkeypatch, capsys):
    with tempfile.TemporaryDirectory() as folder:
        root = packets(Path(folder), monkeypatch)
        # The reference baseline is synthetic, as are all rows and hash pins.
        expected = frozen.replay(root)
        original = frozen._verified

        def verify(path, digest):
            if digest == coverage.base.BASELINE:
                assert path.name == "training-coverage.json"
                return json.dumps(expected).encode()
            return original(path, digest)

        monkeypatch.setattr(frozen, "_verified", verify)
        result = coverage.run(root)
        assert result["policy"] == VERSION and result["split"] == "training"
        assert set(result["training_only"]) == {"screen", "early", "late"}
        for scope, n in (("first_query", 1), ("all_queries", 16)):
            tasks = result["pooled"][scope]
            total = tasks["total"]
            assert total["queries"] == 12 * n
            assert total["reference_checked"] == 3 * n
            assert total["kept_distant"] == total["queries"]
            assert not total["redirected"]
            for task in frozen._TASKS:
                r = tasks[task]
                assert r["queries"] == 3 * n
                assert r["lexical_all_required_top2"] == r["conditional_all_required_top2"]
                assert all(type(v) is int for v in r.values())
            for k, count in total.items():
                assert count == sum(tasks[t][k] for t in frozen._TASKS)
                assert count == sum(r[scope]["total"][k] for r in result["training_only"].values())
        text = json.dumps(result, allow_nan=False)
        assert folder not in text
        for field in ("annotations", "evidence", "answers", "slot", "ids", "tokens", "address"):
            assert f'"{field}"' not in text

        expected["training_only"]["screen"]["all_queries"]["span"]["queries"] += 1
        with pytest.raises(ValueError):
            coverage.run(root)
        (root / "screen/release.json").write_text("{}")
        monkeypatch.setattr("sys.argv", ["coverage", "--training-root", str(root)])
        with pytest.raises(SystemExit) as err:
            coverage.main()
        capture = capsys.readouterr()
        assert err.value.code == 2 and not capture.out and folder not in capture.err


def test_synthetic_dual_record_prompt_sensitivity_is_separate():
    result = coverage.synthetic_geometry()
    assert result["split"] == "synthetic"
    for k in range(3):
        r = result["counts"][f"trailing_{k}"]
        assert r["queries"] == r["reference_checked"] == r["lexical_all_required_top2"] == 16
        assert r["conditional_all_required_top2"] == r["kept_distant"] == (16 if k == 0 else 0)
        assert r["redirected"] == r["lexical_only"] == (0 if k == 0 else 16)
