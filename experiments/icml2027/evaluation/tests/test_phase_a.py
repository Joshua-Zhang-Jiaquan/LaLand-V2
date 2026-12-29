import copy
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import model
from data import save
from evaluation import diagnose
from evaluation.interventions import (
    CONDITIONS,
    MODES,
    decode,
    page_sets,
    prepared,
    read_bank,
    trial,
)
from evaluation.statistics_dev import summarize


def network(adjusted=True):
    torch.manual_seed(1217)
    return model.LaLaLanD(model.tiny(adjusted)).eval()


@pytest.mark.parametrize("adjusted", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
@torch.inference_mode()
def test_learned_parity_and_recomputed_background(adjusted, bf16):
    m = network(adjusted)
    context = torch.randint(96, (1, 512))
    target = torch.randint(96, (4,))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        state = m.commit(context)
        rot, plan, original, chosen, shortlist, regions = prepared(m, state)
        assert chosen == shortlist[:2]
        groups = page_sets(chosen, 32, 1, 114)
        assert groups["oracle"][2] == groups["wrong"][2]
        assert 1 not in groups["wrong"]
        for mode, ids in groups.items():
            bank = read_bank(state, ids, mode)
            if mode == "learned":
                torch.testing.assert_close(bank, original)
            missing = [] if mode == "sparse_only" else [j for j in range(32) if j not in ids]
            expected = model.state_of(state[4][:, missing], state[5][:, missing]).sum(
                1, keepdim=True
            )
            torch.testing.assert_close(bank[0], expected, atol=2e-4, rtol=1e-5)
            assert bank[3].sum() == 16 * len(ids)
            assert bank[4].item() == 16 * len(missing)
            if mode == "shuffle":
                torch.testing.assert_close(bank[2][:, :, :, :16], original[2][:, :, :, :16])
                assert not torch.equal(bank[2], original[2])
        r = decode(m, rot, plan, original, 31337, target)
        logits, y, ids, _ = m.predict(state, seed=31337)
        assert chosen == ids[0].tolist()
        assert r["predicted"] == y[0, :4].tolist()
        assert r["first_nll"] == pytest.approx(
            F.cross_entropy(logits, target[:1]).item(), rel=0.001
        )
        assert (
            decode(m, rot, plan, original, 31337, (target + 1) % 96)["predicted"] == r["predicted"]
        )


def test_page_safety():
    for args in [([0, 0], 32, 12), ([1, 31], 32, 12), ([0, 1], 32, 29), ([0, 1], 32, -1)]:
        with pytest.raises(ValueError):
            page_sets(*args, seed=42)


def test_repeated_development_and_integrity():
    m = network()
    doc = np.random.default_rng(42).integers(0, 96, 1024, dtype=np.uint32)
    rows = [trial(m, doc, d, 0, i, n=1024) for d in ("english", "chinese") for i in range(2)]
    summary = summarize(rows, repeats=2, per_domain=1, draws=100)
    assert summary["documents"] == 2 and summary["trials"] == 4
    assert summary["overall"]["intact"]["hit_denominator"] in range(5)
    assert set(rows[0]["cases"]) == set(CONDITIONS)
    assert set(rows[0]["cases"]["removed"]["results"]) == set(MODES)
    assert rows[0]["binding_seed"] == 4200 and rows[0]["reveal_seed"] == 9000
    assert (
        rows[0]["cases"]["intact"]["prompt_sha256"] != rows[1]["cases"]["intact"]["prompt_sha256"]
    )
    paired = summary["paired"]["wrong_minus_oracle_nll"]
    assert paired["ci95"] == pytest.approx([paired["estimate"]] * 2)
    with pytest.raises(ValueError):
        summarize(rows[:-1] + [rows[0]], 2, 1)
    bad = copy.deepcopy(rows)
    del bad[1]["cases"]["removed"]["results"]["shuffle"]
    with pytest.raises(ValueError):
        summarize(bad, 2, 1)


def test_receipt_and_module_guards(tmp_path, monkeypatch):
    assert len(diagnose.evaluator_identity()) == 64
    monkeypatch.setitem(diagnose.PILOT_MODULES, "model", "invalid")
    with pytest.raises(ValueError, match="module"):
        diagnose.evaluator_identity()
    p = tmp_path / "sample.pt"
    p.touch()
    meta = dict(
        sha256="wrong",
        arm="B",
        step=128,
        seed=42,
        world=8,
        config=asdict(model.pilot(True)),
        tokens=67108864,
        source=diagnose.SOURCES[0],
    )
    save(p.with_suffix(".json"), meta)
    with pytest.raises(ValueError, match="wrong screen payload"):
        diagnose.receipt(p, tmp_path)
    save(p.with_suffix(".json"), dict(meta, source="wrong"))
    with pytest.raises(ValueError, match="revision"):
        diagnose.receipt(p, tmp_path)
