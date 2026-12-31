from pathlib import Path
from copy import deepcopy
import torch
import pytest

from donor_65.members import read, sha
from stream_c4 import optimizer_material as m, optimizer_restore as r, MODES

HERE = Path(m.__file__).parent
RESTORE = "c3f378901e510ab513517e2b4e9083f1719810e5405ec85abbd4338ebfc8edda"


def test_signatures_cover_full_production_shapes():
    stamp = read(HERE / "optimizer_material.json", r.STAMP)
    assert stamp["implementation"] == sha(Path(m.__file__))
    assert stamp["plan"] == m.PIN
    assert stamp["checkpoint_bytes"] == 2407285905
    assert stamp["training_token_bytes"] == 1073741824
    one = m.signature("native")
    for name in MODES:
        assert m.signature(name) == one
    cfg, weights, groups, total, trainable = one
    inv = stamp["tensor_inventory"]
    assert (
        (total, trainable)
        == (inv["parameters"], inv["trainable"])
        == (200693283, 200526883)
    )
    assert len(weights) == 240
    assert list(map(len, groups)) == [68, 169]
    assert cfg["ce_chunk"] == 256 and not cfg["hierarchy"] and cfg["rounds"] == 2
    check = read(HERE / "optimizer_restore.json", RESTORE)
    assert check["inputs"] == r.STAMP and check["checkpoint"] == stamp["payload"]
    assert (
        check["starting_state"]["parameter_tensors"] == 237
        and check["steps_after_restore"] == 0
    )
    assert list(MODES) == check["modes"]


def test_wrong_training_or_archive_pin(monkeypatch):
    plan = m.registered()
    monkeypatch.setattr(m.train, "archive_digest", lambda: plan["training_release"])
    monkeypatch.setattr(m.campaign, "identity", lambda model: plan["training_source"])
    m.source(plan)
    bad = deepcopy(plan)
    bad["schedule"]["timed"]["linked_labels"] += 1
    with pytest.raises(ValueError, match="different replay"):
        m.source(bad)
    monkeypatch.setattr(m.campaign, "identity", lambda model: "f" * 64)
    with pytest.raises(ValueError, match="immutable"):
        m.source(plan)
    monkeypatch.setattr(m.train, "archive_digest", lambda: None)
    with pytest.raises(ValueError, match="immutable"):
        m.source(plan)


def fake_header(monkeypatch):
    recipe = m.campaign.Recipe(**m.campaign.design("F2", 10882))
    meta = dict(step=8954, recipe=recipe.fixed(), config={})
    d = {"x": torch.zeros(3), "y": torch.zeros(2, 3)}
    tiny = (
        {},
        {k: (list(v.shape), str(v.dtype)) for k, v in d.items()},
        [["x"], ["y"]],
        200693283,
        200526883,
    )
    monkeypatch.setattr(m, "signature", lambda mode: tiny)
    groups = [
        dict(
            params=[i],
            weight_decay=0.1 * i,
            lr=recipe.lr(8954, m.replay.TOKENS[8954]),
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=True,
            maximize=False,
            amsgrad=False,
            differentiable=False,
        )
        for i in (0, 1)
    ]
    state = {
        i: dict(step=torch.tensor(8954.0), exp_avg=v.clone(), exp_avg_sq=v.clone())
        for i, v in enumerate(d.values())
    }
    saved = dict(
        model=d, meta=meta.copy(), optimizer=dict(state=state, param_groups=groups)
    )
    return saved, meta, recipe


def test_no_partial_coverage(monkeypatch):
    saved, meta, recipe = fake_header(monkeypatch)
    assert m.inspect_layout(saved, meta, recipe)["slot"] == 8954
    for f in (
        lambda b: b["model"].pop("y"),
        lambda b: b["optimizer"]["state"].pop(1),
        lambda b: b["optimizer"]["param_groups"][0].update(fused=False),
        lambda b: b["optimizer"]["state"][1]["step"].add_(1),
        lambda b: b["optimizer"]["state"][0].update(exp_avg=torch.zeros(1)),
        lambda b: b["meta"].update(step=8955),
    ):
        bad = deepcopy(saved)
        f(bad)
        with pytest.raises(ValueError):
            m.inspect_layout(bad, meta, recipe)
