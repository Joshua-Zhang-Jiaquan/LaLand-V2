import json
from copy import deepcopy

import pytest
import torch
from compare2000 import match
from gradient import compare


def test_replay_gradient_check():
    summary = dict(lr_L=0.1, lr_H=0.01, active_targets=7, ce=3.7, grad={"L": 1})
    original = summary, {"a": torch.ones(2)}, "same"
    shifted = summary, {"a": torch.ones(2) * 1.001}, "same"
    assert compare(original, shifted)["relative_gradient_error"] == pytest.approx(0.001, abs=1e-6)
    with pytest.raises(ValueError, match="gradient error"):
        compare(original, (summary, {"a": torch.zeros(2)}, "same"))
    with pytest.raises(ValueError, match="batch"):
        compare(original, (summary, original[1], "different"))


def test_train_interval(tmp_path):
    common = dict(
        source="src",
        foundation="base",
        data="data",
        seed=42,
        layout="same",
        branch=954,
        origin=0,
        horizon=3815,
        precision="bf16-fp32-scan",
        world=8,
        tokenizer="tok",
        save_every=250,
        config=dict(min_power=7),
    )
    rows = [
        dict(
            step=i,
            positions=524288,
            sources={"en_cc": 524288},
            lr_L=0.001,
            active_targets=500000,
            total=i * 524288,
            padding=0,
            seconds=3,
            wall_seconds=4,
            ce=4.0,
            peak_board_estimate=71 * 2**30,
            restored=1250 if i == 1251 else None,
        )
        for i in range(1251, 2001)
    ]

    def write(path, items):
        (path / "train.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))

    for variant in ("low", "iterative"):
        folder = tmp_path / variant
        folder.mkdir()
        (folder / "run.json").write_text(
            json.dumps(dict(common, variant=variant, history=variant == "iterative"))
        )
        write(folder, rows)
    hl, low = tmp_path / "iterative", tmp_path / "low"
    assert match(hl, low)["hl"]["positions"] == 393216000
    for key in ("active_targets", "sources", "step", "restored", "lr_L", "padding"):
        altered = deepcopy(rows)
        altered[2][key] = -1
        write(low, altered)
        with pytest.raises(ValueError):
            match(hl, low)
