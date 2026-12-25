import json

import pytest
from summarize import summarize


def fixture(root):
    for mode in ("bf16", "fp8"):
        path = root / mode
        path.mkdir()
        (path / "arm.json").write_text(json.dumps(dict(mode=mode, steps=24, warmup=4, start=1250)))
        (path / "dev.json").write_text(
            json.dumps(dict.fromkeys(("english", "chinese", "math", "qa"), 4.0))
        )
        rows = []
        for i in range(24):
            rows.append(
                dict(
                    step=1251 + i,
                    positions=524288,
                    sources={"x": 524288},
                    seconds=99 if i < 4 else (2 if mode == "bf16" else 1),
                    ce=4,
                    active_targets=524000,
                    lr_L=0.1,
                    lr_H=0.2,
                    grad={"H": 0.02},
                    allocated_GiB=60,
                    reserved_GiB=65,
                    board_GiB=67,
                    kernels=dict(forward=8, backward=16) if mode == "fp8" else {},
                )
            )
        (path / "updates.jsonl").write_text("\n".join(map(json.dumps, rows)))
    return rows


def test_timing(tmp_path):
    fixture(tmp_path)
    report = summarize(tmp_path)
    assert report["throughput_ratio"] == 2 and report["dev_ce_delta"] == 0
    assert report["positions_per_arm"] == 12582912


@pytest.mark.parametrize(
    "key,value",
    [
        ("lr_L", 0.05),
        ("active_targets", 1),
        ("kernels", {}),
        ("board_GiB", 74),
        ("step", 1251),
        ("ce", float("nan")),
    ],
)
def test_reject_bad_pair(tmp_path, key, value):
    rows = fixture(tmp_path)
    rows[-1][key] = value
    (tmp_path / "fp8/updates.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError):
        summarize(tmp_path)
