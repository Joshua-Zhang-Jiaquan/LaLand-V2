import json

import numpy as np
import pytest
from compare import DOMAINS, compare, summarize, training_match


def test_clustered_macro():
    rows = {}
    for j, domain in enumerate(DOMAINS):
        for i, (doc, count) in enumerate([("one", 10), ("one", 20), ("two", 60)]):
            rows[domain, doc, i, 0, "mask", count] = [
                (j + 1) * count,
                (j + 1) * count + count / 2,
                (j + 1) * count - count / 4,
            ]
    result = summarize(rows, ["full", "zero_gate", "low"])
    for d in DOMAINS:
        assert result[d]["documents"] == 2 and result[d]["targets"] == 90
        assert result[d]["largest_document_share"] == pytest.approx(2 / 3)
    assert result["macro"]["full"] == 2.5
    np.testing.assert_allclose(result["macro"]["zero_gate_minus_full"]["ci95"], [0.5, 0.5])
    assert result["macro"]["low_minus_full"]["delta"] == -0.25
    assert result == summarize(rows, ["full", "zero_gate", "low"])


def test_panel(tmp_path):
    data = dict(
        step=1250,
        model="x",
        reference=4,
        data="foo",
        foundation="a",
        windows=list(range(32)),
        rows=[],
    )
    for i in range(32):
        data["rows"].append(
            dict(
                window=i,
                doc=str(i),
                offset=0,
                mask="m",
                n=3,
                domain=DOMAINS[i % 4],
                full=12,
                zero_gate=13,
            )
        )
    part = tmp_path / "part-0.json"
    part.write_text(json.dumps(data))
    assert compare(tmp_path)["scores"]["macro"]["full"] == 4
    for k, v in [("reference", 4.01), ("windows", list(range(31))), ("rows", data["rows"] * 2)]:
        part.write_text(json.dumps(dict(data, **{k: v})))
        with pytest.raises(ValueError):
            compare(tmp_path)


def test_training_match(tmp_path):
    r = dict(
        source="tag",
        foundation="f",
        data="d",
        seed=42,
        layout={},
        branch=954,
        origin=0,
        horizon=3815,
        precision="bf16",
        world=8,
        history=False,
        config=dict(activation_gib=38),
    )
    rows = [
        dict(
            step=i,
            restored=954 if i == 955 else None,
            positions=524288,
            active_targets=510000,
            total=i * 524288,
            lr_L=0.0002,
            padding=0,
            sources={"test": 524288},
            seconds=12,
            wall_seconds=13,
        )
        for i in range(955, 1251)
    ]
    for name in ("iterative", "low"):
        root = tmp_path / name
        root.mkdir()
        (root / "run.json").write_text(
            json.dumps(dict(r, variant=name, history=name == "iterative"))
        )
        (root / "train.jsonl").write_text("\n".join(map(json.dumps, rows)))
    hl = tmp_path / "iterative"
    low = tmp_path / "low"
    assert training_match(hl, low)["low"]["positions"] == 155189248
    for key in ("lr_L", "sources", "positions", "active_targets"):
        broken = [*rows[:-1], dict(rows[-1], **{key: 0})]
        (low / "train.jsonl").write_text("\n".join(map(json.dumps, broken)))
        with pytest.raises(ValueError):
            training_match(hl, low)
