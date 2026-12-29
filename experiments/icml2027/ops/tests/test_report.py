import json
import pytest
from ops.report import history, telemetry, development, DOMAINS


def test_stats_cover_all_ranks(tmp_path):
    p = tmp_path / "gpu.csv"
    p.write_text("".join(f"time, {i}, {i*10}, 72000, 80000, 400\n" for i in range(7)))
    with pytest.raises(ValueError, match="incomplete"):
        telemetry(p)
    with p.open("a") as f:
        f.write("time, 7, 70, 72000, 80000, 400\n")
    s = telemetry(p)
    assert s["mean_util_pct"] == 35 and s["samples_per_gpu"] == 1
    assert s["mean_memory_fraction"] == pytest.approx(0.9)


def test_read_only_to_commit(tmp_path):
    p = tmp_path / "training.jsonl"
    row = dict(
        step=1,
        seconds=1,
        throughput=524288,
        tokens=524288,
        width=16384,
        answers=1,
        denoise=1,
        router=1,
        grad=1,
        background=0.1,
        lr=0.1,
        board_gib=2,
        reserved_gib=1,
    )
    p.write_text(json.dumps(row) + '\n{"partial":')
    assert history(tmp_path, 1) == [row]
    p.write_text(json.dumps(dict(row, tokens=10)))
    with pytest.raises(ValueError, match="cursor"):
        history(tmp_path, 1)


def test_dev_identity():
    from evaluate import aggregate

    rows = [
        dict(domain=d, id=j, short=[1, 2, 3, 4], long=[1, 2, 3, 4])
        for d in DOMAINS
        for j in range(64)
    ]
    report = aggregate([dict(rows=rows, trials=[])])
    summary = development(report)
    assert "rows" not in summary and summary["masked_ce"] == 1
    report["rows"][0]["short"][1] += 1
    with pytest.raises(ValueError, match="aggregate"):
        development(report)
