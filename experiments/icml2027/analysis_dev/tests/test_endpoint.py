import json
import pytest

from analysis_dev.endpoint import DOMAINS, check_boundary, matched_training
from evaluate import aggregate


def record(loss=4, success=False):
    rows = [
        dict(domain=d, id=i, long=[loss, loss + 1, 0.1, 0.2], short=[5, 5, 0.1, 0.2])
        for d in DOMAINS
        for i in range(64)
    ]
    trials = [
        dict(
            domain=d,
            id=i,
            exact=int(success),
            first=0,
            hit=int(success),
            removed=0,
            latest=0,
            unrelated=0,
            gap=i + 50,
            nll=4,
            region_hit=int(success),
        )
        for d in DOMAINS[:2]
        for i in range(20)
    ]
    return aggregate([dict(rows=rows, trials=trials)])


def test_actual_hold_requires_both_gate_and_record(tmp_path):
    (tmp_path / "status").write_text("held at development gate")
    d = tmp_path / "B"
    d.mkdir()
    (d / "blocked.json").write_text(json.dumps(dict(reason="development gate", step=8834)))
    ref = record()
    result = check_boundary(d, record(loss=3), ref)
    assert len(result["failure_reasons"]) == 4
    with pytest.raises(ValueError, match="recorded hold"):
        check_boundary(d, record(success=True), ref)
    altered = record()
    altered["domains"]["english"]["region_hit"] = 15
    with pytest.raises(ValueError, match="aggregate"):
        check_boundary(d, altered, ref)


def test_training_delta_uses_document_identity():
    a, b = record(2), record(3)
    b["rows"].reverse()
    result = matched_training(a, b)
    assert result["block_start_nll"]["ci95"] == [-1, -1]
    assert result["first_accuracy"]["estimate"] == 0
    b["rows"][4]["id"] = 91
    with pytest.raises(ValueError, match="different text"):
        matched_training(a, b)
