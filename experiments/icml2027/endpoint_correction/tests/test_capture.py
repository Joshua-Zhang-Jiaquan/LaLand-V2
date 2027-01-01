"""Synthetic interruption and measurement integrity tests."""

import pytest
from endpoint_correction import capture as c, discrepancy


def test_raw_prefix_requires_a_matching_witness(tmp_path):
    folder = tmp_path.resolve() / "records"
    header = {"step": 11778}
    rows, receipt = c.prefix(folder, header, None, False)
    assert not rows
    value = {"synthetic": True}
    c.custody.emit(folder / c.FILES[1], value)
    assert c.custody.consume(receipt, folder / c.FILES[1]) == value
    pin = receipt.hexdigest()
    assert c.prefix(folder, header, pin, False)[0] == [value]
    for h, p, replay in (
        (header, None, False),
        ({"step": 1}, pin, False),
        (header, pin, True),
    ):
        with pytest.raises(ValueError):
            c.prefix(folder, h, p, replay)
    (folder / c.FILES[1]).write_text('{"synthetic": true}')
    with pytest.raises(ValueError):
        c.prefix(folder, header, pin, False)


def test_redirected_or_sparse_frames_are_rejected(tmp_path):
    folder = tmp_path.resolve() / "archive"
    header = {"version": 1}
    c.prefix(folder, header, None, False)
    z = folder / c.FILES[2]
    z.write_text("{}")
    with pytest.raises(ValueError):
        c.prefix(folder, header, None, False)
    z.unlink()
    (folder / c.FILES[1]).symlink_to(c.FILES[0])
    with pytest.raises(ValueError):
        c.prefix(folder, header, None, False)


def test_row_checks():
    tag = "3" * 64
    fake = {"domain": "qa", "id": 63}
    frame = {
        "tag": tag,
        "audit": False,
        "scores": {k: dict.fromkeys(c.stats.SCORES, 1.0) for k in ("long", "short")},
    }
    assert c.row_check(frame, tag, fake, False) == dict(fake, **frame["scores"])
    for other, flag in ((tag, True), ("wrong", False)):
        with pytest.raises(ValueError):
            c.row_check(frame, other, fake, flag)
    for v in (False, float("nan"), float("inf"), -1.0, 3.0):
        frame["scores"]["long"]["state_only_no_pointer"] = v
        with pytest.raises(ValueError):
            c.row_check(frame, tag, fake, False)


def test_report_drift():
    refs = [dict(short=dict(nll=2.0), long=dict(nll=3.0))] * 256
    rows = [dict(short=dict(live=1.5), long=dict(live=2.5 + i % 2)) for i in range(256)]
    d = discrepancy(rows, refs)
    assert d["short"] == dict(
        training_report=2.0, cpu_minus_report=-0.5, max_abs=0.5, mean_abs=0.5
    )
    assert d["long"] == dict(
        training_report=3.0, cpu_minus_report=0.0, max_abs=0.5, mean_abs=0.5
    )
    with pytest.raises(ValueError):
        discrepancy(rows, refs[:-1])
