import pytest

from phase_c_intake.tests.fakes import SINGLE, setup, save
from ops import controller as ops
from retention_review import moments


def test_independent_optimizer_review(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    report = z.private / "screen/reports" / (SINGLE + ".json")
    snapshot = ops.read(report)
    data = moments.replay(z.private, [report])
    assert not data["continuation"] and not data["approved"]
    assert data["count"] == 1 and data["checked"][SINGLE]["checkpoint"] == snapshot["checkpoint"]
    assert z.verified == [(SINGLE, 512)]
    assert "CreateJob" not in z.calls
    with pytest.raises(ValueError):
        moments.replay(z.private, [report, report])
    for change in [
        dict(split="test"),
        dict(step=511),
        dict(checkpoint="a" * 64),
        dict(receipt=dict(snapshot["receipt"], spec="b" * 64)),
        dict(seed=43),
        dict(source="0" * 64),
    ]:
        save(report, dict(snapshot, **change))
        with pytest.raises(ValueError):
            moments.replay(z.private, [report])
    assert z.verified == [(SINGLE, 512)]
