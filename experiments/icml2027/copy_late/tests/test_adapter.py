import pytest

from copy_late import fit
from copy_state import dense


def test_no_global_changes():
    assert fit.registration()["checkpoint"] == fit.CHECKPOINT
    assert fit.registration()["step"] == 8834
    assert fit.baseline.registration()["step"] == 2048
    assert fit.baseline.CHECKPOINT != fit.CHECKPOINT
    assert fit.collect.__globals__["reader"] is fit.reader
    assert fit.baseline.collect.__globals__["reader"] is fit.baseline.reader
    assert fit.verify.__globals__["stored"] is fit.adapter
    assert dense.run.__globals__["stored"] is fit.baseline
    assert fit.evaluate.__globals__["collect"] is fit.collect
    assert fit.evaluate.__globals__["analyze"] is fit.baseline.analyze


def test_prior_lower_bounds_required():
    early = fit.read(fit.baseline.DIR / "evidence/development-2048.json", fit.EARLY)
    fit.permitted(early)
    early["results"]["effects"]["16K"]["all"]["C_minus_D"]["ci95"][0] = 0.0
    with pytest.raises(ValueError, match="early contrast gate"):
        fit.permitted(early)


def test_wrong_reader_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(
        fit.baseline,
        "load",
        lambda *_: (
            None,
            dict(source=fit.baseline.SOURCE, release=fit.baseline.RELEASE, step=2048),
        ),
    )
    with pytest.raises(ValueError, match="unexpected late"):
        fit.reader(tmp_path)
