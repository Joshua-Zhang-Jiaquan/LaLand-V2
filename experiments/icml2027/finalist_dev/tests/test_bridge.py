from copy import deepcopy
import pytest
from confirmation import selection
from .fakes import *


def test_full_bridge_with_selected_paused_payload(monkeypatch):
    lock, entries, files = fixture(monkeypatch)
    report = review(lock, entries, files)
    assert report["review_required"] and report["selection"]["matched_hours"]
    assert report["selection"]["selected"] == dict(
        candidate=lock["screens"]["loop"]["variant"], control=lock["screens"]["ar"]["variant"]
    )
    for k in ("ar", "loop"):
        t = report["timelines"][k]
        assert t["published"]["step"] == 1001 and t["first_update"]["step"] == 1000
        assert not t["grid"]["within_target"]
        r = report["selection"]["finalists"][k]
        assert r["gpu_hours"]["causal"] == pytest.approx(2.1)
        assert r["positions"]["causal"] == pytest.approx(2.0)
        assert r["gpu_hours"]["seconds_per_token"] == pytest.approx((2 / 256 + 6 / (256 * 8)) / 2)
    assert selection.score(report["packet"], expected_sha256=digest(lock)) == report["selection"]


def test_shared_endpoint(monkeypatch):
    lock, entries, files = fixture(monkeypatch, target=20.2)
    r = review(lock, entries, files)
    assert (
        r["packet"]["results"]["loop"]["positions"] == r["packet"]["results"]["loop"]["gpu_hours"]
    )


def test_no_valid_match_and_ordinary_grid(monkeypatch):
    lock, entries, files = fixture(monkeypatch, pauses=())
    with pytest.raises(ValueError, match="eligible"):
        review(lock, entries, files)
    lock, entries, files = fixture(monkeypatch, pauses=(), target=10.15)
    record = review(lock, entries, files)
    assert record["timelines"]["loop"]["published"]["step"] == 1024
    assert record["timelines"]["loop"]["grid"]["within_target"]


def test_cannot_replace_clock_review_with_later_better_result(monkeypatch):
    lock, entries, files = fixture(monkeypatch, pauses=(1001, 1003))
    r = entries["loop"]
    r["matched"] = receipts("loop", 1003, files)
    with pytest.raises(ValueError, match="wrong matched"):
        review(lock, entries, files)


def test_rescore_identity_and_unmatched_source(monkeypatch):
    lock, entries, files = fixture(monkeypatch)
    original = deepcopy(entries)
    entries["ar"]["rescore"]["checkpoint"] = digest("different")
    with pytest.raises(ValueError, match="rescore"):
        review(lock, entries, files)
    entries = deepcopy(original)
    entries["loop"]["endpoint"]["intervals"]["512"] = digest("other")
    with pytest.raises(ValueError, match="changed screen"):
        review(lock, entries, files)
    entries = deepcopy(original)
    entries["loop"]["endpoint"]["source"] = digest("changed")
    with pytest.raises(ValueError, match="lineage"):
        review(lock, entries, files)
    entries = deepcopy(original)
    e = entries["ar"]["rescore"]["development"]
    e["domains"]["math"]["long"]["nll"] += 1.0
    with pytest.raises(ValueError, match="unbalanced"):
        review(lock, entries, files)
    entries = deepcopy(original)
    entries["loop"]["rescore"]["development"]["domains"]["chinese"]["net"] += 1
    with pytest.raises(ValueError, match="net exact"):
        review(lock, entries, files)


def test_teacher_preparation_and_screen_identity(monkeypatch):
    files = releases(monkeypatch)
    meta = receipts("latent", 512, files, teacher=True)
    doc = aggregate(meta)
    cost = dict(
        sha256=digest("teacher"),
        world=8,
        step=128,
        tokens=128 * 524288,
        inventory=reports.INVENTORY,
        long_dev=reports.LONG_DEV,
        hours=0.5,
    )
    with pytest.raises(ValueError, match="teacher"):
        reports.snapshot(doc, meta, files, expected_report=digest(doc))
    s = reports.snapshot(doc, meta, files, expected_report=digest(doc), teacher=cost)
    assert s["teacher_hours"] == 0.5
    with pytest.raises(ValueError, match="screen clock"):
        bridge.shortlist({"latent": s}, ["latent"], manifest(), target_hours=5.5)
    before = digest(doc)
    doc["profiles"][0]["profile"]["peak_board_fraction"] = 0.97
    with pytest.raises(ValueError, match="operations report"):
        reports.snapshot(doc, meta, files, expected_report=before, teacher=cost)
    s = reports.snapshot(doc, meta, files, expected_report=digest(doc), teacher=cost)
    assert not s["qualified"]
    doc["intervals"][-1]["development"]["linked"]["oracle"] = True
    with pytest.raises(ValueError, match="linked"):
        reports.snapshot(doc, meta, files, expected_report=digest(doc), teacher=cost)


def test_external_pins_and_failures(monkeypatch):
    lock, entries, files = fixture(monkeypatch)
    pin = digest(lock)
    review_id = bridge.evidence_id(pin, entries)
    entries["ar"] = dict(
        status="held",
        id="ar",
        from_checkpoint=lock["screens"]["ar"]["checkpoint"],
        audit=digest("held"),
    )
    with pytest.raises(ValueError, match="evidence"):
        bridge.review(lock, entries, files, expected=pin, expected_evidence=review_id)
    result = review(lock, entries, files)
    assert result["selection"]["finalist_failures"] == ["ar"]
    assert result["selection"]["selected"]["control"] is None
    lock["target_hours"] = 9.0
    with pytest.raises(ValueError, match="registration"):
        bridge.review(lock, entries, files, expected=pin, expected_evidence=review_id)


def test_cross_hardware_and_unproven_order(monkeypatch):
    lock, entries, files = fixture(monkeypatch)
    for row in entries["ar"]["serving"]["positions"]["cells"]:
        row["hardware"]["torch"] = "different"
    with pytest.raises(ValueError, match="hardware"):
        review(lock, entries, files)
    files["part-00129"] = digest("other")
    with pytest.raises(ValueError, match="order"):
        review(lock, entries, files)


def test_end_to_end_contrasts_include_exposure(monkeypatch):
    lock, entries, files = fixture(monkeypatch)
    end = entries["ar"]["rescore"]["development"]
    for r in end["domains"].values():
        r["long"]["nll"] = 2.2
    end["causal"] = end["metrics"]["long"]["nll"] = 2.2
    (pair,) = review(lock, entries, files)["comparisons"]
    assert pair["selected"]
    assert pair["gpu_hours"]["causal_relative_gain"] == pytest.approx(1 - 2.1 / 2.2)
    assert pair["positions"]["causal_relative_gain"] == 0.0
    assert pair["positions"]["candidate_positions"] == 1073741824
