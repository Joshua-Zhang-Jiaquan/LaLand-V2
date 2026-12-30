"""Only synthetic screening reports and proposals are read here."""

from copy import deepcopy
from dataclasses import asdict

import pytest

from analysis_dev import screens
from architecture import preset
from campaign import matrix
from evaluation.long_context import digest
from finalist_dev import reports
from finalist_dev.tests import fakes as scores
from nomination import linear, register
from phase_c_intake import review
from training import config
from .fakes import LOOP, SINGLE, save, setup


def test_peer_metrics_replayed_even_with_fresh_approval(tmp_path, monkeypatch):
    z = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(register, "PUBLIC", tmp_path / "review")
    for path in (z.private / "screen/reports").glob("*.json"):
        save(register.PUBLIC / "screens" / path.name, review.load(path))

    def admit(p):
        return review.campaign(p, digest(p), p["commitment"], SINGLE, z.files)

    assert admit(z.proposal)[0]["id"] == SINGLE
    for key in ("nll", "linked_nll", "net_count", "rate"):
        proposal = deepcopy(z.proposal)
        peer = next(r for r in proposal["preview"]["results"] if r["name"] == LOOP)
        peer[key] += 1
        with pytest.raises(ValueError, match="ranking inputs"):
            admit(proposal)

    path = register.PUBLIC / "screens" / (LOOP + ".json")
    record = review.load(path)
    record["profiles"][0]["profile"]["training_throughput"] += 1
    save(path, record)
    with pytest.raises(ValueError, match="nomination report"):
        admit(z.proposal)
    save(path, review.load(z.private / "screen/reports" / path.name))
    save(path.parent / (linear.NAME + ".json"), {"status": "complete"})
    with pytest.raises(ValueError, match="screen commitments"):
        admit(z.proposal)


@pytest.mark.parametrize("label", ["16-linear", "36-linear"])
def test_no_mass_single_pass_scores(tmp_path, monkeypatch, label):
    monkeypatch.setattr(register, "PUBLIC", tmp_path)
    arch = matrix.catalog(register.ANCHOR)[label]
    spec = matrix.experiment(label, arch, screens.SUBJECT)
    name = spec["id"]
    files = scores.releases(monkeypatch)
    control = "family" in arch
    meta = scores.receipts("ar" if control else "research", 512, files)
    record = scores.aggregate(meta)
    recipe = config.Recipe(**spec["config"]).fixed()
    record["recipe"] = meta["recipe"] = recipe
    record["receipt"]["id"] = name
    record["profiles"][0]["cost"].pop("mass_audit")
    if control:
        meta["config"] = {k: v for k, v in arch.items() if k != "size"}
    else:
        meta["config"] = asdict(preset(**arch))
    screen = linear.snapshot(record, meta, files, expected_report=digest(record))
    preview = register.result(screen, record)
    save(tmp_path / "screens" / (name + ".json"), record)
    assert preview["qualified"] and preview["rounds"] == 1
    assert review._ranking_row(screen, recipe, preview) == preview
    with pytest.raises(ValueError, match="score or qualification"):
        review._ranking_row(dict(screen, qualified=False), recipe, dict(preview, qualified=False))
    with pytest.raises(ValueError, match="score or qualification"):
        review._ranking_row(dict(screen, rounds=2), recipe, dict(preview, rounds=2))
