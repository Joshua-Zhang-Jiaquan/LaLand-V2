from copy import deepcopy
from pathlib import Path

import pytest

from evaluation.long_context import digest
from nomination import register as reg
from nomination.tests.test_clock import history


def arm(name, nll=5., net=2, rounds=1, qualified=True, linked=3.):
    return dict(name=name, nll=nll, linked_nll=linked, net_count=net,
                rounds=rounds, qualified=qualified, rate=5.)


def test_rank_for_recall_after_language():
    rows = [arm("a"), arm("b", 6., 6), arm("c", 5.2, 5), arm("d", 1., 40, 2, False),
            arm("e", 5.2, 4, 2), arm("f", 5.3, 5, 4), arm("g", 5.1, 2, 2)]
    paths, picks = reg.order(rows)
    assert picks == ["a", "b", "f", "g"]
    assert paths == dict(single=["a","c","b"], loop=["g","e","f"])
    assert reg.order(rows[::-1]) == (paths, picks)
    assert reg.order([rows[0], rows[-1]])[1] == ["a", "g"]


def test_tie_order_and_validation():
    a = arm("a")
    assert reg.order([a, arm("before", linked=2.)])[0]["single"] == ["before", "a"]
    assert reg.order([arm("b"), a])[0]["single"] == ["a", "b"]
    for invalid in (a, arm("b", net=41), arm("b", qualified=1), arm("b", rounds=0),
                    arm("b", nll=float("nan")), arm("b", linked=-1)):
        with pytest.raises(ValueError):
            reg.order([a, invalid])


@pytest.mark.parametrize("listings,loop,single", [(["missing"],["b"],["a"]),
                                                 ([],[],["a"]),([],["b"],[])])
def test_missing_evidence_withholds_review(listings, loop, single):
    with pytest.raises(ValueError):
        reg.readiness(listings,dict(single=single,loop=loop))


def test_roster_and_exception_rules(tmp_path, monkeypatch):
    catalog = reg.matrix.catalog(reg.ANCHOR)
    monkeypatch.setattr(reg, "register", lambda public: (None, catalog))
    monkeypatch.setattr(reg, "legacy", lambda *a: {str(i):{} for i in range(6)})
    key, arch = next(iter(catalog.items()))
    name = "s"+key+"-s42"
    ref = dict(id=name, status="failed", release=reg.screens.screen_origin(key, arch)[1],
               spec=digest(reg.matrix.experiment(key, arch, reg.screens.SUBJECT)), audit=digest(1))
    available, other, waiting = reg.review(tmp_path, {name:ref})
    assert len(other) == 7 and len(waiting) == 31 and not available
    assert name not in waiting and other[name]["status"] == "failed"
    for change in (dict(id="other"), dict(status="complete"), dict(release="f"*64),
                   dict(audit="no"), dict(spec="no"), dict(reason="skip")):
        with pytest.raises(ValueError):
            reg.review(tmp_path, {name:dict(ref, **change)})
    for bad in (["other"], {"other":ref}):
        with pytest.raises(ValueError):
            reg.review(tmp_path, bad)
    (tmp_path / "screens").mkdir()
    (tmp_path / "screens" / (name + ".json")).touch()
    with pytest.raises(ValueError, match="omitted"):
        reg.review(tmp_path, {name:ref})


def test_read_only_preview_and_drift(monkeypatch, tmp_path):
    rates = {k:reg.clock.rate(*history()) for k in "ab"}
    rows = [arm("a"),arm("b",rounds=2)]
    candidates = {k:{"test":k} for k in "ab"}
    other = {str(i):{"status":"complete"} for i in range(36)}
    specs = {k:dict(phase="screen", config=dict(steps=512)) for k in "ab"}
    waiting = ["x"]
    authenticated = []
    monkeypatch.setattr(reg, "review", lambda *a:(None, other, waiting))
    def observe(*args, authenticate):
        authenticated.append(authenticate)
        return candidates, specs, rates, rows
    monkeypatch.setattr(reg, "observe", observe)
    monkeypatch.setattr(reg.config, "releases", lambda d:{})
    monkeypatch.setattr(reg.reports, "order_id", lambda d:digest("order"))
    monkeypatch.setattr(reg, "panel", lambda d:None)
    monkeypatch.setattr(reg.profiler, "workload", lambda d:{})
    monkeypatch.setattr(reg.bridge, "shortlist", lambda items, names, m, *,other,**kw:
                        dict(screens={**items,**other},finalists=names,**kw))
    def proposal(**kw):
        return reg.proposal(tmp_path, tmp_path, public=tmp_path, **kw)
    early = proposal()
    assert set(early) == {"preview"} and early["preview"]["waiting"] == ["x"]
    with pytest.raises(ValueError, match="unfinished"):
        proposal(reviewed=digest(early["preview"]))
    assert authenticated == [False]
    waiting.clear()
    preview = proposal()
    pin = digest(preview["preview"])
    packet = proposal(reviewed=pin)
    assert authenticated == [False,False,True]
    assert packet["commitment"] == digest(packet["shortlist"])
    assert packet["specs"]["b"]["config"]["steps"] == 2048
    assert packet["operator_review_required"] and not list(tmp_path.iterdir())
    candidates["a"] = {"different":0}
    with pytest.raises(ValueError,match="changed"):
        proposal(reviewed=pin)


def test_registered_objective_report_and_anchor_if_available(tmp_path):
    if not (reg.PUBLIC / "objective/objectives.json").is_file():
        return
    decision, catalog = reg.register(reg.PUBLIC)
    assert len(catalog) == 32 and len(reg.legacy(reg.PUBLIC, decision)) == 6
    a, other, remaining = reg.review(reg.PUBLIC)
    assert len(a) + len(other) + len(remaining) == 38
    assert len({k[0] for k in a}) == len(a)
