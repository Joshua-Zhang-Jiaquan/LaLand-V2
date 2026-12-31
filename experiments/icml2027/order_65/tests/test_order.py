import copy
import torch
import pytest

from order_65 import data, analyze, policy


def case():
    origins = []
    for i in range(40):
        base = [1, 0, 0, 1, 1]
        gains = [1, 0, 1, 1, 0]
        force = [0, 0, 1, 0]
        keep = [0, 0, 0, 0]
        origins.append(
            dict(
                index=i,
                routing=f"{i:064x}",
                outcomes=[base, base, gains, gains, base],
                edits=[keep, keep, force, force, keep],
            )
        )
    return origins


def test_explicit_cue_and_reversal():
    seq = torch.arange(8192)
    seq[320:324] = seq[-4:]
    seq[512:516] = seq[-4:]
    assert policy.priority(seq, (20, 32)) == ((32, 20), (20, 32))
    seq[326:330] = seq[-4:]
    assert policy.priority(seq, (20, 32)) == ((20, 32), (20, 32))


def test_remote_policy_and_decoys():
    seq = torch.arange(65504)
    seq[-8:] = seq[32:40]
    seq[-128:-120] = seq[32:40]
    native, cued, later, after, earlier = policy.choose(seq)
    assert native == cued
    assert later == after == tuple(sorted(native, reverse=True))
    assert earlier == tuple(sorted(native))


def test_effects_and_provisional_flag():
    rows = case()
    refs = [x["outcomes"][0].copy() for x in rows]
    out = analyze(dict(F2=rows, H2=rows), dict(F2=refs, H2=refs))
    assert out["primary_descriptive_criteria_met"]
    contrast = out["readers"]["F2"]["paired"]["cued_newer_minus_native"]
    assert (
        contrast["latest"]["increased"] == 40 and contrast["stale"]["decreased"] == 40
    )
    assert out["F2_minus_H2_increment"]["ci95"] == [0.0, 0.0]
    bad = copy.deepcopy(refs)
    bad[39][1] = 1
    changed = analyze(dict(F2=rows, H2=rows), dict(F2=refs, H2=bad))
    assert (
        not changed["matched_native"]
        and not changed["primary_descriptive_criteria_met"]
    )


def test_reject_impossible_outcomes():
    rows = case()
    rows[0]["edits"][2][2] = 0
    with pytest.raises(ValueError, match="identical"):
        data(rows)
    b = case()
    b[-1]["outcomes"][2][4] = 1
    with pytest.raises(ValueError, match="invalid outcome"):
        data(b)
    c = case()
    c[0]["index"] = 1
    with pytest.raises(ValueError, match="order"):
        data(c)
