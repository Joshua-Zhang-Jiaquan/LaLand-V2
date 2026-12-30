"""Generated indicator panels, independent cluster arithmetic, and consistency checks."""

import json

import numpy as np
import pytest

from phrase_transfer import estimates as e


def _empty():
    return {
        n: {arm: {k: np.zeros((4, 64, 8), dtype=np.int64) for k in e.METRICS} for arm in e.ARMS}
        for n in e.LENGTHS
    }


def _panel():
    records = _empty()
    d, j, b = np.indices((4, 64, 8))
    room = b <= (d + j) % 8
    base = (b == 0) & (j % 4 == 0)
    phrase = room & (b > 0)
    for length, arms in records.items():
        for arm, r in arms.items():
            eligible = room if length == "16384" else b == 0
            for k in ("eligible", "key", "room"):
                r[k][:] = eligible
            r["far"][:] = eligible & (b > 0)
            picked = phrase if length == "16384" and arm == "P1R0" else base
            for k in ("lexical", "first", "four", "joint"):
                r[k][:] = picked
            # Declined addresses leave lexical pages active even if protected pairs agree.
            for k in ("changed", "changed_joint"):
                r[k][:] = picked != base
    return records


def test_common_bootstrap_and_replay_rule():
    out = e.summarize(_panel())
    json.dumps(out, allow_nan=False)
    assert out["draws"] == 10000 and out["seed"] == 20261230
    primary = out["primary"]
    assert primary["n"] == 2048
    assert (primary["gains"], primary["losses"], primary["ties"]) == (896, 64, 1088)
    assert primary["delta"] == 832 / 2048
    assert out["decision"] == dict(
        positive_lower_bound=True,
        four_deltas={"4096": 0, "16384": 832 / 2048},
        no_four_decline=True,
        replay_justified=True,
    )
    arm = out["lengths"]["16384"]
    assert arm["overall"]["documents"] == 256 and arm["overall"]["queries"] == 2048
    for group in arm["domains"].values():
        assert group["queries"] == 512
        phrase = group["arms"]["P1R0"]
        assert phrase["counts"]["eligible"] == 288
        assert phrase["rates"]["lexical"] == 224 / 512
        assert phrase["given_eligible"]["lexical"] == 224 / 288
        assert phrase["precision"]["exact_given_accept"] is None
    assert arm["contrasts"]["P1R0"]["all"]["joint"] == primary
    conditional = arm["contrasts"]["P1R0"]["given_eligible"]["lexical"]
    assert conditional["n"] == 1152 and conditional["delta"] == 832 / 1152
    ids = np.random.default_rng(20261230).integers(64, size=(10000, 4, 64))
    num = np.zeros(10000)
    den = np.zeros(10000)
    for d in range(4):
        j = ids[:, d, :]
        hits = (d + j) % 8
        num += (hits - (j % 4 == 0)).sum(1)
        den += (hits + 1).sum(1)
    np.testing.assert_allclose(primary["ci95"], np.percentile(num / 2048, [2.5, 97.5]))
    np.testing.assert_allclose(conditional["ci95"], np.percentile(num / den, [2.5, 97.5]))


@pytest.mark.parametrize("length", e.LENGTHS)
def test_any_decline_blocks_replay(length):
    records = _panel()
    for arm, r in records[length].items():
        if arm != "P1R0":
            r["four"].fill(1)
            r["first"].fill(1)
        else:
            r["changed"].fill(1)
            r["changed_joint"].fill(1)
    decision = e.summarize(records)["decision"]
    assert decision["positive_lower_bound"] and decision["four_deltas"][length] < 0
    assert not decision["no_four_decline"] and not decision["replay_justified"]


def test_missing_conditionals_and_rare_ambiguity():
    records = _empty()
    for r in records["16384"].values():
        for k in ("key", "room", "eligible", "far", "ambiguous"):
            r[k][0, 0, 0] = 1
    for arm in ("P1R0", "P1R1"):
        r = records["16384"][arm]
        for k in (
            "lexical",
            "first",
            "four",
            "changed",
            "changed_protected",
            "full",
            "accepted",
            "wrong_full",
            "wrong_ambiguous",
        ):
            r[k][0, 0, 0] = 1
        # The unchanged joint pair can coincide with the new protected bank.
    out = e.summarize(records)
    json.dumps(out, allow_nan=False)
    assert out["primary"]["delta"] > 0 and out["primary"]["ci95"][0] == 0
    assert not out["decision"]["replay_justified"]
    arm = out["lengths"]["16384"]
    r = arm["overall"]["arms"]["P1R0"]
    assert r["counts"]["wrong_full"] == r["counts"]["wrong_ambiguous"] == 1
    assert r["counts"]["joint"] == 0 and r["counts"]["lexical"] == 1
    assert r["precision"]["wrong_full_given_ambiguous"] == 1
    assert r["precision"]["exact_given_accept"] == 0
    effect = arm["contrasts"]["P1R0"]["given_eligible"]["lexical"]
    assert 0 < effect["valid_draws"] < 10000 and effect["ci95"] == [1, 1]
    empty = out["lengths"]["4096"]
    assert empty["overall"]["arms"]["P0R0"]["given_eligible"]["lexical"] is None
    assert empty["contrasts"]["P1R0"]["given_eligible"]["lexical"] == dict(
        n=0, gains=0, losses=0, ties=0, delta=None, ci95=None, valid_draws=0
    )


def test_other_cell_cannot_unlock():
    records = _panel()
    arms = records["16384"]
    arms["P1R1"], arms["P1R0"] = arms["P1R0"], arms["P1R1"]
    report = e.summarize(records)
    assert report["lengths"]["16384"]["contrasts"]["P1R1"]["all"]["lexical"]["ci95"][0] > 0
    assert not report["decision"]["replay_justified"]


@pytest.mark.parametrize("flag", e.METRICS)
def test_unexplained_changes_rejected(flag):
    records = _empty()
    records["4096"]["P1R0"][flag][1, 2, 3] = 1
    with pytest.raises(ValueError):
        e.summarize(records)


def test_schema_and_matched_span_checks():
    records = _empty()
    for invalid in ({}, dict(records, other={}), dict(records, **{"4096": {}})):
        with pytest.raises(ValueError):
            e.summarize(invalid)
    row = records["16384"]["P1R1"]
    for invalid in (row["key"].astype(bool), row["key"][:3], row["key"] + 2, row["key"] - 1):
        row["room"] = invalid
        with pytest.raises(ValueError, match="indicator"):
            e.summarize(records)
    for missing in ("far", "accepted"):
        partial = _empty()
        del partial["4096"]["P0R1"][missing]
        with pytest.raises(ValueError):
            e.summarize(partial)
    records = _panel()
    for r in records["16384"].values():
        r["far"].fill(0)
    with pytest.raises(ValueError):
        e.summarize(records)


def test_independent_reconstruction_detects_bad_draws(monkeypatch):
    weights = e._weights()
    weights[0] = 0
    monkeypatch.setattr(e, "_weights", lambda: weights)
    with pytest.raises(ValueError, match="paired outcomes"):
        e.summarize(_panel())
