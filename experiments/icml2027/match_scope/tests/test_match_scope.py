import numpy as np
import pytest
from match_scope import lexical, decompose, annotate
from match_scope.mechanism import comparisons


def panel():
    return np.arange(4096, dtype=np.int64)[None, :]


def test_known_successor_and_future_invariance():
    ids = panel()
    ids[0, -260:-255] = [0, 1, 2, 3, 4]
    out = lexical(ids)
    assert out["entry"][0, 0] and out["correct"][0, 0]
    ids[0, -256:] = 80000
    changed = lexical(ids)
    assert changed["entry"][0, 0] and changed["unseen"][0, 0]
    assert not changed["entry"][0, 1] and changed["seen_no_hit"][0, 1]
    assert changed["entry"][0, 5] and changed["correct"][0, 5]


def test_last_visible_is_eligible_successor():
    ids = panel()
    ids[0, -261:-255] = 99
    out = lexical(ids)
    assert out["correct"][0, 0]
    ids[0, -261] = 10292
    assert not lexical(ids)["entry"][0, 0]


def test_unseen_can_follow_a_matched_key():
    ids = panel()
    ids[0, -260:-256] = [1, 2, 3, 4]
    out = lexical(ids)
    assert out["entry"][0, 0] and out["unseen"][0, 0] and not out["correct"][0, 0]
    ids[0, -256] = 3
    other = lexical(ids)
    assert other["seen_no_hit"][0, 0] and not other["unseen"][0, 0]


def test_all_strata_use_full_denominator_and_zero_support():
    ids = panel()
    ids[0, -260:-255] = [0, 1, 2, 3, 4]
    labels = lexical(ids)
    x = np.arange(256, dtype=np.float64)[None, :] + 1
    terms = decompose(x, labels)
    results = annotate(
        {k: dict(mean=v.mean()) for k, v in terms.items()}, terms, labels
    )
    assert results["correct"]["mean"] == 1 / 256
    assert results["correct"]["conditional"] == 1
    assert results["seen_no_hit"]["conditional"] is None
    assert results["seen_no_hit"]["weight"] == 0
    assert np.array_equal(terms["no_entry"] + terms["entry"], x)
    labels["entry"][:] = True
    with pytest.raises(ValueError):
        decompose(np.zeros_like(x), labels)


def test_prefix_audit_catches_lookahead(monkeypatch):
    import match_scope

    monkeypatch.setattr(match_scope, "_scan", lambda p: ((7, 5, 4),))
    with pytest.raises(ValueError, match="visible scan mismatch"):
        lexical(panel())


def test_widths_and_copy_paths():
    native = {k: np.zeros((110, 8, 2, 256)) for k in ("F1", "F2")}
    native["F1"][:, 1, 0] = 5
    native["F1"][:, 2, 0] = 11
    native["F1"][:, 4, 0] = 999
    native["F2"][:, 1, 0] = 10
    native["F2"][:, 2, 0] = 12
    x = np.zeros((110, 2, 8, 2, 256))
    x[:, :, 7] = native["F2"][:, 1:3]
    x[:, 0, 0, 0] = 13
    x[:, 1, 0, 0] = 8
    x[:, 1, 0, 1] = 4
    audit = dict(
        checked_original_terms=110 * 2 * 2 * 256,
        native_fp32_max_abs=0,
        native_fp32_mean_abs=0,
        native_over_0_0002=0,
    )
    data = comparisons(native, x, audit)
    for k, n in (
        ("gap_16", -5),
        ("gap_change", 4),
        ("paths_live_16", 3),
        ("paths_live_change", -7),
        ("paths_off_change", 4),
    ):
        assert np.all(data[k] == n)
    x[0, 1, 7, 1, 1] = 1e-7
    with pytest.raises(ValueError, match="native mismatch"):
        comparisons(native, x, audit)
