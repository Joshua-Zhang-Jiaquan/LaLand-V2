from types import SimpleNamespace

import pytest

from relay_literal import transfer


def test_all_blinded_cases_and_supported_slices():
    out = transfer.evaluate()
    assert out["primary"]["key_pairs"] == 64
    assert sum(x["count"] for x in out["conditions"].values()) == 240
    main = out["conditions"]["main"]
    assert main["count"] == 128
    for m in transfer.SYMBOLIC:
        t = main["methods"][m]
        assert t["abstentions"] + t["partial"] + t["complete"] == 128
        assert t["exact"] <= t["first"] <= 128
        assert t["exact"] == t["payload"]
        assert 2 * out["primary"]["methods"][m]["exact_both"] <= t["exact"]
        for c in ("broken", "gap", "ambiguous"):
            r = out["conditions"][c]["methods"][m]
            assert "exact" not in r and "first" not in r
    assert main["methods"]["symbolic_fixed"]["abstentions"] == 0
    assert (
        main["methods"]["symbolic_continuation"]["abstentions"] == 128 - main["active"]
    )
    assert out["f2"] is None


def test_abstention_not_counted_as_empty_tail_or_payload():
    lab = SimpleNamespace(
        payload=(1, 2, 3, 4),
        other=(2, 3, 4, 5),
        foil=(4, 3, 2, 1),
        conflict=(5, 6, 7, 8),
        tail=(),
        answer=(),
    )
    group = [(None, {"m": ()}, lab), (None, {"m": (1, 2)}, lab)]
    r = transfer.slice_stats(group, "m")
    assert r["abstentions"] == r["partial"] == 1
    assert r["tail"] == r["payload"] == 0 and "exact" not in r
    with pytest.raises(ValueError):
        transfer.evaluate("missing", None, None)
    with pytest.raises(ValueError):
        transfer.methods(
            SimpleNamespace(
                continuation=(), fixed=(), veto_fixed=(), pair=(3, 4), cue=()
            ),
            SimpleNamespace(address=(4, 3), eligible=False),
        )


def test_blind_response_digest_checked_before_neural_load(monkeypatch):
    monkeypatch.setattr(transfer, "freeze", lambda: ((), "0" * 64))

    def should_never_load(*args):
        pytest.fail("premature neural read")

    monkeypatch.setattr(transfer, "load_neural", should_never_load)
    with pytest.raises(ValueError, match="unverified symbolic decisions"):
        transfer.evaluate("private", "report", "1" * 64)
