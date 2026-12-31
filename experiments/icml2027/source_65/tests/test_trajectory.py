from copy import deepcopy

import numpy as np
import pytest

from source_65 import trajectory as t


def header(step, salt):
    return {
        "binding": {
            **dict.fromkeys(t.COMMON, "same"),
            "step": step,
            "gate_chains": (
                {} if step == 8954 else dict.fromkeys(("F1", "F2", "H1", "H2"), "pin")
            ),
            "profile": salt,
            "seed": 42,
            "not_before": 10883,
            "split": "training",
            "checkpoints": {"F1": salt + "a", "F2": salt + "b"},
        },
        "receipt": salt,
        "address_digest": "address",
        "redirect_digest": "redirect",
        "redirects": {"original": 42, "swapped": 8},
    }


def test_cannot_swap_reports_or_mix_code_inputs_and_addresses():
    before = header(8954, "early")
    after = header(10882, "late")
    t.same_cohort(before, after)
    for item in t.COMMON:
        invalid = deepcopy(after)
        invalid["binding"][item] = "other"
        with pytest.raises(ValueError):
            t.same_cohort(before, invalid)
    for item in ("address_digest", "redirect_digest", "redirects"):
        with pytest.raises(ValueError):
            t.same_cohort(before, {**after, item: "changed"})
    with pytest.raises(ValueError):
        t.same_cohort(after, before)
    after["binding"]["checkpoints"]["F2"] = "earlyb"
    with pytest.raises(ValueError):
        t.same_cohort(before, after)


def test_signed_interaction_and_paired_changes():
    labels = [d for d, n in zip(t.a.DOMAINS, t.a.SIZES, strict=True) for _ in range(n)]
    early = {k: np.full((110, 8, 2, 256), 6, dtype=np.float32) for k in t.a.READERS}
    late = {k: x - 1 for k, x in early.items()}
    late["F2"][:, 2, 0, :] -= 2
    late["F2"][:, 5, 0, :] -= 3
    late["F2"][::2, 0, 0, :] += 1
    late["F2"][1::2, 0, 0, :] -= 1
    report = t.change(early, late, labels)
    assert report["F2"]["live"]["all"]["long"]["mean"] == 3
    assert report["F1"]["live"]["all"]["long"]["mean"] == 1
    for slot in ("all", "first", "later"):
        interaction = report["F2_vs_F1"]["live"][slot]
        assert interaction["long"]["mean"] == 2
        assert interaction["gain_16"]["mean"] == 2
        np.testing.assert_allclose(interaction["gain_4"]["ci95"], [2, 2], atol=1e-12)
        assert interaction["identity"]["mean"] == -1
        assert report["F2_vs_F1"]["off"][slot]["long"]["mean"] == 0
    with pytest.raises(ValueError):
        t.change(early, {"F1": late["F1"]}, labels)


def test_incomplete_replay_does_not_fall_back_to_scoring(monkeypatch):
    originals = [header(8954, "x"), header(10882, "y")]
    monkeypatch.setattr(t, "read", lambda p, h: originals[p])

    def truncated(*args, **kwargs):
        assert kwargs == {"receipt": "x", "replay": True}
        return {}, {}, []

    monkeypatch.setattr(t.run, "recover", truncated)
    with pytest.raises(ValueError, match="aggregate replay changed"):
        t.checked(None, None, [1, 2], [3, 4], [0, 1], ["a", "b"])
