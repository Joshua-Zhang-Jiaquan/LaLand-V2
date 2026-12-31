import numpy as np
import pytest

from retained_context import (
    compare,
    contrast,
    estimates,
    matrix,
    measure,
    statistics,
    times,
)


def rows():
    return [
        {
            k: dict(nll=4.1, first=7.2, accuracy=64 / 256, first_accuracy=1 / 8)
            for k in ("short", "long")
        }
        for _ in range(256)
    ]


def test_exact_block_decomposition_and_target_denominators():
    records = rows()
    acc = measure(records, "accuracy")
    np.testing.assert_array_equal(acc[..., 2], np.full((4, 64, 2), 63 / 248))
    np.testing.assert_allclose(measure(records, "nll")[..., 2], 4)
    for key, value in (
        ("first_accuracy", 0.1),
        ("accuracy", 0.250001),
        ("accuracy", 0),
    ):
        r = rows()
        r[0]["short"][key] = value
        with pytest.raises(ValueError):
            measure(r, "accuracy")


def test_matched_slopes_and_counterfactual_sign():
    steps = times(9728)
    x = np.full((len(steps), 4, 64, 2), 5.0)
    trend = (np.array(steps) - steps[0]) * (1048576 / 1e9)
    x[..., 0] -= trend[:, None, None]
    x[..., 1] -= trend[:, None, None]
    a = estimates(x, "nll", steps)
    x[..., 1] -= trend[:, None, None] / 4
    b = estimates(x, "nll", steps)
    np.testing.assert_allclose(b["slope_per_billion"], 0.25)
    c = contrast(a, b, "nll")
    for k in ("change", "final_long", "progress_long", "final_context"):
        np.testing.assert_allclose(c[k], trend[-1] / 4)
    assert not c["initial_long"].any() and not c["progress_short"].any()
    with pytest.raises(ValueError):
        estimates(x[:-1], "nll", steps[1:])


def test_leave_one_checks_and_bootstrap():
    # A single nonzero document in the first domain.
    x = np.zeros((4, 64))
    x[0, 1] = 1
    v = statistics({"score": x}, matrix())["score"]
    assert v["mean"] == 1 / 256 and v["max_omit_one_document_shift"] == 1 / 256
    assert v["omit_one_domain"] == [0.0, 1 / 192]
    assert v["ci95"][0] == 0 and v["ci95"][1] > 1 / 256


def test_joint_decision_requires_a_positive_level():
    steps = times(9728)
    base = {k: np.stack([measure(rows(), k)] * len(steps)) for k in ("nll", "accuracy")}
    data = {
        key: {k: v.copy() for k, v in base.items()} for key in ("F1", "F2", "H1", "H2")
    }
    x = data["F2"]["nll"]
    x[0, :, :, 1, :] += 2
    x[-1, :, :, 1, :] += 1
    decision = compare(data, steps)
    assert not decision["f2_positive_level_and_change"]
    assert decision["metric"]["nll"]["all"]["F2"]["change"]["mean"] == pytest.approx(
        1.0
    )
    x[-1, :, :, 1, :] -= 2
    assert compare(data, steps)["f2_specific"]
    data["F1"] = data["F2"]
    decision = compare(data, steps)
    assert decision["f2_positive_level_and_change"] and not decision["f2_specific"]
    assert times(10882)[-2:] == (10880, 10882)
