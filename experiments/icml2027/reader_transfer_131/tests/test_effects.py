import numpy as np
import pytest
from reader_transfer_131.effects import (
    ARMS,
    CELLS,
    criteria,
    paired,
    quant,
    readout,
    summarize,
    weights,
)


def raw():
    return {k: np.full(CELLS, 8, dtype=np.float32) for k in ARMS}


def test_controlled_paths():
    data = raw()
    data["F2"][:, :, 1, 0, 0] = 4
    data["F2"][:, :, 1, 1, 0] = 5
    data["H2"][:, :, 1, 0, 0] = 9
    data["H2"][:, :, 1, 1, 0] = 10
    x = readout(data)
    check = lambda family, t, k: x["live", family, t, k]
    for field in ("intact", "length", "identity"):
        assert (check("flat", "trained", field) == 4).all()
        assert (check("flat", "inference", field) == 1).all()
        assert (check("flat", "shared_one", field) == 3).all()
        assert (check("hierarchy", "trained", field) == -1).all()
        assert (check("hierarchy", "inference", field) == 1).all()
        assert (check("hierarchy_minus_flat", "trained", field) == -5).all()
        assert (x["off", "flat", "trained", field] == 0).all()
    assert (check("F2", "native", "intact") == 4).all()
    z = paired(x, x)
    assert z["exploratory_criteria"]["flat"]["all_five"]
    assert not z["exploratory_criteria"]["hierarchy"]["all_five"]
    assert z["eligible_for_selection"] is False
    assert all(v["ties"] == 36 for v in z["change"]["all"].values())


def test_difference_requires_extra_value():
    data = raw()
    data["F2"][:] = 4
    data["F2"][:, :, 1] = 3
    data["F1"][:, :, 1] = 7
    d = criteria(summarize(readout(data)))["flat"]
    assert d["live.flat.trained.intact"] and d["live.F2.native.identity"]
    assert not d["all_five"] and not d["live.flat.trained.length"]


def test_manual_indexed_bootstrap_with_domain_and_slots():
    x = np.random.default_rng(101).normal(size=(36, 2, 256))
    s = quant(x)
    key = ("live", "F2", "native", "identity")
    r = summarize({key: s})
    g = np.random.default_rng(42)
    loc = np.concatenate(
        [g.integers(3, size=(10000, 3)), g.integers(3, 36, size=(10000, 33))], 1
    )
    for j, k in enumerate(("all", "first", "later")):
        entry = r[k][".".join(key)]
        np.testing.assert_allclose(
            entry["ci95"],
            np.quantile(s[loc, j].mean(axis=1), [0.025, 0.975]),
            rtol=0,
            atol=1e-13,
        )
        assert (
            abs(
                entry["mean"]
                - (entry["by_domain"]["en"] + 11 * entry["by_domain"]["math"]) / 12
            )
            < 1e-13
        )
    assert abs(r["first"][".".join(key)]["mean"] - x[:, :, ::32].mean()) < 1e-14
    assert not weights().flags.writeable
    s[0, 2] = 1e7
    with pytest.raises(ValueError):
        summarize({key: s})


def test_inadequate_scores_rejected():
    data = raw()
    data["H1"][0, 1, 1, 1, 1, 0] = 2
    with pytest.raises(ValueError):
        readout(data)
    for invalid in [np.inf, np.nan, -1]:
        c = raw()
        c["F2"][0, 1, 1, 1, 1, -1] = invalid
        with pytest.raises(ValueError):
            readout(c)
    wrong = raw()
    del wrong["H2"]
    with pytest.raises(ValueError):
        readout(wrong)
