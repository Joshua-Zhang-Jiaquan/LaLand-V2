import numpy as np
import pytest

from window_gain import (
    ARMS,
    STRATA,
    TRIALS,
    cases,
    fractions,
    language,
    paired,
    retrieval,
)


def fixture():
    result = {}
    for j, arm in enumerate(ARMS):
        rows, trials = [], []
        for d, domain in enumerate(STRATA[:2]):
            for i in range(20):
                x = dict(domain=domain, id=i, span=65536, source=f"{20*d+i:064x}")
                v = dict(
                    nll=3 + d + i, first=4 + d + i, accuracy=0.5, first_accuracy=0.5
                )
                delta = 0.125 * j
                rows.append(
                    dict(
                        **x,
                        tokens=256,
                        bytes=270,
                        suffix=f"{20*d+i+100:064x}",
                        short=v,
                        long=dict(v, nll=v["nll"] - delta, accuracy=0.5 + delta),
                    )
                )
                trials.append(
                    dict(**x, gap=250 + i, **{k: int(k != "removed") for k in TRIALS})
                )
        result[arm] = dict(constructed=rows, trials=trials)
    return result


def test_pair_before_bootstrap():
    r = language(fixture(), "constructed", 65536)
    m = r["metrics"]
    for k in ("accuracy", "nll"):
        for name in (
            "F2_gain",
            "F2_vs_F1_full",
            "F2_vs_F1_gain",
            "H1_vs_F2_full",
            "H2_vs_H1_full",
        ):
            np.testing.assert_allclose(
                m[k][name]["ci95"], [0.125, 0.125], rtol=0, atol=1e-12
            )
        assert m[k]["F2_vs_F1_4k"]["ci95"] == [0.0, 0.0]
    assert m["first"]["F2_gain"]["mean"] == 0
    assert set(m["first"]["F2_gain"]["by_domain"]) == {"english", "chinese"}


def test_weights_match_replacement():
    rng = np.random.default_rng(42)
    actual = fractions(20, rng)
    v = np.arange(20.0)
    expected = v[np.random.default_rng(42).integers(20, size=(10000, 20))].mean(axis=1)
    np.testing.assert_allclose(actual @ v, expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", 2),
        ("domain", "qa"),
        ("suffix", "1" * 64),
        ("source", "f" * 64),
        ("bytes", 99),
        ("tokens", 23),
        ("span", 16384),
    ],
)
def test_reject_drift(field, value):
    reports = fixture()
    reports["H2"]["constructed"][0][field] = value
    with pytest.raises(ValueError):
        paired(reports, "constructed", 65536)


def test_reject_invalid_samples():
    reports = fixture()
    del reports["H2"]
    with pytest.raises(ValueError):
        paired(reports, "constructed", 65536)
    reports = fixture()
    reports["F2"]["constructed"][0]["short"]["accuracy"] = 1.1
    with pytest.raises(ValueError):
        language(reports, "constructed", 65536)
    with pytest.raises(ValueError):
        cases(reports["F1"]["constructed"], "rows", 65536)


def test_retrieval_counts_and_source_lock():
    reports = fixture()
    result = retrieval(reports, 65536)
    assert result["arms"]["F2"]["all"]["net"] == 40
    assert result["arms"]["H1"]["chinese"]["exact"] == 20
    reports["F2"]["trials"][4]["gap"] += 1
    with pytest.raises(ValueError):
        retrieval(reports, 65536)
    reports = fixture()
    reports["F1"]["trials"][0]["latest"] = 0.5
    with pytest.raises(ValueError):
        retrieval(reports, 65536)
