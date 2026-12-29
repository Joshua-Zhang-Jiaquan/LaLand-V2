import numpy as np
import pytest

from campaign.matrix import catalog
from factorial_dev.__main__ import estimate, validate_cell
from factorial_dev.effects import design, resample, contrasts
from factorial_dev.panel import align, LANG, TASKS


@pytest.mark.parametrize("full", [False, True])
def test_recipes(full):
    cells, terms = design(full)
    by_id = {int(k[:2]): v for k, v in catalog("17-lexical").items()}
    for n, bits in cells.items():
        v = by_id[n]
        triple = bits if full else (0, *bits)
        validate_cell(triple, v)
        with pytest.raises(ValueError):
            validate_cell(triple, dict(v, hierarchy=not v["hierarchy"]))
    assert len(terms) == (19 if full else 7)
    assert all(sum(v) == 0 for v in terms.values())


def test_known_effects():
    cells, terms = design(True)
    y = np.array([4 + i + 2 * j + 3 * k + 4 * j * k - 7 * i * j * k for i, j, k in cells.values()])
    got = contrasts(terms, y, np.repeat(y[:, None], 8, axis=1))
    assert got["flat:ar:loop"]["estimate"] == -7
    assert got["flat"]["estimate"] == pytest.approx(-0.75)
    assert got["ar:loop"]["estimate"] == pytest.approx(0.5)
    assert got["loop-26-25"]["estimate"] == 7
    assert got["ar-30-28"]["estimate"] == -1


def test_shared_draws():
    a = np.arange(4 * 3 * 8).reshape(4, 3, 8)
    _, terms = design(False)
    val = estimate(dict(short_nll=(a, None, 3), long_nll=(a * 2, None, 3)), terms)
    assert val["short_nll"]["ar:loop"]["ci95"] == pytest.approx([0, 0], abs=1e-11)
    assert val["context_benefit"]["loop"]["ci95"] == pytest.approx([-24, -24])


@pytest.mark.parametrize("weighted", [False, True])
def test_direct_oracle(weighted):
    a = np.arange(4 * 3 * 5).reshape(4, 3, 5)
    w = np.arange(1, 16).reshape(3, 5) if weighted else np.ones((3, 5))
    total, samples = resample(a, w if weighted else None, seed=4, draws=37)
    ids = np.random.default_rng(4).integers(5, size=(3, 37, 5))
    for j in range(4):
        np.testing.assert_allclose(total[j], np.average(a[j], weights=w))
        for i in range(37):
            sub = np.arange(3)[:, None], ids[:, i, :]
            assert samples[j, i] == pytest.approx(np.average(a[j][sub], weights=w[sub]))


def raw():
    rows = [
        dict(
            domain=d,
            id=i,
            source="source",
            tokens=256,
            span=16384,
            bytes=77,
            suffix="test",
            short=dict(nll=4),
            long=dict(nll=3),
        )
        for d in LANG
        for i in range(64)
    ]
    trials = [
        dict(domain=d, id=i, source="probe", span=16384, gap=i, exact=1, removed=1)
        for d in LANG[:2]
        for i in range(20)
    ]
    records = []
    for d in LANG[:2]:
        for t, task in enumerate(TASKS):
            for i in range(4):
                offset = 16 * len(records)
                answers = [
                    dict(
                        query=j,
                        tokens=3 if offset + j < 49 else 4,
                        pages=1 + (j % 2),
                        learned=dict(exact=0, causal_nll=5),
                    )
                    for j in range(16)
                ]
                records.append(
                    dict(domain=d, task=task, id=4 * t + i, fingerprint="x", answers=answers)
                )
    b = dict(
        records=records,
        bindings="y",
        protocol="test",
        tokenizer="test",
        oracle=False,
        head_off=False,
        split="development",
        overall=dict(learned=dict(exact=0, causal_nll=5)),
    )
    return dict(
        tokenizer="test",
        panel="test",
        protocol="test",
        span=16384,
        split="development",
        causal=3,
        rows=rows,
        retrieve=True,
        linked=b,
        trials=trials,
    )


def test_inventory():
    got = align([raw(), raw()], answers=True)
    assert got["linked_nll"][1].sum() == 1999
    assert not np.any(got["probe_net"][0])
    assert not np.any(got["exact"][0])


@pytest.mark.parametrize(
    "path,value",
    [
        (("split",), "test"),
        (("rows", 0, "source"), "x"),
        (("rows", 0, "suffix"), "x"),
        (("rows", 0, "id"), 1),
        (("linked", "records", 0, "fingerprint"), "y"),
        (("linked", "records", 1, "id"), 0),
        (("linked", "records", 0, "answers", 0, "tokens"), 0),
        (("linked", "records", 0, "answers", 0, "oracle"), True),
        (("linked", "head_off"), True),
        (("linked", "overall", "learned", "exact"), 0.5),
        (("trials", 3, "gap"), 0),
        (("trials", 3, "removed"), 2),
        (("trials", 4, "domain"), "other"),
    ],
)
def test_mismatch(path, value):
    b = raw()
    x = b
    for k in path[:-1]:
        x = x[k]
    x[path[-1]] = value
    with pytest.raises(ValueError):
        align([raw(), b], answers=True)


def test_nonfinite():
    with pytest.raises(ValueError):
        resample(np.full((2, 2, 9), np.nan), seed=42)
    with pytest.raises(ValueError):
        resample(np.ones((2, 2, 9)), np.zeros((2, 9)), seed=42)
