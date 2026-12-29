"""Only invented documents. Verify multiplicity-based estimates by direct resampling."""

import json

import numpy as np
import pytest

from loop_effect import statistics as s


def _text():
    def cell(x, shift):
        return dict(
            loss={a: float(256 * (3 + i * x + shift)) for i, a in enumerate(s.ARMS)},
            first={a: float(8 * (1 + i * x / 2 - shift)) for i, a in enumerate(s.ARMS)},
            rms={k: float(x + i + shift) for i, k in enumerate(s.RMS)},
        )

    out = []
    for d, domain in enumerate(s.DOMAINS):
        for j in range(64):
            x = (2 * d + j) / 64
            out.append(dict(domain=domain, index=j, **{"4096": cell(x, 0.25), "16384": cell(x, 0)}))
    return out


def _query(i, n):
    return dict(
        tokens=n,
        scores={
            arm: dict(loss=float(n * (1 + k * i / 16)), first=(i + k) % 2, exact=int(i % 5 == k))
            for k, arm in enumerate(s.ARMS)
        },
    )


def _generation():
    linked, single = [], []
    for d, lang in enumerate(s.LANGUAGES):
        for i in range(16):
            # Longer answers cluster on documents with systematically larger NLL.
            answers = [_query(16 * d + i + j, 3 + int(i >= 8)) for j in range(16)]
            linked.append(dict(domain=lang, index=20 + i, task=s.TASKS[i % 4], answers=answers))
        for i in range(20):
            single.append(
                dict(
                    domain=lang,
                    index=i,
                    intact=_query(20 * d + i, 4),
                    removed=_query(40 - i, 4),
                )
            )
    return linked, single


def _direct(values, numerators, denominators, draws):
    num = np.asarray(numerators)
    den = np.asarray(denominators)
    sample_num = sum(x[idx].sum(1) for x, idx in zip(num, draws, strict=True))
    sample_den = sum(x[idx].sum(1) for x, idx in zip(den, draws, strict=True))
    np.testing.assert_allclose(values["estimate"], num.sum() / den.sum(), atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        values["ci95"], np.percentile(sample_num / sample_den, [2.5, 97.5]), atol=1e-13, rtol=0
    )


def test_text_denominators_signs_and_paired_lengths():
    report = s.text(_text())
    json.dumps(report, allow_nan=False)
    assert report["draws"] == 10000 and report["seed"] == 20261230
    full = report["lengths"]["16384"]
    base = full["overall"]
    assert base["tokens"] == 65536 and base["documents"] == 256
    assert base["loss"]["arms"]["bypass"]["estimate"] == 3
    assert base["first"]["arms"]["bypass"]["estimate"] == 1
    x = (2 * np.arange(4)[:, None] + np.arange(64)) / 64
    draws = np.random.default_rng(20261230).integers(0, 64, size=(4, 10000, 64))
    effects = base["loss"]["contrasts"]
    assert list(effects) == [
        "two_minus_one",
        "two_minus_project",
        "two_minus_bypass",
        "one_minus_project",
        "project_minus_bypass",
    ]
    for value, factor in zip(effects.values(), (1, 2, 3, 1, 1), strict=True):
        _direct(value, factor * x, np.ones_like(x), draws)
    qa = full["domains"]["qa"]
    _direct(qa["rms"]["second_rms"], 3 + x[3:], np.ones_like(x[3:]), draws[3:])
    _direct(qa["first"]["arms"]["one"], 1 + x[3:], np.ones_like(x[3:]), draws[3:])
    shift = report["short_minus_full"]["overall"]
    assert shift["loss"]["arms"]["two"]["ci95"] == [0.25, 0.25]
    assert shift["first"]["arms"]["project"]["ci95"] == [-0.25, -0.25]
    assert shift["loss"]["contrasts"]["two_minus_one"]["ci95"] == [0, 0]


def test_generation_variable_token_ratios_and_order():
    linked, single = _generation()
    report = s.generation(linked, single)
    json.dumps(report, allow_nan=False)
    link = report["linked"]
    result = link["overall"]
    assert (result["documents"], result["queries"], result["tokens"]) == (32, 512, 1792)
    draws = np.random.default_rng(20261230).integers(0, 4, size=(8, 10000, 4))
    num, den = [], []
    for lang in s.LANGUAGES:
        for task in s.TASKS:
            docs = [d["answers"] for d in linked if d["domain"] == lang and d["task"] == task]
            num.append(
                [
                    sum(q["scores"]["two"]["loss"] - q["scores"]["one"]["loss"] for q in doc)
                    for doc in docs
                ]
            )
            den.append([sum(q["tokens"] for q in doc) for doc in docs])
    num, den = np.asarray(num), np.asarray(den)
    assert num.sum() / den.sum() != pytest.approx((num / den).mean())
    for group, subset in (
        (result, slice(None)),
        (link["languages"]["chinese"], slice(4, 8)),
        (link["tasks"]["related"], [1, 5]),
    ):
        _direct(
            group["loss"]["contrasts"]["two_minus_one"], num[subset], den[subset], draws[subset]
        )

    panel = report["single"]
    assert panel["intact"]["overall"]["tokens"] == panel["removed"]["overall"]["tokens"] == 160
    net = panel["intact_minus_removed"]["overall"]
    assert (net["queries"], net["tokens"]) == (40, 160)
    paired = np.random.default_rng(20261230).integers(0, 20, size=(2, 10000, 20))
    for metric in ("first", "exact", "loss"):
        diff = [
            row["intact"]["scores"]["project"][metric] - row["removed"]["scores"]["project"][metric]
            for row in single
        ]
        counts = np.full((2, 20), 4 if metric == "loss" else 1)
        _direct(net[metric]["arms"]["project"], np.reshape(diff, (2, 20)), counts, paired)


def test_reject_changed_schema_and_observations():
    rows = _text()
    linked, single = _generation()
    with pytest.raises(ValueError):
        s.text(rows[:-1])
    with pytest.raises(ValueError):
        s.text([rows[0]] + rows[:-1])
    with pytest.raises(ValueError):
        s.generation(linked[::-1], single)
    with pytest.raises(ValueError):
        s.generation(linked, single + single[:1])
    cell = rows[0]["4096"]
    for record, key, invalid in (
        (rows[0], "index", False),
        (cell["loss"], "one", 0.0),
        (cell["rms"], "project_rms", float("nan")),
        (cell, "first", {"one": 1.0}),
    ):
        previous, record[key] = record[key], invalid
        with pytest.raises(ValueError):
            s.text(rows)
        record[key] = previous
    q = linked[0]["answers"][0]
    for record, key, invalid in (
        (linked[0], "task", "update"),
        (linked[0], "answers", linked[0]["answers"][:-1]),
        (q["scores"]["two"], "exact", True),
        (q["scores"]["one"], "first", 2),
        (q["scores"]["project"], "loss", float("inf")),
        (q, "tokens", True),
        (single[1], "index", True),
        (single[0]["removed"], "tokens", 3),
    ):
        previous, record[key] = record[key], invalid
        with pytest.raises(ValueError):
            s.generation(linked, single)
        record[key] = previous


def test_all_recorded_intervals_text():
    from loop_effect import reproduce

    rows = _text()
    result = s.text(rows)
    assert reproduce.language(rows, rows, result) == 310
    result["lengths"]["16384"]["overall"]["loss"]["contrasts"]["two_minus_one"]["ci95"][0] -= 0.1
    with pytest.raises(ValueError, match="different paired interval"):
        reproduce.language(rows, rows, result)


def test_all_recorded_intervals_generation():
    from loop_effect import reproduce

    a, b = _generation()
    result = s.generation(a, b)
    assert reproduce.generation(a, b, result) == 432
    result["linked"]["tasks"]["related"]["loss"]["arms"]["two"]["estimate"] -= 0.2
    with pytest.raises(ValueError, match="different paired interval"):
        reproduce.generation(a, b, result)


def test_primary_decision():
    from loop_effect import reproduce

    zero = np.zeros(10001)
    with pytest.raises(ValueError, match="primary sign"):
        reproduce.verify(dict(estimate=0, ci95=[-1e-14, -1e-14]), zero, critical=True)
