from pathlib import Path

"""Independent public inventory, decomposition and arithmetic checks."""

import hashlib
import json
import pytest

from selector_stability.__main__ import HERE, identity, RULES
from selector_stability.synthetic import diagnostics

AGGREGATE = "ec97c5df22a7bb6ab649f13914e433341d06c0078a600614b5e6cdaf42326bbc"


def record():
    raw = (HERE / "evidence/cpu.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == AGGREGATE
    return json.loads(raw)


def test_design_and_public_sources():
    expected, actual = identity(), record()["source"]
    for k in ("numpy", "torch"):
        del expected[k], actual[k]
    assert actual == expected
    raw = (HERE / "evidence/cpu.json").read_text()
    assert not any(
        k in raw
        for k in (
            '"fingerprint"',
            '"suffix"',
            '"id"',
            '"identity"',
            '"gold"',
            '"predictions"',
            '"private"',
            '"filename"',
        )
    )

    def check_paths(value):
        if isinstance(value, str):
            assert not Path(value).is_absolute()
        elif isinstance(value, dict):
            for k, v in value.items():
                check_paths(k)
                check_paths(v)
        elif isinstance(value, list):
            for v in value:
                check_paths(v)

    check_paths(record())
    costs = record()["additional_compute"]
    assert sum(x["extra_raw_id_evaluations_stable"] for x in costs.values()) == 77568


def test_synthetic_regeneration():
    assert diagnostics() == record()["generated_cases"]


def test_generation_arithmetic():
    a = record()["answers"]
    linked = a["linked"]
    totals = linked["overall"]["rules"]
    assert totals["stable"]["accepted_documents"] == 8
    assert totals["stable"]["wins"] == totals["stable"]["accepted"] == 119
    assert totals["mixed"]["wins_changed_companion"] == 119
    assert all(x["rules"]["stable"]["accepted"] == 0 for x in a["single"].values())
    for key in RULES:
        v = totals[key]
        assert v["queries"] == 512 and v["tokens"] == 1999 and v["documents"] == 32
        assert totals["native"]["exact"] + v["wins"] - v["losses"] == v["exact"]
        assert v["first"] - v["first_only"] + v["exact_after_wrong_initial"] == v["exact"]
        assert v["address_right"] + v["address_partial_or_wrong"] == v["accepted"]
        expected = v["answer_nll"] - totals["native"]["answer_nll"]
        assert expected == pytest.approx(v["supported_change"] + v["miss_penalty"])
        assert expected == pytest.approx(v["paired"]["answer_nll"]["estimate"])
        for rows in (
            linked["tasks"].values(),
            linked["domains"].values(),
            [linked["first"], linked["later"]],
        ):
            for j in ("exact", "first", "tokens", "accepted", "wins", "losses"):
                assert sum(x["rules"][key][j] for x in rows) == v[j]
            assert sum(
                x["rules"][key]["answer_nll"] * x["rules"][key]["tokens"] for x in rows
            ) == pytest.approx(v["answer_nll"] * 1999)
        singles = a["single"]
        assert (
            a["net_out_of_40"][key]["net"]
            == singles["original"]["rules"][key]["exact"]
            - singles["removed"]["rules"][key]["exact"]
        )


def test_text_counts_and_bounds():
    d = record()["text"]
    for cap in ("4096", "16384"):
        table = d[cap]["rules"]
        for name in RULES:
            row = table[name]
            outcome = row["total"]
            assert outcome["tokens"] == 65536 and outcome["blocks"] == 2048
            assert outcome["accepted"] == sum(q["accepted"] for q in row["domains"].values())
            assert 0 <= outcome["ambiguous_documents"] <= outcome["active_documents"] <= 256
            lo, hi = outcome["nll_change"]
            assert lo <= hi <= outcome["ceiling"] + 1e-12
            assert [lo, hi] == pytest.approx(
                [x + outcome["miss_penalty"] for x in outcome["supported_delta"]]
            )
            for j, key in enumerate(("lower", "upper")):
                assert row["sampling"][key]["mean"] == pytest.approx(outcome["nll_change"][j])
                assert sum(
                    q["nll_change"][j] for q in row["domains"].values()
                ) / 4 == pytest.approx(outcome["nll_change"][j])
        assert table["complete"]["total"]["nll_change"][0] > 0
        assert table["complete"]["sampling"]["lower"]["interval95"][0] < 0
        assert (
            table["stable"]["total"]["nll_change"][0]
            < 0
            < table["stable"]["total"]["nll_change"][1]
        )
        assert table["stable"]["total"]["accepted"] == d[cap]["complete_by_changed_erasures"][0]
