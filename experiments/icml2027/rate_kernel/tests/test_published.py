"""Reconcile the descriptive costs with the archived discrepancy and decision."""

import json
from pathlib import Path

from rate_kernel import eligible, geometry, stats
from vote_state import stamp, wire

HERE = Path(__file__).resolve().parents[1]


def test_published():
    raw = (HERE / "clock.json").read_bytes()
    result = json.loads(raw)
    assert wire(result) == raw
    assert stamp(HERE / "clock.json") == "2fa6c8202b8647ec1225f80a85b89fbda40d4dd547ca6d3e45c4f2fee833cce2"
    assert result["protocol"] == "81df8a383c70f56fbfb15e673d8c518b64c5799eaae5d9ad2cbfaf63b9874a8f"
    assert result["parent"] == stamp(HERE.parent / "rate_archive" / "result.json")
    assert result["book"] == stamp(HERE.parent / "rate_archive" / "training.json")
    assert eligible()["step"] == 11778
    assert result["environment"]["threads"] == 1
    assert 0. <= result["independent"] < 1.e-10
    z = result["clock"]
    assert geometry.render(z) == (HERE / "TABLES.md").read_text()
    assert geometry.original()["errors"]["single_vs_batch"]["outside"] == 1
    assert not z["advance"] and not stats.decisions(z["clocks"])["advance"]
    for shape in ("single", "batch"):
        t = z["clocks"][shape]["cpu"]["ratios"]
        assert t["Q"]["minimum"] > 1.3 and t["Q"]["faster"] == 0
        assert t["Python"]["maximum"] < 1. and t["Python"]["faster"] == 8
