"""Confirm the published observations can be reconstructed from the raw probe records."""

import json
from pathlib import Path
from statistics import median

from fixed_adjoint import probe


def rows(experiment):
    path = Path(__file__).resolve().parents[1] / f"{experiment}.json"
    item = json.loads(path.read_text())
    assert item["device"] == "cpu" and item["threads"] == 1
    assert item["experiment"] == experiment
    return item["rows"]


def test_slot_diffs_and_timing():
    verified, timed = rows("check"), rows("time")
    assert len(verified) == len(timed) == 9
    elements = changes = failures = 0
    for a, b in zip(verified, timed, strict=True):
        assert a["case"] == b["case"] and a["seed"] == b["seed"]
        assert set(a["results"]) == set(b["samples"]) == set(probe.METHODS)
        for name, item in a["results"].items():
            assert item["sum_forward_diff"] == item["sum_reference_forward_diff"] == 0
            assert item["sum_invalid_reads"] == 0
            if name in probe.EXACT:
                assert item["sum_gradient_diff"] == 0
            else:
                changes += item["sum_gradient_diff"]
                failures += int(item["sum_gradient_diff"] > 0)
            raw = b["samples"][name]
            assert len(raw) == 7
            assert all(r["thread_ns"] == r["forward_ns"] + r["backward_ns"] for r in raw)
            assert b["medians"][name] == {k: median(r[k] for r in raw) for k in raw[0]}
        base = a["results"]["original"]
        elements += base["sum_gradient_values"] + base["sum_output_values"]
    assert (elements, changes, failures) == (26017792, 86323, 8)


def test_storage_and_nonleaf_controls():
    observations = rows("storage")
    assert len(observations) == 6
    for item in observations:
        n = item["cuts"]
        terms = item["results"]
        m = n.bit_length() - 1
        assert set(terms) == set(probe.EXACT)
        count = n * (n - 1 + 3 * m) // 2
        assert terms["original"]["sum_input_tensor_references"] == n * m
        assert terms["grouped"]["sum_input_tensor_references"] == count
        assert terms["selective"]["sum_input_tensor_references"] == count - 5 * n
        native, compact = (terms[name]["peak_tensor_bytes"] for name in ("original", "compact"))
        if item["pattern"] == "projection":
            assert native == compact
            assert terms["grouped"]["peak_tensor_bytes"] <= terms["selective"]["peak_tensor_bytes"]
            assert terms["padded"]["peak_tensor_bytes"] > native
        else:
            assert compact < native


def test_restore_coverage():
    observations = rows("model")
    assert [(item["arm"], item["blocks"]) for item in observations] == [
        ("additive", 6),
        ("lexical", 6),
        ("indexed", 6),
        ("additive", 17),
    ]
    for record in observations:
        assert set(record["checks"]) == {"compact", "static", "padded", "selective"}
        for item in record["checks"].values():
            assert item["checked"] == item["traced_checked"] > 0
            assert item["calls"] >= 8 * record["blocks"]
