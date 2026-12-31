"""The two-source case study must retain both sources and both controls."""

from copy import deepcopy

import pytest

from source_262 import table


def records():
    step = next(reversed(table.PINS))
    path = table.HERE / f"evidence/step-{step}.json"
    return step, table.read(path, table.PINS[step])


def test_signed_report():
    t = table.render()
    assert t == (table.HERE / "TABLES.md").read_text()
    assert t.count("](evidence/step-") == 10 * len(table.PINS)
    assert ("primary reading is pending" in t) == (11650 not in table.PINS)


@pytest.mark.parametrize(
    "fault",
    [
        "split",
        "primary",
        "eligibility",
        "window",
        "arm",
        "checkpoint",
        "positions",
        "work",
        "receipt",
        "pointer",
        "flag",
        "signs",
        "level",
        "length",
        "interaction",
        "reverse",
    ],
)
def test_corruption(fault):
    step, p = records()
    a, b = p["eligibility"]
    q = p["observations"]
    scores = q["scores"]["on"]
    if fault == "split":
        q["split"] = "development"
    if fault == "primary":
        p["primary"] = not p["primary"]
    if fault == "eligibility":
        p["eligible_for_selection"] = True
    if fault == "window":
        p["full"] -= 256
    if fault == "arm":
        p["eligibility"] = [b, a]
    if fault == "checkpoint":
        a["checkpoint"] = b["checkpoint"]
    if fault == "positions":
        a["positions"] += 1
    if fault == "work":
        b["work"]["decodes"] -= 1
    if fault == "receipt":
        b["receipt"] = a["receipt"]
    if fault == "pointer":
        del q["scores"]["off"]
    if fault == "flag":
        r = q["signs"]["on"]["F2"]
        r["both_on_each"] = not r["both_on_each"]
    if fault == "signs":
        q["signs"]["off"]["F2_vs_first"]["length"]["A"] = 9
    if fault == "level":
        scores["F1"]["full"]["A"] = float("nan")
    if fault == "length":
        scores["F2"]["length"]["mean"] += 1e-5
    if fault == "interaction":
        scores["F2_vs_first"] = deepcopy(scores["F2_vs_F1"])
    if fault == "reverse":
        for key, row in scores["F2_vs_first"].items():
            scores["F2_vs_first"][key] = {s: -v for s, v in row.items()}
    with pytest.raises(ValueError):
        table.checked(step, p)
